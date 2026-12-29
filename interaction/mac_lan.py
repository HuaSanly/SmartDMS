"""Opt-in Mac camera receiver and controlled replay for the Windows SmartDMS pipeline."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import ipaddress
import json
import queue
import secrets
import ssl
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image

from camera.undistort import get_frame_intrinsics
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from main import confirm_cloud
from .driver_questions import question_intent
from .player import PygamePlayer
from .voice_manager import VoiceManager
from ui import DebugView
from utils import load_params, setup_logging

SIZE = (640, 480)
RESULTS = Path(__file__).resolve().parents[1] / "tests" / "results" / "mac_lan"


def tls_context(address):
    with tempfile.TemporaryDirectory() as directory:
        cert = Path(directory) / "cert.pem"
        key = Path(directory) / "key.pem"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
            "-subj", "/CN=SmartDMS local camera", "-addext", f"subjectAltName=IP:{address}",
            "-addext", "basicConstraints=critical,CA:FALSE", "-keyout", str(key), "-out", str(cert),
        ], check=True, stderr=subprocess.PIPE)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        digest = hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text(encoding="ascii"))).digest()
    return context, digest.hex(":").upper()


def decode_frame(data):
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Expected JPEG")
    with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
        if image.size != SIZE:
            raise ValueError("Expected 640×480")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError("Invalid JPEG")
    return frame


class Receiver:
    def __init__(self, address, port, duration=40):
        self.duration = duration
        self.address, self.port = address, port
        self.origin = f"https://{address}:{port}"
        self.token = secrets.token_urlsafe(18)
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.finished = threading.Event()
        self.claimed = False
        self.voice_ready = threading.Event()
        self.voice_wait = threading.Event()
        self.received = self.dropped = 0
        self.seconds = 0.0

    async def page(self, request):
        if request.host != f"{self.address}:{self.port}":
            raise web.HTTPForbidden()
        return web.Response(text=Path(__file__).with_name("mac_camera.html").read_text(encoding="utf-8").replace(
                            "__DURATION__", str(self.duration)),
                            content_type="text/html", headers={
                                "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                                "style-src 'unsafe-inline'; media-src 'self' blob:; frame-ancestors 'none'; "
                                f"connect-src wss://{self.address}:{self.port}",
                            })

    def offer(self, frame, timestamp):
        self.received += 1
        if self.frames.full():
            try:
                self.frames.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
        self.frames.put_nowait((self.received, timestamp, frame))

    async def camera(self, request):
        if request.headers.get("Origin") != self.origin or self.claimed:
            raise web.HTTPForbidden()
        socket = web.WebSocketResponse(max_msg_size=512 * 1024, compress=False, heartbeat=10)
        await socket.prepare(request)
        try:
            key = await socket.receive(timeout=5)
            if (key.type != WSMsgType.TEXT or self.claimed or
                    not secrets.compare_digest(key.data.encode(), self.token.encode())):
                await socket.close(code=1008)
                return socket
            self.claimed = True
            started = time.monotonic()
            try:
                await socket.send_str("ready")
                while not self.stop.is_set() and time.monotonic() - started < self.duration + 8:
                    message = await socket.receive(timeout=8)
                    if message.type != WSMsgType.BINARY:
                        break
                    timestamp = time.time()
                    self.offer(decode_frame(message.data), timestamp)
                    if self.voice_wait.is_set():
                        self.voice_wait.clear()
                        await socket.send_str("voice_wait")
                    if self.voice_ready.is_set():
                        self.voice_ready.clear()
                        await socket.send_str("voice_ready")
            finally:
                self.seconds = time.monotonic() - started
                self.finished.set()
        except (asyncio.TimeoutError, OSError, ValueError, cv2.error):
            await socket.close(code=1008)
        finally:
            await socket.close()
        return socket

    async def serve(self):
        context, fingerprint = tls_context(self.address)
        app = web.Application()
        app.router.add_get("/", self.page)
        app.router.add_get("/camera", self.camera)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=2)
        await runner.setup()
        try:
            await web.TCPSite(runner, self.address, self.port, ssl_context=context).start()
            print(f"Mac: {self.origin}/#{self.token}\nSHA-256: {fingerprint}", flush=True)
            while not self.stop.is_set():
                await asyncio.sleep(.1)
        finally:
            await runner.cleanup()


def parallel_processor(stack, pipeline, session):
    """Overlap inference within one frame. Only the pipeline thread updates tracking and memory."""
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
    tracker = pipeline.behavior_tracker
    backend = tracker.backend
    detect, recognize = backend.infer, session.recognize

    def process(frame, index, timestamp):
        # Use the tracker's existing stride and cache expiry. Never carry a future into the next frame.
        fresh = (tracker._last_inferred_frame is None or
                 index - tracker._last_inferred_frame >= tracker.stride or
                 timestamp - tracker._last_inference > tracker.cache_sec)
        face = pool.submit(recognize, frame)
        objects = pool.submit(detect, frame) if fresh else None
        session.recognize = lambda image: face.result() if image is frame else recognize(image)
        if objects is not None:
            backend.infer = lambda image: objects.result() if image is frame else detect(image)
        try:
            return pipeline.process_frame(frame, frame_id=index, timestamp=timestamp)
        finally:
            session.recognize, backend.infer = recognize, detect
            if objects is not None:
                objects.result()
    return process


def measure(args, frames, mode, *, receiver=None):
    cfg = load_params()
    cfg["eye_tracker"].update(onnx_device="cpu", intra_op_num_threads=4)
    cfg["behavior_tracker"].update(onnx_device="cpu", onnx_threads=4)
    cv2.setNumThreads(16 if mode == "baseline" else 1)
    intrinsics = get_frame_intrinsics(*SIZE)
    output = RESULTS / f"{mode}_{uuid4().hex}"
    stats = Counter()
    timings = []
    dialogue = None
    last_status = None
    last_ready = False
    played_id = None
    intent_seen = False
    grant = args.cloud_qa and confirm_cloud(
        "仅在停车时确认本次行程的普通问答授权。仅发送问题意图、事件类别、粗略时间和依据类别。"
        "换驾、身份失效或行程结束后需重新授权。"
    )
    with ExitStack() as stack:
        session = YfDriverSession.open_video(output, args.models, [args.register], None,
                                             use_cloud=grant or args.cloud_report)
        if (grant or args.cloud_report) and not session.cloud:
            print("CLOUD_UNAVAILABLE", flush=True)
        stack.callback(session.close)
        voice_manager = None
        if args.fast_dialogue:
            cfg["interaction"]["dialogue"].update(styled_replies=False, early_endpoint=True, poll_sec=.05)
            voice_manager = VoiceManager(cfg["interaction"], player=PygamePlayer(buffer=1024))
        try:
            pipeline = stack.enter_context(SmartDMSPipeline(cfg, intrinsics=intrinsics, driver_session=session,
                                                             voice_manager=voice_manager))
        except Exception:
            if voice_manager is not None:
                voice_manager.close()
            raise
        if (not pipeline.head_tracker or not pipeline.behavior_tracker or
                not pipeline.eye_tracker or pipeline.eye_tracker.onnx_device != "cpu" or
                not pipeline.behavior_tracker.hand_model):
            raise RuntimeError("Missing perception model. Check weights/README.md.")
        process = (parallel_processor(stack, pipeline, session) if mode in ("live", "parallel")
                   else pipeline.process_frame)
        view = None
        if mode == "live" and not args.no_preview:
            view = DebugView(intrinsics=intrinsics)
            stack.callback(view.close)
        for number, (received_id, timestamp, frame) in enumerate(frames, 1):
            index = received_id if mode == "baseline" else number
            state = process(frame, index, timestamp)
            if args.live_dialogue:
                profile = state["profile"]
                if dialogue is None and profile:
                    if grant and profile["user_id"] == args.qa_driver_id:
                        stats["qa_granted"] = int(session.authorize_questions(args.qa_driver_id))
                    grant = False
                    if args.dialogue_mic is not None:
                        pipeline.interaction.select_microphone(args.dialogue_mic)
                    dialogue = pipeline.start_driver_dialogue()
                if dialogue is not None:
                    status = pipeline.interaction.get_dialogue_status()
                    current = status["state"], status["last_error"]
                    ready = bool(profile) and current[0] == "IDLE"
                    if receiver is not None and ready != last_ready:
                        (receiver.voice_ready if ready else receiver.voice_wait).set()
                        last_ready = ready
                    if current != last_status:
                        last_status = current
                        error = current[1] if current[1] in (
                            "speech_timeout", "audio_overflow", "submit_failed", "reply_timeout",
                            "reply_failed", "synthesis_failed", "playback_failed", "reply_dropped"
                        ) else "error" if current[1] else "ok"
                        print("VOICE", current[0], error, round(timestamp - session.first_at, 2), flush=True)
                        if current[1]:
                            stats["voice_error_" + error] += 1
                        if current[0] == "LISTENING":
                            stats["voice_wake"] += 1
                            intent_seen = False
                        if current[0] == "IDLE" and status["reply_text"] and not current[1]:
                            stats["voice_completed"] += 1
                    if status["final_text"] and not intent_seen:
                        text = status["final_text"]
                        intent = ("voice_preference" if "语音偏好" in text or "播报偏好" in text
                                  else question_intent(text) or "unknown")
                        stats["intent_" + intent] += 1
                        print("VOICE_INTENT", intent, round(timestamp - session.first_at, 2), flush=True)
                        intent_seen = True
                    voice = (state.get("llm_summary") or {}).get("voice") or {}
                    if not voice:
                        voice = pipeline.interaction.get_playback_status() or {}
                    if (voice.get("source") == "llm" and voice.get("status") == "played"
                            and voice.get("id") != played_id):
                        played_id = voice.get("id")
                        stats["voice_played"] += 1
                        print("VOICE_PLAYED", round(timestamp - session.first_at, 2), flush=True)
            if view is not None and not view.render(frame, state):
                view.close()
                view = None
            if mode != "live" and number <= 2:
                continue
            timings.append(state["latency_ms"]["total"])
            stats["behavior_runs"] += pipeline.behavior_tracker._last_inferred_frame == index
            stats["profiles"] += bool(state["profile"])
            stats["gaze_valid"] += bool((state["eye_gaze"] or {}).get("gaze_valid"))
            stats[f"risk_{state['risk_level']}"] += 1
        if not timings or session.last_at is None:
            raise RuntimeError("No processed frames")
        # A local answer already playing may outlast the last camera frame.
        # Cloud sessions close immediately to preserve the consent boundary.
        if dialogue is not None and session.cloud is None:
            outcome = pipeline.interaction.finish_playing_reply()
            if outcome is not None:
                stats["voice_at_end_" + outcome] += 1
                if outcome == "played":
                    stats["voice_played"] += 1
                print("VOICE_AT_END", outcome, flush=True)
        if dialogue is not None:
            pipeline.interaction.stop_dialogue()
        answers = [session.answer("我现在的状态怎么样？")] if mode == "live" else []
    session.report(answers, risk_source="局域网实时摄像头" if mode == "live" else None)
    if args.cloud_report and session.profile:
        preview = session.preview_report(session.profile["user_id"])
        if preview is not None:
            notice = (f"仅发送以下本人行程摘要字段给 DeepSeek。\n"
                      f"时长 {preview.duration}，提醒 {preview.reminders}，"
                      f"主要类别 {preview.category}，{preview.coverage}。")
            if confirm_cloud(notice):
                stats["cloud_summary"] = int(bool(session.share_report(preview)))
            else:
                session.revoke_cloud()
        else:
            print("REPORT_NOT_ELIGIBLE", flush=True)
    stats["processed"] = len(timings)
    stats["p50_ms"], stats["p95_ms"] = np.percentile(timings, [50, 95]).round(2).tolist()
    stats["mean_ms"] = round(float(np.mean(timings)), 2)
    if mode != "live":
        stats["fps"] = round(1000 / np.mean(timings), 3)
    return output, stats


def live_frames(receiver):
    with ThreadPoolExecutor(max_workers=1) as worker:
        server = worker.submit(asyncio.run, receiver.serve())
        deadline = time.monotonic() + 420
        try:
            while not receiver.finished.is_set() or not receiver.frames.empty():
                if server.done():
                    server.result()
                    break
                if not receiver.claimed and time.monotonic() >= deadline:
                    raise TimeoutError("Camera did not connect within 7 minutes")
                try:
                    yield receiver.frames.get(timeout=.2)
                except queue.Empty:
                    continue
        finally:
            receiver.stop.set()
            server.result()


def replay_frames(video):
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        for i in range(192):
            ok, frame = capture.read()
            if not ok:
                break
            if i % 6 == 0:
                ok, encoded = cv2.imencode(".jpg", cv2.resize(frame, SIZE), [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                frames.append((4 * (len(frames) + 1), len(frames) * .4, decode_frame(encoded.tobytes())))
    finally:
        capture.release()
    if len(frames) != 32:
        raise ValueError("Replay requires at least 187 readable frames")
    return frames


def save_stats(output, stats):
    (output / "lan_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(output, dict(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bind", type=ipaddress.IPv4Address)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--seconds", type=int, choices=range(10, 121), metavar="10-120", default=40)
    parser.add_argument("--register", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--live-dialogue", action="store_true")
    parser.add_argument("--dialogue-mic", type=int)
    parser.add_argument("--fast-dialogue", action="store_true", help="Use plain SAPI replies and a larger playback buffer")
    parser.add_argument("--cloud-qa", action="store_true")
    parser.add_argument("--qa-driver-id")
    parser.add_argument("--cloud-report", action="store_true")
    args = parser.parse_args()
    if args.replay and (args.live_dialogue or args.cloud_qa or args.cloud_report):
        parser.error("Live dialogue and cloud consent require --bind")
    if args.fast_dialogue and not args.live_dialogue:
        parser.error("--fast-dialogue requires --live-dialogue")
    if args.dialogue_mic is not None and (not args.live_dialogue or args.dialogue_mic < 0):
        parser.error("--dialogue-mic requires --live-dialogue and a nonnegative device ID")
    if args.cloud_qa and not (args.live_dialogue and args.qa_driver_id):
        parser.error("--cloud-qa requires --live-dialogue and --qa-driver-id")
    if args.qa_driver_id and not args.cloud_qa:
        parser.error("--qa-driver-id requires --cloud-qa")
    if args.live_dialogue:
        from personalization.driver_dialogue import prepare_speech_runtime
        prepare_speech_runtime()
    if args.bind and (not args.bind.is_private or args.bind.is_unspecified or args.bind.is_multicast):
        parser.error("Bind to a specific local IPv4 address")
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    setup_logging(level="INFO")
    if args.replay:
        frames = replay_frames(args.replay)
        for mode in ("baseline", "sequential", "parallel"):
            save_stats(*measure(args, frames, mode))
    else:
        receiver = Receiver(str(args.bind), args.port, args.seconds)
        with ExitStack() as stack:
            frames = live_frames(receiver)
            stack.callback(frames.close)
            output, stats = measure(args, frames, "live", receiver=receiver)
        stats.update(received=receiver.received, dropped=receiver.dropped,
                     stream_seconds=round(receiver.seconds, 3), fps=round(stats["processed"] / receiver.seconds, 3))
        save_stats(output, stats)


if __name__ == "__main__":
    main()
