"""Run the SmartDMS driver module against an authorized local video."""
import argparse
from collections import Counter
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
from time import time
from html import escape

import cv2

from identity import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.__main__ import read_image
from interaction.generation import REMINDERS
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from interaction.live_speech import CachedSpeechSink, WindowsAudio
from pipeline import SmartDMSPipeline
from utils import load_params
from .pipeline_adapter import DriverPipelineAdapter
from .context import build_context
from .demo_decision import DemoDecision
from .trip import DriverTrip
from .trip_audit import latency_summary, trip_report


def write_report(directory, report, *, replace=False):
    delivery = report["delivery"]
    segments = report["segments"]
    origin = report["timestamp_origin"]
    labels = {
        "tone": "提示音", "speech": "语音", "fallback_tone": "备用提示音", "busy_tone": "忙时提示音"
    }
    duration = f"{report['duration_sec']:.3f} 秒"
    frame_info = (f"视频帧数 {report['frames']}，视频时间跨度 {duration}。"
                  if report["frames"] is not None else f"模拟行程时间跨度 {duration}。")
    time_label = "视频秒" if report["frames"] is not None else "行程秒"
    response_label = "模拟响应记录" if report.get("risk_evidence") == "synthetic" else "观察到的响应记录"
    match_info = []
    if report["frames"] is not None:
        match_info.append(f"- 身份匹配通过 {report['identity_statuses'].get('matched', 0)} 帧。")
        timing = report["model_match_ms"]
        if timing["p50"] is not None and timing["p95"] is not None:
            match_info.append(f"- 身份模型与匹配耗时 P50 {timing['p50']:.2f} ms，P95 {timing['p95']:.2f} ms。")
    text = [
        "# SmartDMS 行程报告", "",
        f"- 感知来源：{report['perception_source']}",
        f"- 风险来源：{report['risk_source']}",
        f"- 音频输出：{report['audio_mode']}",
        *([f"- API 验收方式 {report['acceptance_api_mode']}。"] if "acceptance_api_mode" in report else []),
        f"- {frame_info}",
        *match_info,
        f"- 身份片段 {len(segments)} 个，独立风险事件 {report['unique_detected_events']} 个。",
        f"- 按事件最高等级统计：一级 {report['events_by_peak_level'].get(1, 0)} 个，"
        f"二级 {report['events_by_peak_level'].get(2, 0)} 个。",
        f"- 提醒排队 {delivery['queued_count']} 次，交接 {delivery['handoff_count']} 次，"
        f"回退 {delivery['fallback_count']} 次，失败 {delivery['failed_count']} 次，"
        f"取消 {delivery['cancelled_count']} 次。",
        f"- {response_label} {report['observed_response_count']} 条。",
        "", "## 身份片段", "", "| 驾驶员 | 起始秒 | 结束秒 |", "| --- | ---: | ---: |",
    ]
    for segment in segments:
        driver = segment["driver"] or "匿名"
        text.append(f"| {driver} | {segment['start_sec']-origin:.3f} | {segment['end_sec']-origin:.3f} |")
    if report.get("verified_profile_frames"):
        text += ["", "## 已加载档案", "", "| 驾驶员 | 使用帧数 | 语音偏好 | 校准来源 | EAR 基线 |",
                 "| --- | ---: | --- | --- | --- |"]
        for driver, frames in report["verified_profile_frames"].items():
            profile = report["profile_examples"][driver]
            ear = "可用" if profile["has_ear_baseline"] else "缺测"
            text.append(f"| {driver} | {frames} | {profile['voice_style'] or '默认'} | "
                        f"{profile['calibration_source'] or '缺测'} | {ear} |")
    text += ["", "## 提醒记录", "", f"| {time_label} | 等级 | 输出路径 | 结果 |", "| ---: | ---: | --- | --- |"]
    for attempt in delivery["attempts"]:
        route = labels.get(attempt["route"], "无")
        text.append(f"| {attempt['requested_sec']-origin:.3f} | {attempt['level']} | {route} | {attempt['outcome']} |")
    if report.get("decision_updates"):
        text += ["", "## Decision 状态与事件更新", "",
                 f"| {time_label} | 更新 | 事件 | 等级 | 提醒请求 |", "| ---: | --- | --- | --- | --- |"]
        decisions = {"decision_available": "有有效决策", "decision_missing": "决策缺测",
                     "event_opened": "事件开始", "level_changed": "等级变更",
                     "event_ended": "事件结束", "reminder_requested": "再次请求提醒"}
        for update in report["decision_updates"]:
            notify = {True: "是", False: "否", None: "—"}[update["should_notify"]]
            text.append(f"| {update['at_sec']-origin:.3f} | {decisions[update['kind']]} | "
                        f"{update['event_id'] or '—'} | {update['level'] or '—'} | {notify} |")
    if report["answers"]:
        sources = {"local": "本地", "local_risk": "风险期间使用本地回答",
                   "local_fallback": "API 不可用，已回退本地", "deepseek": "DeepSeek"}
        answer_sources = report.get("answer_sources", ())
        text += ["", "## 问答示例", ""]
        for index, answer in enumerate(report["answers"]):
            label = sources.get(answer_sources[index], "来源未知") if index < len(answer_sources) else "来源未知"
            text.append(f"- [{label}] {escape(answer)}")
    if "deepseek_summary" in report:
        summary = report["deepseek_summary"]
        summary_status = report.get("deepseek_summary_status")
        message = ("已保存本地报告，正在请求补充摘要。" if summary_status == "pending" else
                   "API 未返回可用摘要。本页统计来自本地 SQLite。")
        text += ["", "## DeepSeek 行程摘要", "", escape(summary) if summary else message]
    text += ["", "提醒交接表示音频接口成功接收请求。"]
    for name, content in (("trip_report.md", "\n".join(text) + "\n"),
                          ("trip_report.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")):
        target = directory / name
        if not replace:
            with target.open("x", encoding="utf-8") as stream:
                stream.write(content)
        else:
            with NamedTemporaryFile(mode="w", dir=directory, encoding="utf-8", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                temporary.write_text(content, encoding="utf-8")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)


def finalize_report(directory, report, cloud=None):
    """Make the SQLite report available before contacting the summary service."""
    if cloud is None:
        write_report(directory, report)
        return report
    report.update(deepseek_summary=None, deepseek_summary_status="pending")
    write_report(directory, report)
    report["deepseek_summary"] = cloud.report(report)
    report["deepseek_summary_status"] = "available" if report["deepseek_summary"] else "unavailable"
    write_report(directory, report, replace=True)
    return report


def run(args, voice=None, cloud=None):
    cap = cv2.VideoCapture(str(args.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError("Cannot open a local video with a valid frame rate")
        success, frame = cap.read()
        if not success:
            raise ValueError("No decodable frames in the local video")
        args.out.mkdir(parents=True, exist_ok=False)
        identity_db = args.identity_db or args.out / "enrollment.sqlite3"
        identity = IdentityService(FaceEncoder(args.models), SQLiteIdentityRepository(identity_db))
        if args.register:
            identity.register(DriverProfile("D-01", voice_style=args.voice_style),
                              (read_image(path) for path in args.register))
        clips = {}
        for selection, clip in (("attention", args.attention_mp3), ("rest", args.rest_mp3)):
            if clip:
                clips[(REMINDERS[selection], args.clip_style)] = clip.read_bytes()
        sink = (voice.audio_sink(clips, args.voice_style) if voice else
                CachedSpeechSink(clips, WindowsAudio()) if args.speakers else None)
        memory_path = args.memory_db or args.out / "trip.sqlite3"
        audit_file = args.out / "trip.delivery.sqlite3"
        origin = time() if args.memory_db else 0.0
        trip = DriverTrip(memory_path, source="synthetic" if args.demo_risk else "perception",
                          sink=sink, audit_file=audit_file)
        bridge = DriverPipelineAdapter(trip)

        def answer_after_replay(question):
            if cloud is None:
                return bridge.answer(question), "local"
            answer = cloud.answer_result(question, build_context(trip.memory),
                                         upstream=state.get("driver_information"))
            return answer.text, answer.source

        counts = Counter()
        head_counts = Counter()
        latencies = []
        answers = []
        answer_sources = []
        scheduled = iter(sorted(args.ask_at, key=lambda item: item[0]))
        next_question = next(scheduled, None)
        demo = DemoDecision(args.demo_event) if args.demo_risk else None
        index = 0
        try:
            params = load_params()
            params["head_tracker"]["enabled"] = args.with_head
            with SmartDMSPipeline(params) as pipeline:
                while success and (voice is None or not voice.exit.is_set() or index == 0):
                    second = index / fps
                    probe = identity.recognize(frame)
                    counts[probe.status] += 1
                    latencies.append(probe.model_match_ms)
                    pipeline.profile = bridge.before_frame(probe, origin + second)
                    state = pipeline.process_frame(frame, index + 1, origin + second)
                    head_counts["detected" if (state["head"] or {}).get("detected") else "missing_or_no_face"] += 1
                    decision = demo.evaluate(state) if demo else None
                    if demo:
                        state["risk_level"], state["active_events"] = decision or (None, [])
                        state["driver_information"] = {"navigation_hint": "service_area_ahead"}
                    bridge.after_frame(state, decision_ran=decision is not None)
                    if voice:
                        voice.sync(trip.memory, state)
                    while next_question is not None and second >= next_question[0]:
                        answer = bridge.answer(next_question[1])
                        answers.append(f"{second:.3f} 秒  {answer}")
                        answer_sources.append("local")
                        next_question = next(scheduled, None)
                    index += 1
                    success, frame = cap.read()
            trip.wait_for_delivery(timeout=2)
            if voice:
                voice.sync(trip.memory, state, final=True)
                voice.finished()
            if next_question is not None:
                raise ValueError("A scheduled question is beyond the end of the video")
            for question in args.ask:
                answer, source = answer_after_replay(question)
                answers.append(answer)
                answer_sources.append(source)
            if args.interactive:
                while True:
                    try:
                        question = input("驾驶员提问（回车结束）> ").strip()
                    except EOFError:
                        break
                    if not question:
                        break
                    if len(question) > 200:
                        print("请将问题缩短至 200 字以内。")
                        continue
                    print(answer_after_replay(question)[0])
        finally:
            trip.close()
    finally:
        cap.release()
    report = trip_report(memory_path, audit_file)
    audio_mode = "内存记录器"
    if args.speakers or voice:
        audio_mode = ("本机接口（语音使用 SDL 虚拟设备）"
                      if os.getenv("SDL_AUDIODRIVER") == "dummy" else "本机音频接口")
    report.update(
        perception_source="本地录像：实际 YuNet/SFace" + ("，已请求运行公共 Head Tracker" if args.with_head else ""),
        risk_source="模拟事件" if args.demo_risk else "未接入风险输出",
        risk_evidence="synthetic" if args.demo_risk else "unavailable",
        audio_mode=audio_mode,
        frames=index, duration_sec=(index - 1) / fps, identity_statuses=dict(counts),
        timestamp_origin=origin, head_statuses=dict(head_counts),
        model_match_ms=latency_summary(latencies), answers=answers, answer_sources=answer_sources,
    )
    if sink is None:
        report["recorded_speech"] = [{"time_sec": time, "text": text, "voice_style": style}
                                     for time, text, style in trip.sink.speech]
    return finalize_report(args.out, report, cloud)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    enrollment = parser.add_mutually_exclusive_group(required=True)
    enrollment.add_argument("--register", type=Path, nargs="+", help="Authorized independent registration images")
    enrollment.add_argument("--identity-db", type=Path, help="Previously enrolled local identity database")
    parser.add_argument("--models", type=Path, default=Path(gettempdir()) / "smartdms-phase1-zoo")
    parser.add_argument("--voice-style", choices=("default", "brief", "warm"), default="warm")
    parser.add_argument("--demo-risk", action="store_true", help="Inject marked synthetic decision events")
    parser.add_argument("--demo-event", choices=("fatigue", "distraction"), default="fatigue")
    parser.add_argument("--memory-db", type=Path, help="Reuse one local memory database across trips")
    parser.add_argument("--with-head", action="store_true", help="Enable the public MediaPipe Head Tracker")
    parser.add_argument("--speakers", action="store_true", help="Enable local Windows audio output")
    parser.add_argument("--attention-mp3", type=Path, help="Local audio of the approved attention reminder")
    parser.add_argument("--rest-mp3", type=Path, help="Local audio of the approved rest reminder")
    parser.add_argument("--clip-style", choices=("default", "brief", "warm"), default="default")
    parser.add_argument("--ask", action="append", default=[], help="Grounded local question after replay")
    parser.add_argument("--ask-at", nargs=2, action="append", default=[], metavar=("SECOND", "QUESTION"),
                        help="Ask a scheduled question using the state at that point in replay")
    parser.add_argument("--interactive", action="store_true", help="Type questions after replay")
    parser.add_argument("--voice-qa", action="store_true", help="Open the local push-to-talk window")
    parser.add_argument("--voice-device", type=int, help="sounddevice input index for voice questions")
    parser.add_argument("--deepseek", action="store_true",
                        help="Send question text and a limited context summary to DeepSeek")
    parser.add_argument("--deepseek-asr", action="store_true",
                        help="Send only the pressed-to-talk recording to DeepSeek for transcription")
    args = parser.parse_args()
    if args.deepseek_asr and not (args.voice_qa and args.deepseek):
        parser.error("--deepseek-asr requires --voice-qa and --deepseek")
    cloud = None
    if args.deepseek:
        key = local_api_key()
        if not key:
            parser.error("Set DEEPSEEK_API_KEY in the local .env or environment")
        cloud = DeepSeekAnswers(DeepSeekClient(key))
    if args.identity_db and not args.identity_db.is_file():
        parser.error("--identity-db must point to an existing enrollment database")
    for clip in (args.attention_mp3, args.rest_mp3):
        if clip and (not (args.speakers or args.voice_qa) or not clip.is_file()):
            parser.error("Local MP3 options require --speakers or --voice-qa and an existing file")
    try:
        args.ask_at = [(float(second), question) for second, question in args.ask_at]
    except ValueError:
        parser.error("--ask-at requires a numeric timestamp")
    if any(not isfinite(second) or second < 0 for second, _ in args.ask_at):
        parser.error("--ask-at requires finite, nonnegative timestamps")
    if any(not 0 < len(question.strip()) <= 200 for question in [*args.ask, *(q for _, q in args.ask_at)]):
        parser.error("Questions require between 1 and 200 characters")
    if args.voice_qa:
        if args.interactive:
            parser.error("Choose either --voice-qa or --interactive")
        from .voice_demo import VoiceDemo
        VoiceDemo(args.voice_device, cloud=cloud, cloud_asr=args.deepseek_asr).show(
            lambda voice: run(args, voice, cloud))
    else:
        run(args, cloud=cloud)
    print(f"Saved {args.out / 'trip_report.md'}")


if __name__ == "__main__":
    main()
