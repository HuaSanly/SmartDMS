"""Verify VoiceManager preemption through the public pipeline with synthetic eye observations."""
import argparse
import json
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import unittest

from identity import DriverProfile
from identity.service import IdentityResult
from interaction import VoiceManager
from interaction.library import VoiceLibrary, validate_wav
from interaction.player import PygamePlayer
from interaction.reply_speech import mac_reply_wav, reply_wav
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from utils import load_params


class HeadFixture:
    def run(self, _frame, *, timestamp_ms):
        return {"detected": True, "euler_angles": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}}


class EyeFixture:
    closed = False

    def run(self, _frame, _head, _profile):
        return {"eyes_closed": self.closed, "ear": .10 if self.closed else .30, "blink_rate": 15}


class AlertFixture:
    def __init__(self, audio):
        self.audio = audio

    def resolve_clip(self, voice_id, _user):
        if voice_id != "A05":
            raise ValueError(f"Unexpected risk voice: {voice_id}")
        return "test-a05", voice_id, self.audio


class PlaybackTrace:
    def __init__(self, reply, reminder, player):
        self.reply = reply
        self.reminder = reminder
        self.player = player
        self.events = Queue()

    def play(self, audio, cancel):
        label = {self.reply: "reply", self.reminder: "A05"}.get(audio, "stale")
        self.events.put((label, "started", perf_counter()))
        if self.player is not None:
            self.player.play(audio, cancel)
        elif label == "reply" and not cancel.wait(3):
            raise TimeoutError("Reply was not interrupted")
        self.events.put((label, "cancelled" if cancel.is_set() else "finished", perf_counter()))

    def close(self):
        if self.player is not None:
            self.player.close()


def verify(directory, *, reply=b"controlled reply", reminder=b"controlled A05", player=None, lead_sec=0.0, library=None):
    if reply == reminder:
        raise ValueError("Reply and warning audio must be distinct")
    trace = PlaybackTrace(reply, reminder, player)
    subject = DriverProfile("synthetic-preemption")
    session = YfDriverSession(
        directory, lambda _: IdentityResult("matched", subject, (), 1, 0), source="synthetic",
    )
    params = load_params()
    params.update(head_tracker={"enabled": False}, eye_tracker={"enabled": False},
                  behavior_tracker={"enabled": False}, decision={**params["decision"], "enabled": True},
                  interaction={**params["interaction"], "enabled": True})
    manager = VoiceManager({**params["interaction"], "post_alert_assist": False, "dialogue": {"enabled": False}},
                           player=trace, library=library or AlertFixture(reminder))
    eye = EyeFixture()
    frame_id = 0
    pipeline = None

    def step():
        nonlocal frame_id
        frame_id += 1
        return pipeline.process_frame(None, frame_id=frame_id, timestamp=frame_id / 10)

    try:
        pipeline = SmartDMSPipeline(params, driver_session=session, voice_manager=manager)
        with pipeline:
            pipeline.head_tracker = HeadFixture()
            pipeline.eye_tracker = eye
            pipeline.params["head_tracker"] = pipeline.params["eye_tracker"] = {"enabled": True}

            for _ in range(65):
                healthy = step()
            assert healthy["risk_level"] == 0, healthy["llm_summary"]
            assert manager.play_llm_voice(reply, request_id="active-reply", driving=True)
            started = trace.events.get(timeout=4)
            assert started[:2] == ("reply", "started"), started
            assert manager.play_llm_voice(reply, request_id="queued-old-reply")
            if lead_sec:
                sleep(lead_sec)
            eye.closed = True
            for _ in range(30):
                # This measures from processing the frame that first triggered risk 2.
                frame_started = perf_counter()
                danger = step()
                if danger["risk_level"] == 2:
                    break
            else:
                raise AssertionError("The real Decision never returned level 2")
            event, = danger["active_events"]
            assert event["type"] == "eyes_closed" and event["voice_id"] == "A05", event
            assert not manager.play_llm_voice(reply, request_id="while-dangerous")
            stopped = trace.events.get(timeout=4)
            alert = trace.events.get(timeout=4)
            finished = trace.events.get(timeout=5)
            assert stopped[:2] == ("reply", "cancelled"), stopped
            assert alert[:2] == ("A05", "started"), alert
            assert finished[:2] == ("A05", "finished"), finished
            assert frame_started <= stopped[2] <= alert[2] <= finished[2], (stopped, alert, finished)

            eye.closed = False
            # Read one terminal receipt, then let the baseline Decision recover normally.
            for _ in range(1800):
                state = step()
                if state["risk_level"] == 0:
                    break
            else:
                raise AssertionError("The original Decision did not recover")
            assert trace.events.empty(), "Queued or duplicate reply/reminder played"
    finally:
        if pipeline is None:
            manager.close()
        session.close()

    mode = "真实 Pygame 音频后端（离线测试 WAV）" if player is not None else "受控播放器"
    report = session.report(playback=mode)
    assert report["unique_detected_events"] == 1, report["episodes"]
    episode, = report["episodes"]
    receipt, = report["voice_receipts"]
    assert receipt["event_id"] == event["archive_event_id"] == episode["event_id"], (receipt, event)
    assert receipt["voice_id"] == "A05" and receipt["status"] == "played", receipt
    assert episode["end_reason"] == "decision_recovered", episode
    timeline = {
        "reply_started_ms": round((started[2] - frame_started) * 1_000, 3),
        "reply_cancelled_ms": round((stopped[2] - frame_started) * 1_000, 3),
        "a05_started_ms": round((alert[2] - frame_started) * 1_000, 3),
        "a05_finished_ms": round((finished[2] - frame_started) * 1_000, 3),
    }
    return timeline


class VoicePreemptionTest(unittest.TestCase):
    def test_real_decision_preempts_playing_reply(self):
        with TemporaryDirectory() as directory:
            verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reply-wav", type=Path)
    parser.add_argument("--reminder-wav", type=Path)
    parser.add_argument("--default-library", action="store_true",
                        help="Play an offline answer and let VoiceManager resolve A05 from the installed library")
    args = parser.parse_args()
    if args.default_library and (args.reply_wav or args.reminder_wav):
        parser.error("Choose either the installed library or two WAV files")
    if bool(args.reply_wav) != bool(args.reminder_wav):
        parser.error("Provide both WAV files for the Pygame playback check")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.default_library:
        config = load_params()["interaction"]
        library = VoiceLibrary(config["library_root"])
        name, code, reminder = library.resolve_clip("A05", "synthetic-preemption")
        if (name, code) != ("default", "A05"):
            raise ValueError("Expected the installed default A05, without fallback")
        synthesize = mac_reply_wav if sys.platform == "darwin" else reply_wav
        reply = synthesize("我找到这次驾驶记录了。我们一起看看。")
        print(f"Reply: {validate_wav(reply)} s, default A05: {validate_wav(reminder)} s")
        result = verify(args.out, reply=reply, reminder=reminder, library=library,
                        player=PygamePlayer(), lead_sec=.85)
    elif args.reply_wav:
        result = verify(args.out, reply=args.reply_wav.read_bytes(), reminder=args.reminder_wav.read_bytes(),
                        player=PygamePlayer(), lead_sec=.85)
    else:
        result = verify(args.out)
    (args.out / "playback_timeline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: relative to first level-2 input frame (ms) {result}")


if __name__ == "__main__":
    main()
