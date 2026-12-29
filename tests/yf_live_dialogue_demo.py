"""Microphone check with a synthetic driver. Cloud speech recognition requires explicit consent."""
import argparse
from contextlib import ExitStack
from getpass import getpass
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

from interaction.player import PygamePlayer
from interaction.reply_speech import mac_reply_wav
from interaction import VoiceManager
from interaction.driver_questions import question_intent
from identity import DriverProfile, IdentityService, SQLiteIdentityRepository
from personalization.driver_dialogue import prepare_speech_runtime
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from tests.test_yf_voice_preemption import HeadFixture, EyeFixture
from tests.yf_driver_profile_demo import DRIVERS, SyntheticEncoder
from utils import load_params

TRIAL_QUESTIONS = (
    ("我的座椅位置是多少", "seat", "35"),
    ("我的空调温度是多少", "temperature", "22.5"),
    ("我最近开车怎么样", "history", "没有检测事件或提醒"),
)


def run(directory, seconds, *, microphone=None, asr_dir=None, two_turns=False, speech_client=None,
        cloud_vad=False, trial=False):
    prepare_speech_runtime()
    directory.mkdir(parents=True, exist_ok=False)
    repo = SQLiteIdentityRepository(directory / "drivers.sqlite3")
    identity = IdentityService(SyntheticEncoder(), repo)
    sample = np.eye(1, 128, dtype=np.float32)[0]
    identity.register(DriverProfile("test-A"), [sample])
    repo.update_settings("test-A", DRIVERS["test-A"], calibration_source="synthetic")
    session = YfDriverSession(directory, identity.recognize, source="synthetic")
    params = load_params()
    config = {key: params[key] for key in ("decision", "interaction")}
    config["interaction"]["dialogue"]["cloud_vad"] = cloud_vad
    if asr_dir:
        config["interaction"]["dialogue"]["asr_dir"] = str(asr_dir)
    voice = None
    if two_turns or sys.platform == "darwin":
        # Finish package initialization before the playback worker imports the mixer.
        from pygame import mixer

        if not mixer:
            raise RuntimeError("pygame.mixer unavailable")
        config["interaction"]["dialogue"].update(styled_replies=False, early_endpoint=True, poll_sec=.05)
        voice = VoiceManager(config["interaction"], player=PygamePlayer(buffer=1024))
    index = 0
    rounds = []
    passed = False
    try:
        with ExitStack() as stack:
            if sys.platform == "darwin":
                stack.enter_context(patch("interaction.voice_manager.windows_wav", mac_reply_wav))
            pipeline = stack.enter_context(SmartDMSPipeline(config, driver_session=session, voice_manager=voice))
            pipeline.head_tracker = HeadFixture()
            pipeline.eye_tracker = EyeFixture()
            pipeline.params["head_tracker"] = pipeline.params["eye_tracker"] = {"enabled": True}

            def tick():
                nonlocal index
                index += 1
                return pipeline.process_frame(sample, frame_id=index, timestamp=index / 10)

            for _ in range(65):
                state = tick()
            if state["risk_level"] != 0:
                raise RuntimeError("Synthetic observations did not reach level zero")
            if speech_client is not None and not session.authorize_transcription("test-A", speech_client):
                raise RuntimeError("Cloud speech recognition authorization failed")
            if microphone is not None:
                pipeline.interaction.select_microphone(microphone)
            pipeline.start_driver_dialogue().result(15)
            questions = TRIAL_QUESTIONS if trial else (
                ("我的个人基线是多少", "baseline", "0.218"),
                ("我的语音偏好是什么", "preference", "平和"),
            )
            print(f"READY: 你好小安，停半秒，问{questions[0][0]}？", flush=True)
            end = monotonic() + seconds
            previous = None
            completed = set()
            matched = []
            start = monotonic()
            while monotonic() < end:
                if not two_turns:
                    tick()
                status = pipeline.interaction.get_dialogue_status()
                if status["state"] != previous:
                    previous = status["state"]
                    print(round(monotonic() - start, 2), previous, status["last_error"] or "", flush=True)
                    if previous == "WAITING_LLM":
                        text = status["final_text"]
                        intent = next((label for word, label in (("座椅", "seat"), ("空调", "temperature"),
                                                                  ("语音偏好", "preference"), ("播报偏好", "preference"))
                                       if word in text), None) or question_intent(text)
                        print("ASR", status["asr_source"], len(text), "characters", intent or "unmatched", flush=True)
                if two_turns:
                    playback = pipeline.interaction.get_playback_status() or {}
                    if playback.get("status") == "played" and playback["id"] not in completed:
                        completed.add(playback["id"])
                        reply = status["reply_text"]
                        target = next((label for _, label, expected in questions if expected in reply), "other")
                        matched.append(target)
                        if trial:
                            rounds.append({"source": status["asr_source"], "answer": target,
                                           "transcription_sec": status["transcription_sec"],
                                           "wake_to_completed_sec": round(monotonic() - status["wake_at"], 3)})
                        print("PLAYED", len(matched), target, flush=True)
                        if len(matched) < len(questions):
                            print(f"NEXT: 你好小安，停半秒，问{questions[len(matched)][0]}？", flush=True)
                    if len(matched) == len(questions) and previous == "IDLE":
                        passed = matched == [item[1] for item in questions] and (
                            not trial or all(item.get("source") == "deepseek" for item in rounds))
                        return passed
                    sleep(.02)
                    continue
                if previous == "IDLE" and status["reply_text"] and not status["last_error"]:
                    print("PASS: test profile matched" if "0.218" in status["reply_text"] else
                          "Received a different question", flush=True)
                    return "0.218" in status["reply_text"]
                sleep(.1)
    finally:
        session.close()
        if trial:
            summary = directory / "trial.json"
            summary.write_text(json.dumps({"passed": passed, "rounds": rounds}, indent=2), encoding="utf-8")
            print("PASS" if passed else "FAIL", summary, flush=True)
    print("TIMEOUT: no completed answer", flush=True)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trial", action="store_true", help="常用问答试运营，独立授权并记录结果")
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--microphone", type=int)
    parser.add_argument("--asr-dir", type=Path)
    parser.add_argument("--two-turns", action="store_true")
    parser.add_argument("--cloud-asr", action="store_true")
    parser.add_argument("--cloud-vad", action="store_true", help="用语音活动检测判断句末")
    args = parser.parse_args()
    if args.trial:
        args.cloud_asr = args.cloud_vad = args.two_turns = True
        args.asr_dir = args.asr_dir or Path("weights/asr_zh_2025")
        if args.seconds == 45:
            args.seconds = 90
    elif args.out is None:
        parser.error("需要 --out 或 --trial")
    if args.cloud_vad and not args.cloud_asr:
        parser.error("--cloud-vad 需要 --cloud-asr")
    speech_client = None
    if args.cloud_asr:
        from main import confirm_cloud
        from interaction.deepseek import DeepSeekClient, local_api_key

        if not confirm_cloud("本次测试将向 DeepSeek 上传每次唤醒后的单句音频，可能包含背景声音。"):
            parser.error("未确认音频上传授权")
        key = local_api_key() or (getpass("DeepSeek API key: ") if args.trial else "")
        if not key:
            parser.error("请在本机配置 DEEPSEEK_API_KEY")
        speech_client = DeepSeekClient(key)
    if args.out is None:
        root = Path("tests/results")
        root.mkdir(parents=True, exist_ok=True)
        args.out = Path(mkdtemp(prefix="trial-", dir=root)) / "run"
    raise SystemExit(0 if run(args.out, args.seconds, microphone=args.microphone, asr_dir=args.asr_dir,
                             two_turns=args.two_turns, speech_client=speech_client, cloud_vad=args.cloud_vad,
                             trial=args.trial) else 1)
