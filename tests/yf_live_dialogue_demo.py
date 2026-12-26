"""Offline microphone check with a synthetic enrolled driver and the real dialogue stack."""
import argparse
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from identity import DriverProfile, IdentityService, SQLiteIdentityRepository
from personalization.driver_dialogue import prepare_speech_runtime
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from tests.test_yf_voice_preemption import HeadFixture, EyeFixture
from tests.yf_driver_profile_demo import DRIVERS, SyntheticEncoder
from utils import load_params


def run(directory, seconds, *, microphone=None):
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
    index = 0
    try:
        with SmartDMSPipeline(config, driver_session=session) as pipeline:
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
            if microphone is not None:
                pipeline.interaction.select_microphone(microphone)
            pipeline.start_driver_dialogue().result(15)
            print("READY: 你好小安，我的个人基线是多少？", flush=True)
            end = monotonic() + seconds
            previous = None
            while monotonic() < end:
                tick()
                status = pipeline.interaction.get_dialogue_status()
                if status["state"] != previous:
                    previous = status["state"]
                    print(previous, status["last_error"] or "", flush=True)
                if previous == "IDLE" and status["reply_text"] and not status["last_error"]:
                    print("PASS: test profile matched" if "0.218" in status["reply_text"] else
                          "Received a different question", flush=True)
                    return "0.218" in status["reply_text"]
                sleep(.1)
    finally:
        session.close()
    print("TIMEOUT: no completed answer", flush=True)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--microphone", type=int)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.out, args.seconds, microphone=args.microphone) else 1)
