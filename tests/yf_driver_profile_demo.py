"""Exercise two SQLite driver profiles using independent synthetic face embeddings."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import numpy as np

from identity import DriverProfile, IdentityService, SQLiteIdentityRepository
from identity.model import FaceObservation
from identity.settings import SETTINGS
from personalization.context import build_context
from personalization.yf_session import YfDriverSession
from pipeline import SmartDMSPipeline
from utils import load_params


DRIVERS = {
    "test-A": dict(ear_base=.218, blink_rate_base=14, voice_style="calm",
                   seat_position_pct=35, cabin_temperature_c=22.5),
    "test-B": dict(ear_base=.327, blink_rate_base=22, voice_style="warm",
                   seat_position_pct=68, cabin_temperature_c=25),
}


class SyntheticEncoder:
    def analyze(self, embedding):
        return FaceObservation("embedded", (None,), 0.0, embedding=embedding)

    def cosine(self, query, reference):
        return float(np.dot(query, reference) / (np.linalg.norm(query) * np.linalg.norm(reference)))


def synthetic_eye_landmarks():
    """Use the same EAR (0.18) for both retrieved profiles."""
    points = np.zeros((478, 2))
    eye_points = [(0, 0), (1, 0), (.3, .09), (.3, -.09), (.7, .09), (.7, -.09)]
    for indices in ((362, 263, 385, 380, 387, 373), (33, 133, 160, 144, 158, 153)):
        points[list(indices)] = eye_points
    return points


def run(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    enrollment_db = directory / "drivers.sqlite3"
    enrollment = SQLiteIdentityRepository(enrollment_db)
    encoder = SyntheticEncoder()
    service = IdentityService(encoder, enrollment)
    basis = np.eye(4, 128, dtype=np.float32)
    for (driver, settings), template in zip(DRIVERS.items(), basis):
        service.register(DriverProfile(driver), [template])
        enrollment.update_settings(driver, settings, calibration_source="synthetic")

    # Reopen the persisted DB and submit different vectors from the registered samples.
    service = IdentityService(encoder, SQLiteIdentityRepository(enrollment_db))
    probe_a, probe_b = basis[0] + .10 * basis[2], basis[1] + .12 * basis[2]
    probes = (
        ("A 首次匹配", probe_a),
        ("B 候选待确认", probe_b),
        ("B 确认切换", probe_b),
        ("未知样本", basis[3]),
        ("A 候选待确认", probe_a),
        ("A 确认切回", probe_a),
    )

    def recognize(embedding):
        result = service.recognize(embedding)
        matches.append(result)
        return result

    params = {"head_tracker": {"enabled": True},
              "eye_tracker": {**load_params()["eye_tracker"], "gaze_enabled": False}}
    matches, frames = [], []
    session = YfDriverSession(directory, recognize, source="synthetic")
    try:
        with patch("pipeline.HeadTracker") as tracker, SmartDMSPipeline(params, driver_session=session) as pipeline:
            tracker.return_value.run.return_value = {"detected": True, "landmarks_2d": synthetic_eye_landmarks()}
            for ordinal, (description, vector) in enumerate(probes, 1):
                state = pipeline.process_frame(vector, frame_id=ordinal, timestamp=ordinal * .1)
                profile = state["profile"]
                result = matches[-1]
                frames.append({
                    "step": description,
                    "match_status": result.status,
                    "best_similarity": round(result.candidates[0].score, 6),
                    "phase": state["phase"],
                    "user_id": profile["user_id"] if profile else None,
                    "settings": {key: profile[key] for key in SETTINGS} if profile else None,
                    "calibration_source": profile["calibration_source"] if profile else None,
                    "same_ear_probe_closed": state["eye_gaze"]["eyes_closed"]
                    if profile else None,
                    "context_baseline": build_context(session.memory)["baseline"],
                })
    finally:
        session.close()

    with closing(sqlite3.connect(directory / "trip.sqlite3")) as db:
        sessions = [dict(zip(("user_id", "started_at", "ended_at"), row)) for row in db.execute(
            "SELECT user_id,started_at,ended_at FROM memory_sessions ORDER BY started_at"
        )]

    result = {"input": "synthetic_embeddings", "frames": frames, "sessions": sessions}
    (directory / "DRIVER_PROFILE_DEMO.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# SQLite 驾驶员档案切换 Demo",
        "",
        "输入为合成的注册、测试特征，使用真实 IdentityService 的匹配和公共管线的确认逻辑。"
        "档案来自新建并重开的 SQLite。座椅百分比与温度是演示设置。",
        "",
        "| 步骤 | 余弦得分 | 生效档案 | EAR 基线 | 眨眼次/分钟 | 语音偏好 | 座椅位置 % | 空调设定 °C |",
        "| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for frame in frames:
        values = frame["settings"] or {}
        entries = [frame["step"], f"{frame['best_similarity']:.4f}", frame["user_id"] or "匿名"]
        entries.extend(str(values.get(key, "—")) for key in SETTINGS)
        lines.append("| " + " | ".join(entries) + " |")
    lines.extend(["", "SQLite 会话归属依次为 " + " → ".join(row["user_id"] or "匿名" for row in sessions) + "。"])
    probe_summary = "、".join(
        f"{frame['user_id']} {'闭眼' if frame['same_ear_probe_closed'] else '睁眼'}"
        for frame in frames[:3] if frame["user_id"]
    )
    lines.extend(["", f"主流程使用相同的合成眼部关键点（EAR 0.18），得到 {probe_summary}。"])
    (directory / "DRIVER_PROFILE_DEMO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out)
    print([item["user_id"] for item in result["frames"]])
    print(args.out / "DRIVER_PROFILE_DEMO.md")
