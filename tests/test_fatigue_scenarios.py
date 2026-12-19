"""只通过公开接口回放合成观测。时间单位为秒，预期值来自 decision/README.md。"""

import unittest

from decision import FatigueDetector


def sample(detector, t, closed=False, *, pitch=0, yaw=0, labels=(), rate=None, **state):
    return detector.evaluate({
        "timestamp": t,
        "eye_gaze": {"eyes_closed": closed, "blink_rate": rate},
        "head": {"detected": True, "euler_angles": {"pitch": pitch, "yaw": yaw}},
        "behaviors": [{"label": name} for name in labels],
        **state,
    })


def recovering():
    """5.1～7.1 秒闭眼，7.2 秒起恢复，回放到第 33 秒。"""
    d = FatigueDetector()
    for i in range(331):
        sample(d, i / 10, 51 <= i <= 71)
    return d


class FatigueScenarios(unittest.TestCase):
    def test_closure_thresholds(self):
        d = FatigueDetector()
        for i in range(60):
            sample(d, i / 10)
        # 同一段闭眼，分别检查阈值前、达到阈值和超过阈值的输出。
        for duration, points, level in (
            (0, 0, 0), (.2, 0, 0), (.44, 0, 0), (.45, 5, 0), (.5, 5, 0),
            (.69, 5, 0), (.7, 12, 0), (.8, 12, 0), (.99, 12, 0), (1, 20, 1),
            (1.01, 20, 1), (1.3, 20, 1), (1.49, 20, 1), (1.5, 30, 2),
            (1.51, 30, 2), (1.8, 30, 2), (1.99, 30, 2), (2, 40, 3), (2.01, 40, 3),
        ):
            with self.subTest(seconds=duration):
                f = sample(d, 6 + duration, True)
                self.assertEqual((f["scores"]["eye_closure_score"], f["fatigue_level"]), (points, level))

    def test_perclos_bands(self):
        for percent, points in ((5, 0), (10, 5), (15, 12), (20, 20), (25, 28), (30, 35)):
            with self.subTest(percent=percent):
                d = FatigueDetector()
                for i in range(601):  # 20 Hz，每秒只安排一次短眨眼
                    f = sample(d, i / 20, 1 <= i % 20 <= percent // 5)
                    if i == 599:
                        self.assertIsNone(f["scores"]["perclos_score"])
                self.assertEqual(f["metrics"]["perclos_60s"], percent / 100)
                self.assertEqual(f["scores"]["perclos_score"], points)

    def test_blink_rate_both_directions(self):
        for rate, points in ((10, 5), (14, 2), (15, 0), (25, 0), (26, 2), (30, 5)):
            with self.subTest(rate=rate):
                d = FatigueDetector({"blink_rate_base": 12})
                for i in range(301):
                    f = sample(d, i / 10, 280 <= i <= 285, rate=rate, profile={"blink_rate_base": 20})
                    if i == 299:
                        self.assertEqual(f["scores"]["blink_score"], 0)
                self.assertEqual(f["scores"]["blink_score"], points)

    def test_pose_and_gap_limits(self):
        for yaw, pitch, gap, duration in (
            (33, -35, .35, .35), (-33, 35, .351, 0), (-33.01, 0, .1, None), (0, 35.01, .1, None),
        ):
            with self.subTest(yaw=yaw, pitch=pitch, gap=gap):
                d = FatigueDetector()
                sample(d, 0, True)
                f = sample(d, gap, True, pitch=pitch, yaw=yaw)
                self.assertEqual(f["metrics"]["current_eye_closure_sec"], duration)

    def test_nod_boundaries(self):
        for down, overlap, end_pitch, count in (
            (.64, .45, 14, 0), (.65, .44, 14, 0), (.65, .45, 15, 0),
            (.65, .45, 14, 1), (3, .45, 14, 1), (3.01, .45, 14, 0),
        ):
            with self.subTest(down=down, overlap=overlap, pitch=end_pitch):
                d = FatigueDetector()
                for t in (0, .2, overlap):
                    sample(d, t, True, pitch=22)
                for i in range(5, 31):
                    if i / 10 < down:
                        sample(d, i / 10, pitch=22)
                f = sample(d, down, pitch=end_pitch)
                self.assertEqual(f["metrics"]["drowsy_nod_count_60s"], count)

    def test_score_confirmation_with_default_weights(self):
        # 辅助行为共 20 分，叠加不同闭眼占比及一次 0.5 秒闭眼，分别生成 20/40/60 分。
        for frames, score, level, at in ((0, 20, 1, 290), (2, 40, 2, 330), (3, 60, 3, 320)):
            with self.subTest(score=score):
                d = FatigueDetector()
                for i in range(at + 1):
                    labels = ("yawning", "eye_rubbing") if i in (60, 120, 180, 240) else ()
                    closed = 1 <= i % 10 <= frames or (frames == 3 and 281 <= i <= 286)
                    f = sample(d, i / 10, closed, labels=labels)
                    if i == at - 1:
                        self.assertLess(f["fatigue_level"], level)
                self.assertEqual((f["fatigue_score"], f["fatigue_level"], f["trigger_type"]),
                                 (score, level, "score"))

    def test_recovery_interruption(self):
        for event, expected in (("missing", 25.8), ("closure", 0), ("nod", 0)):
            with self.subTest(event=event):
                d = recovering()
                for i in range(331, 340):
                    closed = {"missing": None, "closure": True, "nod": i <= 336}[event]
                    sample(d, i / 10, closed, pitch=22 if event == "nod" else 0)
                f = sample(d, 34)
                self.assertEqual(f["status"]["recovery_sec"], expected)

    def test_history_excludes_missing_intervals(self):
        d = FatigueDetector()
        for i in range(79):
            f = sample(d, i / 10, None if 66 <= i <= 67 else False, labels=("yawning",) if i == 60 else ())
        # 5～6 秒为 0 分，6～6.5 和 6.8～7.8 秒为 3 分。
        self.assertEqual(f["status"]["level_seconds_300s"], [2.5, 0, 0, 0])
        self.assertEqual(f["status"]["mean_score_300s"], 1.8)

    def test_history_rolls_off_after_five_minutes(self):
        d = FatigueDetector()
        for i in range(3056):
            f = sample(d, i / 10, labels=("yawning",) if i == 50 else ())
            if i in (1849, 1850):
                self.assertEqual(f["scores"]["yawn_score"], 3 if i == 1849 else 0)
        # 窗口 (5.5, 305.5] 内，只有前 179.5 秒得 3 分。
        self.assertEqual(f["status"]["mean_score_300s"], 1.795)
        self.assertEqual(f["status"]["level_seconds_300s"], [300, 0, 0, 0])

    def test_default_score_caps(self):
        d = FatigueDetector()
        for i in range(301):
            nod = i < 60 and i % 20 < 9
            labels = ("yawning", "eye_rubbing") if i in (60, 120, 180, 240) else ()
            f = sample(d, i / 10, nod or i >= 200, pitch=23 if nod else 0, labels=labels)
            if labels:
                self.assertEqual(f["scores"]["yawn_score"], (3, 6, 10, 15)[i // 60 - 1])
                self.assertEqual(f["scores"]["eye_rubbing_score"], (1, 3, 5, 5)[i // 60 - 1])
        self.assertEqual(f["scores"]["head_nod_score"], 20)
        self.assertEqual(f["fatigue_score"], 100)

    def test_frame_rollback_after_missing_id(self):
        for previous in (119, None):
            with self.subTest(previous=previous):
                d = FatigueDetector()
                for i in range(19):
                    sample(d, i / 10, True, frame_id=100 + i)
                sample(d, 1.9, True, frame_id=previous)
                f = sample(d, 2, True, frame_id=1)
                self.assertEqual((f["metrics"]["current_eye_closure_sec"], f["fatigue_level"]), (0, -1))

    def test_one_yawn_with_intermittent_visibility(self):
        partial = {"state": "observed", "observed_labels": ["eye_rubbing"]}
        for missing in ({"state": "unavailable"}, dict(partial, held_labels=["yawning"]), partial):
            with self.subTest(missing=missing):
                d = FatigueDetector()
                for i in range(301):
                    # 闭眼占比 15%，最后 0.4 秒同一哈欠，中间两帧无法观测嘴部。
                    labels = ("yawning",) if i in (296, 298, 300) else ()
                    obs = missing if i in (297, 299) else {"state": "observed"}
                    f = sample(d, i / 10, 2 <= i % 20 < 5, labels=labels, behavior_observation=obs)
                self.assertEqual((f["metrics"]["yawn_count_180s"], f["fatigue_level"]), (1, 0))

    def test_three_second_loss_during_recovery(self):
        for last_missing in (330, 359, 345):  # 全部丢帧、全为无效帧、先无效再丢帧
            with self.subTest(last_missing=last_missing):
                d = recovering()
                for i in range(331, last_missing + 1):
                    sample(d, i / 10, None)
                for i in range(360, 403):
                    f = sample(d, i / 10)
                self.assertEqual((f["status"]["recovery_sec"], f["fatigue_level"]), (4.2, 3))
