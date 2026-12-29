"""用合成脸部、骨架及模型输出验证视线与行为的运行链路。"""

from __future__ import annotations

import math
import unittest
from collections import deque
from unittest.mock import Mock, patch

import cv2
import numpy as np

from perception.behavior_tracker import BehaviorTracker
from perception.behavior_tracker.demo import EVENT_NAMES, parser
from perception.behavior_tracker.inference.face_actions import FaceActions
from perception.behavior_tracker.inference.orientation import Orientation
from perception.behavior_tracker.inference.rules import Evidence, GazeCoupling, Rules, gaze_object_alignment
from perception.behavior_tracker.inference.types import BEHAVIOR_LABELS, Detection, Person
from perception.behavior_tracker.tracker import DEFAULT_CONFIRM
from perception.eye_tracker import EyeTracker
from perception.eye_tracker.inference import GazeZones
from pipeline import SmartDMSPipeline
from ui import DebugView
from utils import load_params


FRAME = np.zeros((320, 420, 3), dtype=np.uint8)
FACE = (105, 65, 195, 135)
ORIGIN = (150, 94)
PHONE = Detection("phone", 0.9, (140, 174, 160, 198))
CLASSES = frozenset(("phone", "cup", "bottle", "food", "cigarette"))


def landmarks(ear=0.30, mar=0.60):
    points = np.full((478, 2), (150.0, 103.0))
    for x, contour in ((165, (362, 263, 385, 380, 387, 373)),
                       (135, (33, 133, 160, 144, 158, 153))):
        points[list(contour)] = [
            (x - 10, 94), (x + 10, 94), (x - 4, 94 - 10 * ear), (x - 4, 94 + 10 * ear),
            (x + 4, 94 - 10 * ear), (x + 4, 94 + 10 * ear),
        ]
    points[[468, 473]] = [(135, 94), (165, 94)]
    points[[78, 308, 82, 87, 13, 14, 312, 317]] = [
        (140, 122), (160, 122), (145, 122 - 10 * mar), (145, 122 + 10 * mar),
        (150, 122 - 10 * mar), (150, 122 + 10 * mar), (155, 122 - 10 * mar), (155, 122 + 10 * mar),
    ]
    return points


def head(*, yaw=0.0, pitch=0.0, ear=0.30):
    return {
        "detected": True, "face_bbox": FACE, "euler_angles": {"yaw": yaw, "pitch": pitch, "roll": 0.0},
        "landmarks_2d": landmarks(ear),
        "roi_bboxes": {"left_eye": (153, 88, 177, 101), "right_eye": (123, 88, 147, 101),
                       "mouth": (139, 113, 161, 131)},
    }


def person(x=150, *, wrist=None, elbow=None):
    points = np.zeros((17, 3))
    face_and_body = ((0, 104), (15, 94), (-15, 94), (32, 100), (-32, 100),
                     (55, 156), (-55, 156), (42, 242), (-42, 242))
    points[list(range(7)) + [11, 12]] = [(x + dx, y, 0.98) for dx, y in face_and_body]
    if elbow is not None:
        points[7] = (*elbow, 0.98)
    if wrist is not None:
        points[9] = (*wrist, 0.98)
    return Person((x - 79, 60, x + 79, 298), 0.98, points)


def gaze(zone="road_ahead", *, yaw=0.0, pitch=0.0, valid=True, closed=False, ray=(0.0, 0.2, -0.98)):
    return {
        "gaze_target": zone, "gaze_valid": valid, "gaze_yaw_rel_deg": yaw, "gaze_pitch_rel_deg": pitch,
        "gaze_confidence": 0.91, "gaze_origin_2d": ORIGIN, "gaze_vector_3d": ray,
        "eyes_closed": closed, "ear_left": 0.32, "ear_right": 0.34, "mar": 0.12,
    }


def logits(angle):
    """用相邻两个 bin 合成指定角度，覆盖模型粒度之外的预测。"""
    position = (angle + 180) / 4
    low = int(position)
    weights = np.full(90, -120.0, dtype=np.float32)
    fraction = position - low
    weights[low] = math.log(1 - fraction)
    if fraction:
        weights[low + 1] = math.log(fraction)
    return weights[None]


def mock_eye(**config):
    tracker = EyeTracker({"gaze_enabled": False, "gaze_smooth": False, **config})
    tracker._session = Mock()
    tracker._session.run.return_value = [logits(0), logits(0)]
    return tracker


def make_behavior(objects=(), driver=None, **config):
    backend = Mock(object_classes=CLASSES)
    backend.infer.return_value = (list(objects), [driver or person()])
    return BehaviorTracker({"stride": 1, "acquire_hits": 1, "phone_use_front": True, **config}, backend=backend)


def labels(events):
    return {item["label"] for item in events}


class EyeCouplingTests(unittest.TestCase):
    def test_pitch_sign_vector_head_separation_and_gaze_origin(self):
        tracker = mock_eye()
        self.addCleanup(tracker.close)
        tracker._session.run.return_value = [logits(0), logits(-25)]
        result = tracker.run(FRAME, head(pitch=25), timestamp=0)
        self.assertAlmostEqual(result["gaze_pitch_deg"], -25, places=4)
        self.assertAlmostEqual(result["gaze_pitch_down_deg"], 25, places=4)
        self.assertAlmostEqual(result["eye_in_head_pitch_deg"], 0, places=4)
        self.assertAlmostEqual(np.linalg.norm(result["gaze_vector_3d"]), 1.0)
        self.assertGreater(result["gaze_vector_3d"][1], 0)
        self.assertEqual((result["gaze_valid"], result["gaze_target"]), (True, "lap_phone_zone"))
        self.assertEqual(result["gaze_origin_2d"], ORIGIN)

    def test_configuration_profile_yaw_mirror_and_roi_fallback(self):
        tracker = mock_eye(gaze_gating={"yaw_sign": -1, "gaze_pitch_base": 5.0})
        self.addCleanup(tracker.close)
        tracker._session.run.return_value = [logits(12), logits(-8)]
        sample = head(yaw=20, pitch=8)
        sample["landmarks_2d"] = sample["landmarks_2d"][:468]
        result = tracker.run(FRAME, sample, {"yaw_base": 4.0, "pitch_base": 5.0, "gaze_yaw_base": 4.0})
        self.assertEqual(result["gaze_yaw_deg"], 12)
        self.assertEqual(result["gaze_yaw_rel_deg"], -8)
        self.assertEqual(result["gaze_pitch_rel_deg"], 3)
        self.assertEqual(result["eye_in_head_yaw_deg"], 8)
        self.assertEqual(result["eye_in_head_pitch_deg"], 0)
        self.assertEqual(result["gaze_origin_2d"], (150.0, 94.5))

    def test_gate_reasons_and_softmax_entropy(self):
        tracker = mock_eye()
        self.addCleanup(tracker.close)
        wide = head()
        small = {**wide, "face_bbox": (105, 65, 156, 135)}
        no_eye_roi = {**wide, "landmarks_2d": None, "roi_bboxes": {}}
        cases = ((head(ear=0.1), {}, "eyes_closed"),
                 (head(yaw=-46), {}, "extreme_head_pose"),
                 (head(pitch=39), {}, "extreme_head_pose"),
                 (small, {}, "face_too_small"),
                 (wide, {"right_eye": True}, "eye_occluded"),
                 (no_eye_roi, {}, "eye_roi_missing"))
        for sample, hint, reason in cases:
            with self.subTest(reason=reason):
                output = tracker.run(FRAME, sample, occlusion_hint=hint)
                self.assertEqual((output["gaze_valid"], output["gaze_invalid_reason"],
                                  output["gaze_confidence"], output["gaze_target"]), (False, reason, 0.0, "unknown"))
                self.assertIsNotNone(output["gaze_pitch_deg"])
        sharp = tracker.run(FRAME, wide)
        self.assertGreater(sharp["gaze_model_conf"], 0.99)
        tracker._session.run.return_value = [logits(0), np.zeros((1, 90), dtype=np.float32)]
        flat = tracker.run(FRAME, wide)
        self.assertLess(flat["gaze_model_conf"], 0.01)
        self.assertEqual(flat["gaze_invalid_reason"], "low_conf")

    def test_occlusion_breaks_perclos_and_blink_continuity(self):
        tracker = mock_eye()
        self.addCleanup(tracker.close)
        for ts in (0.0, 0.1):
            tracker.run(FRAME, head(), timestamp=ts)
        result = tracker.run(FRAME, head(ear=0.10), timestamp=0.2, occlusion_hint={"left_eye": True})
        self.assertIsNone(result["left_eye_closed"])
        self.assertIs(result["right_eye_closed"], True)
        self.assertIsNone(result["eyes_closed"])
        self.assertEqual((result["eye_occluded"], result["perclos"]), (True, 0.0))
        tracker.run(FRAME, head(ear=0.10), timestamp=0.3, occlusion_hint={"right_eye": True})
        for ts in (0.4, 0.5):
            result = tracker.run(FRAME, head(), timestamp=ts)
        self.assertEqual((result["blink_count"], result["perclos"]), (0, 0.0))
        tracker.run(FRAME, head(ear=0.10), timestamp=0.6)
        result = tracker.run(FRAME, head(), timestamp=0.7)
        self.assertEqual(result["blink_count"], 1)
        self.assertGreater(result["perclos"], 0)

    def test_gaze_dynamics_requires_consecutive_valid_frames(self):
        tracker = mock_eye()
        self.addCleanup(tracker.close)
        self.assertEqual(tracker.run(FRAME, head(), timestamp=0)["gaze_dynamics"], "unknown")
        self.assertEqual(tracker.run(FRAME, head(), timestamp=0.03)["gaze_dynamics"], "fixation")
        tracker._session.run.return_value = [logits(30), logits(0)]
        self.assertEqual(tracker.run(FRAME, head(), timestamp=0.06)["gaze_dynamics"], "saccade")
        tracker.run(FRAME, head(ear=0.1), timestamp=0.09)
        self.assertEqual(tracker.run(FRAME, head(), timestamp=0.12)["gaze_dynamics"], "unknown")
        self.assertEqual(tracker.run(FRAME, head(), timestamp=1.0)["gaze_dynamics"], "unknown")

    def test_all_cabin_zones(self):
        zones = GazeZones()
        cases = {(0, 0): "road_ahead", (0, 16): "instrument_cluster", (2, 26): "lap_phone_zone",
                 (25, 15): "center_console", (-27, 3): "left_mirror", (27, 3): "right_mirror",
                 (12, -19): "rearview_mirror", (49, 3): "passenger_side", (-49, 3): "off_road_other"}
        for angles, target in cases.items():
            self.assertEqual(zones.classify(*angles), target)
        self.assertEqual(GazeZones(driver_side="right").classify(-25, 15), "center_console")
        self.assertEqual(zones.classify(0, 0, valid=False), "unknown")


class OrientationCouplingTests(unittest.TestCase):
    def test_four_quadrants_and_legacy_head_fallback(self):
        engine = Orientation()
        cases = (
            (head(), gaze(), "normal", set()),
            (head(yaw=28), gaze(yaw=3), "vor_head_only", {"head_turn_right"}),
            (head(), gaze("lap_phone_zone", pitch=26), "stealth_eye_only", {"gaze_down", "gaze_off_road"}),
            (head(pitch=28), gaze("lap_phone_zone", pitch=26), "coupled_head_eye",
             {"head_down", "gaze_down", "gaze_off_road"}),
        )
        for sample, eye, quadrant, expected in cases:
            with self.subTest(quadrant=quadrant):
                found, _, meta = engine.analyze(sample, FACE, eye, None, set(), 0.9)
                self.assertEqual(set(found), expected)
                self.assertEqual(meta["attention_quadrant"], quadrant)
        _, _, meta = engine.analyze(head(yaw=28), FACE, gaze(yaw=3), None, set(), 0.9)
        self.assertEqual((meta["head_yaw_delta_deg"], meta["gaze_yaw_delta_deg"], meta["eye_in_head_yaw_deg"]),
                         (28, 3, -25))
        fallback, _, meta = engine.analyze(head(yaw=28), FACE, gaze(valid=False), None, set(), 0.9)
        self.assertEqual(set(fallback), {"head_turn_right", "look_right"})
        self.assertEqual((meta["attention_source"], meta["yaw_source"]), ("head_fallback", "head_pose"))
        stealth, _, _ = engine.analyze(head(), FACE, gaze("left_mirror", yaw=-30), None, set(), 0.9)
        self.assertIn("gaze_stealth", stealth["look_left"].reasons)
        fused, _, meta = engine.analyze(head(yaw=4), FACE, {**gaze("left_mirror", yaw=-33),
                                                           "gaze_confidence": 0.45}, None, set(), 0.9)
        self.assertEqual((meta["attention_source"], meta["head_yaw_delta_deg"]), ("fused", 4))
        self.assertIn("look_left", fused)

    def test_head_down_subtypes_and_mild_compensation(self):
        engine = Orientation()
        cases = ((gaze(valid=False, closed=True), "drowsy_head_down"),
                 ({**gaze(valid=False), "perclos": 0.25}, "drowsy_head_down"),
                 (gaze("lap_phone_zone", pitch=26), "distracted_head_down"))
        for eye, reason in cases:
            found, _, _ = engine.analyze(head(pitch=29), FACE, eye, None, set(), 0.9)
            self.assertIn(reason, found["head_down"].reasons)
        mild, _, _ = engine.analyze(head(pitch=23), FACE, gaze(), None, set(), 0.9)
        self.assertNotIn("head_down", mild)
        strong, _, _ = engine.analyze(head(pitch=29), FACE, gaze(), None, set(), 0.9)
        self.assertIn("head_down", strong)

    def test_glance_and_high_risk_confirmation_and_zone_transition(self):
        tracker = make_behavior()
        self.addCleanup(tracker.close)

        def timeline(zone, times):
            return [labels(tracker.run(FRAME, head(), eye_gaze=gaze(zone), timestamp=ts)) for ts in times]

        mirror = timeline("left_mirror", (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.2))
        self.assertNotIn("gaze_off_road", mirror[3])
        self.assertIn("gaze_off_road", mirror[-1])
        tracker.reset()
        high_risk = timeline("lap_phone_zone", (0.0, 0.4, 0.8, 1.1))
        self.assertNotIn("gaze_off_road", high_risk[-2])
        self.assertIn("gaze_off_road", high_risk[-1])
        self.assertNotIn("gaze_off_road", timeline("road_ahead", (1.2,))[-1])
        tracker.reset()
        timeline("instrument_cluster", (0.0, 0.4, 0.8))
        high_risk = timeline("lap_phone_zone", (1.1, 1.5, 1.9, 2.2))
        self.assertNotIn("gaze_off_road", high_risk[0])
        self.assertIn("gaze_off_road", high_risk[-1])


class ObjectCouplingTests(unittest.TestCase):
    def test_alignment_direction_and_minimum_bbox_distance(self):
        hit = gaze_object_alignment((0, 0), (1, 0, -1), (10, -1, 20, 1), 100)
        miss = gaze_object_alignment((0, 0), (1, 0, -1), (10, 4, 20, 8), 100)
        behind = gaze_object_alignment((0, 0), (1, 0, -1), (-20, -1, -10, 1), 100)
        self.assertEqual((hit["aligned"], hit["angle_deg"], hit["distance_px"], hit["score"]), (True, 0, 0, 1))
        self.assertAlmostEqual(miss["distance_norm"], 0.04)
        self.assertFalse(behind["aligned"])
        self.assertEqual(behind["angle_deg"], 180)
        self.assertIsNone(gaze_object_alignment((0, 0), (0, 0, -1), (10, 0, 20, 1), 100)["angle_deg"])

    def test_mount_suppression_and_aligned_phone_confirm_and_hold(self):
        tracker = make_behavior([PHONE])
        self.addCleanup(tracker.close)
        road = gaze(ray=(0.2, 0.02, -0.98))
        tracker.run(FRAME, head(), eye_gaze=road, timestamp=0)
        self.assertNotIn("phone_use", tracker.candidates)
        self.assertGreater(tracker.last_observation["gaze_alignment"][0]["angle_deg"], 32)
        tracker.run(FRAME, head(), eye_gaze=gaze(valid=False), timestamp=0.1)
        self.assertIn("phone_use", tracker.candidates)

        tracker.reset()
        aligned = gaze("lap_phone_zone", pitch=26)
        for ts in (0, 0.2, 0.44):
            self.assertNotIn("phone_use", labels(tracker.run(FRAME, head(), eye_gaze=aligned, timestamp=ts)))
        events = tracker.run(FRAME, head(), eye_gaze=aligned, timestamp=0.46)
        phone = next(event for event in events if event["label"] == "phone_use")
        self.assertGreaterEqual(phone["conf"], 0.9)
        status = tracker.last_observation
        self.assertIn("gaze_on_phone", status["reasons"]["phone_use"])
        self.assertEqual(status["behavior_meta"]["phone_use"]["gaze_context"], "on_object")
        self.assertTrue(status["gaze_alignment"][0]["aligned"])
        tracker.backend.infer.return_value = ([], [person()])
        for ts in (0.55, 0.85, 1.13):
            self.assertIn("phone_use", labels(tracker.run(FRAME, head(), eye_gaze=aligned, timestamp=ts)))
        held = tracker.last_observation["held_labels"]
        self.assertIn("phone_use", held)
        self.assertNotIn("phone_use", labels(tracker.run(FRAME, head(), eye_gaze=aligned, timestamp=1.35)))

    def test_aligned_cheek_phone_is_phone_use_and_real_call_has_gaze_context(self):
        phone = Detection("phone", 0.93, (177, 88, 193, 118))
        tracker = make_behavior([phone], person(wrist=(184, 107), elbow=(200, 150)), temporal=False)
        self.addCleanup(tracker.close)
        screen = gaze("off_road_other", yaw=-26, ray=(0.35, 0.09, -0.93))
        events = labels(tracker.run(FRAME, head(), eye_gaze=screen, timestamp=0))
        self.assertIn("phone_use", events)
        self.assertNotIn("phone_call", events)
        self.assertIsNotNone(tracker.lock.driver_id)
        events = labels(tracker.run(FRAME, head(), eye_gaze=gaze(ray=(0, 0.1, -0.99)), timestamp=0.3))
        self.assertIn("phone_call", events)
        self.assertNotIn("phone_use", events)
        self.assertIn("gaze_on_road", tracker.last_observation["reasons"]["phone_call"])

    def test_main_config_allows_front_phone_evidence_with_road_gaze(self):
        params = load_params()["behavior_tracker"]
        tracker = make_behavior([PHONE], gaze_coupling=params["gaze_coupling"],
                                confirm_sec=params["confirm_sec"])
        self.addCleanup(tracker.close)
        road = gaze(ray=(0.2, 0.02, -0.98))
        for ts in (0.0, 0.15, 0.30):
            events = tracker.run(FRAME, head(), eye_gaze=road, timestamp=ts)
        self.assertIn("phone_use", labels(events))
        self.assertNotIn("phone_call", labels(events))

    def test_object_context_and_smoking_crop_uses_gaze(self):
        rules = Rules(0.35, "full")
        mouth = (150, 122)
        first = {1: person(wrist=(155, 190), elbow=(176, 177))}
        driver = {1: person(wrist=(150, 126), elbow=(176, 163))}
        rules.analyze(1, first, [], CLASSES, 0, head())
        actions = {"cup": "drinking", "bottle": "drinking", "food": "eating", "cigarette": "smoking"}
        objects = [Detection(label, 0.85, (145, 116, 155, 128)) for label in actions]
        signals, _ = rules.analyze(1, driver, objects, CLASSES, 0.1, head(),
                                   eye_gaze=gaze("lap_phone_zone", pitch=27))
        for action in set(actions.values()):
            self.assertIn("gaze_on_object", signals[action].reasons)
        self.assertTrue(any(item["label"] == "cigarette" and item["aligned"] for item in rules.gaze_alignment))

        tracker = make_behavior(smoking_crop=True)
        self.addCleanup(tracker.close)
        below = person(wrist=(mouth[0], mouth[1] + 63), elbow=(180, 210))
        tracker.backend.infer_objects.return_value = [Detection("cigarette", 0.7, (42, 40, 47, 45))]
        self.assertEqual(tracker.smoking_closeup(FRAME, below, head(), gaze=gaze(ray=(0.2, 0.02, -0.98))), [])
        self.assertEqual(len(tracker.smoking_closeup(FRAME, below, head(), gaze=gaze("lap_phone_zone", pitch=26))), 1)

    def test_passenger_intrusion_gaze_adds_evidence(self):
        driver = person(wrist=(197, 161), elbow=(215, 180))
        intruder = person(275, wrist=(189, 148), elbow=(236, 162))
        people = {1: driver, 2: intruder}
        baseline, _ = Rules(0.35, "intrusion").analyze(1, people, [], CLASSES, 0, head(), eye_gaze=gaze())
        with_gaze, _ = Rules(0.35, "intrusion").analyze(
            1, people, [], CLASSES, 0, head(), eye_gaze=gaze("passenger_side", yaw=48, ray=(0.3, 0, -0.95)),
        )
        self.assertGreater(with_gaze["driver_interference"].conf, baseline["driver_interference"].conf)
        self.assertIn("gaze_diverted_to_intruder", with_gaze["driver_interference"].reasons)
        full, _ = Rules(0.35, "full").analyze(
            1, people, [], CLASSES, 0, head(), eye_gaze=gaze("passenger_side", yaw=48),
        )
        self.assertIn("driver_interference", full)

    def test_active_conflict_rules_attach_gaze_context(self):
        rules = Rules(0.35, "full")
        rules.reaches[(2, "driver")] = deque((0.4, 0.65))
        rules.reaches[(2, "other")] = deque((0.7,))
        rules.shoves[2] = 0.8
        people = {
            1: person(wrist=(197, 161), elbow=(215, 180)),
            2: person(275, wrist=(189, 148), elbow=(236, 162)),
        }
        eye = {**gaze("off_road_other", ray=(0.0, 0.0, -1.0)), "gaze_dynamics": "saccade"}
        found, _ = rules.analyze(1, people, [], CLASSES, 1.0, head(), eye_gaze=eye)
        for label in ("possible_shove", "possible_fight"):
            self.assertIn("gaze_locked_on_opponent", found[label].reasons)

    def test_passenger_gaze_accelerates_interference_confirmation(self):
        driver = person(wrist=(197, 161), elbow=(215, 180))
        passenger = person(275, wrist=(189, 148), elbow=(236, 162))
        tracker = make_behavior(driver=driver, interference="intrusion")
        self.addCleanup(tracker.close)
        tracker.backend.infer.return_value = ([], [driver, passenger])
        for eye, expected in ((gaze(), False), (gaze("passenger_side", yaw=48), True)):
            with self.subTest(zone=eye["gaze_target"]):
                tracker.reset()
                tracker.run(FRAME, head(), eye_gaze=eye, timestamp=0)
                result = tracker.run(FRAME, head(), eye_gaze=eye, timestamp=0.17)
                self.assertEqual("driver_interference" in labels(result), expected)


class FaceAndPipelineCouplingTests(unittest.TestCase):
    def test_upstream_opening_and_hand_or_object_occlusion(self):
        engine = FaceActions()
        sample = head(ear=0.1)
        candidates, _, values = engine.analyze(sample, FACE, [], set(), 0.9, eye_gaze=gaze())
        self.assertEqual(candidates, {})
        self.assertEqual((values["ear_left"], values["ear_right"], values["eyes_closed"], values["mar"]),
                         (0.32, 0.34, False, 0.12))
        local, _, _ = engine.analyze(sample, FACE, [], set(), 0.9)
        self.assertEqual(set(local), {"eyes_closed", "yawning"})
        extreme, _, extreme_values = engine.analyze(
            head(yaw=40), FACE, [], set(), 0.9, eye_gaze={**gaze(valid=False, closed=True), "mar": 0.8},
        )
        self.assertEqual(extreme, {})
        self.assertIs(extreme_values["eyes_closed"], True)
        closed = {**gaze(valid=False, closed=True), "mar": 0.8}
        covered, _, values = engine.analyze(
            sample, FACE, [], set(), 0.9, eye_gaze=closed,
            interactions={"eye_rubbing": Evidence(0.9, FACE)}, rubbed_eye="left",
            objects=[Detection("cup", 0.8, (153, 122, 173, 150))],
        )
        self.assertEqual(covered, {})
        self.assertEqual(values["occlusion_hint"], {"left_eye": True, "right_eye": False, "mouth": True})
        self.assertIsNone(values["eyes_closed"])
        self.assertIsNone(values["mar"])
        hand = np.tile((132, 92), (21, 1))
        _, _, values = engine.analyze(sample, FACE, [hand], set(), 0.9, eye_gaze=closed,
                                      interactions={"eating": Evidence(0.8, FACE)})
        self.assertTrue(values["occlusion_hint"]["right_eye"])
        self.assertTrue(values["mouth_covered"])
        backward, _, values = engine.analyze(
            head(pitch=-32), FACE, [], set(), 0.9, eye_gaze=closed,
            interactions={"drinking": Evidence(0.8, FACE)},
        )
        self.assertEqual(backward, {})
        self.assertTrue(values["tilted_drinking"])

    def test_rubbing_rule_uses_eye_closure_and_fatigue(self):
        rules = Rules(0.35, "full")
        eye = {**gaze(), "left_eye_closed": True, "perclos": 0.27}
        for index, dx in enumerate((7, -7, 7, -7, 7, -7, 7)):
            driver = person(wrist=(165 + dx, 94), elbow=(193, 150))
            found, _ = rules.analyze(1, {1: driver}, [], CLASSES, index * 0.1, head(), eye_gaze=eye)
        self.assertEqual(rules.rubbed_eye, "left")
        self.assertEqual(set(found["eye_rubbing"].reasons), {"eye_closure_cue", "fatigue_cue"})
        self.assertGreater(found["eye_rubbing"].conf, 0.8)

    def test_real_pipeline_passes_eye_profile_and_feedback_and_renders(self):
        eye = mock_eye()
        behavior = make_behavior([PHONE], temporal=False)
        profile = {"user_id": "driver", "gaze_yaw_base": 0.0, "gaze_pitch_base": 0.0}
        params = {name: {"enabled": True} for name in ("head_tracker", "eye_tracker", "behavior_tracker")}
        with (patch("pipeline.HeadTracker") as head_cls,
              patch("perception.eye_tracker.EyeTracker", return_value=eye),
              patch("perception.behavior_tracker.BehaviorTracker", return_value=behavior),
              SmartDMSPipeline(params) as pipeline,
              patch.object(eye, "run", wraps=eye.run) as eye_run,
              patch.object(behavior, "run", wraps=behavior.run) as behavior_run):
            pipeline.profile = profile
            head_cls.return_value.run.return_value = head()
            eye._session.run.return_value = [logits(0), logits(-25)]
            for index in range(2):
                state = pipeline.process_frame(FRAME, index, timestamp=index * 0.1)
            self.assertIs(behavior_run.call_args.kwargs["eye_gaze"], state["eye_gaze"])
            self.assertIs(behavior_run.call_args.kwargs["profile"], profile)
            self.assertIn("phone_use", labels(state["behaviors"]))
            view = DebugView()
            with patch("ui.debug_view.cv2.putText", wraps=cv2.putText) as put_text:
                rendered = view.draw_overlay(FRAME, state)
            rows = [call.args[1] for call in put_text.call_args_list]
            self.assertTrue(any("Head:" in row for row in rows))
            self.assertTrue(any("PitchDown" in row and "lap_phone_zone" in row for row in rows))
            self.assertTrue(any("Eye-in-Head" in row for row in rows))
            self.assertGreater(int(rendered[184, 150].sum()), 0)

            head_cls.return_value.run.return_value = head(ear=0.1)
            behavior.backend.infer.return_value = ([], [person(wrist=(165, 94), elbow=(190, 150))])
            covered = pipeline.process_frame(FRAME, 2, timestamp=0.2)
            self.assertTrue(covered["behavior_observation"]["occlusion_hint"]["left_eye"])
            self.assertNotIn("eyes_closed", labels(covered["behaviors"]))
            self.assertEqual(covered["eye_gaze"]["gaze_invalid_reason"], "eye_occluded")
            self.assertEqual(covered["eye_gaze"]["perclos"], 0.0)
            second = pipeline.process_frame(FRAME, 3, timestamp=0.3)
            self.assertTrue(eye_run.call_args.kwargs["occlusion_hint"]["left_eye"])
            self.assertIsNone(second["eye_gaze"]["eyes_closed"])
            self.assertEqual(second["eye_gaze"]["perclos"], 0.0)
            pipeline.reset()
            pipeline.process_frame(FRAME, 4, timestamp=0.4)
            self.assertIsNone(eye_run.call_args.kwargs["occlusion_hint"])

    def test_old_tracker_signatures_still_receive_frame(self):
        eye = Mock()
        behavior = Mock(last_observation={})
        eye.run = lambda frame, head, profile, *, timestamp: {"timestamp": timestamp}
        behavior.run = Mock(side_effect=lambda frame, head, *, timestamp, frame_id: [{"frame_id": frame_id}])
        params = {name: {"enabled": True} for name in ("head_tracker", "eye_tracker", "behavior_tracker")}
        with (patch("pipeline.HeadTracker") as head_cls,
              patch("perception.eye_tracker.EyeTracker", return_value=eye),
              patch("perception.behavior_tracker.BehaviorTracker", return_value=behavior),
              SmartDMSPipeline(params) as pipeline):
            head_cls.return_value.run.return_value = head()
            state = pipeline.process_frame(FRAME, 7, timestamp=1.25)
            self.assertEqual(state["eye_gaze"], {"timestamp": 1.25})
            self.assertEqual(state["behaviors"], [{"frame_id": 7}])


class ConfigValidationTests(unittest.TestCase):
    def test_label_defaults_demo_and_config_validation(self):
        params = load_params()
        for mapping in (DEFAULT_CONFIRM, EVENT_NAMES, params["behavior_tracker"]["confirm_sec"]):
            self.assertEqual(set(mapping), set(BEHAVIOR_LABELS))
        self.assertTrue(parser().parse_args(["0", "--with-gaze"]).with_gaze)
        with self.assertRaises(ValueError):
            GazeZones(road_yaw_deg=43)
        with self.assertRaises(ValueError):
            EyeTracker({"gaze_enabled": False, "gaze_gating": {"yaw_sign": 0}})
        with self.assertRaises(ValueError):
            GazeCoupling(phone_suppress_deg=10)


if __name__ == "__main__":
    unittest.main()
