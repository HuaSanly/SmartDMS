from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from utils import get_module_config, load_params

from .inference.driver import DEFAULT_TRACK_ROI
from .inference.types import GAZE_LABELS, HEAD_LABELS, ORIENTATION_LABELS, SKELETON
from .media import Frames, video_writer, write_image
from .tracker import BehaviorTracker


def point(xy) -> tuple[int, int]:
    return tuple(round(float(value)) for value in xy)


FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW = "SmartDMS Driver Monitor"
WIDE_SIZE = (1280, 720)
EVENT_NAMES = {
    "smoking": "Smoking", "phone_call": "Phone call", "phone_use": "Phone use",
    "drinking": "Drinking", "eating": "Eating", "eye_rubbing": "Eye rubbing",
    "driver_interference": "Driver interference", "head_down": "Head down",
    "head_turn_left": "Head turn left", "head_turn_right": "Head turn right",
    "gaze_down": "Gaze down", "gaze_off_road": "Gaze off road",
    "look_left": "Look left", "look_right": "Look right",
    "eyes_closed": "Eyes closed", "yawning": "Yawning",
    "possible_shove": "Possible shove", "possible_fight": "Possible fight",
}


def fit_preview(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_width, target_height = size
    height, width = frame.shape[:2]
    if (width, height) == size:
        return frame
    scale = min(target_width / width, target_height / height)
    fitted_width, fitted_height = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(frame, (fitted_width, fitted_height),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (target_width - fitted_width) // 2, (target_height - fitted_height) // 2
    return cv2.copyMakeBorder(resized, top, target_height - fitted_height - top,
                              left, target_width - fitted_width - left, cv2.BORDER_CONSTANT,
                              value=(24, 31, 38))


def status_panel(canvas: np.ndarray, lines: list[str], color: tuple[int, int, int]) -> None:
    height, width = canvas.shape[:2]
    margin = max(2, min(14, width // 35, height // 24))
    padding = max(4, margin // 2)
    usable = max(1, width - 2 * (margin + padding))
    row_height = max(14, min(27, round(height / 26), height // max(6, len(lines) + 2)))
    rows = []
    for index, line in enumerate(lines[:max(1, (height - 2 * margin - padding) // row_height)]):
        scale = min((0.68 if index == 0 else 0.56), row_height / 32)
        thickness = 2 if index == 0 else 1
        measured, _ = cv2.getTextSize(line, FONT, scale, thickness)
        scale *= min(1, usable / max(1, measured[0]))
        measured, _ = cv2.getTextSize(line, FONT, scale, thickness)
        rows.append((line, scale, thickness, measured[0]))
    right = min(width - 1, margin + 2 * padding + max(row[3] for row in rows))
    bottom = min(height - 1, margin + padding + len(rows) * row_height)
    cv2.rectangle(canvas, (margin, margin), (right, bottom), (24, 31, 38), -1)
    cv2.rectangle(canvas, (margin, margin), (margin + 2, bottom), color, -1)
    for index, (line, scale, thickness, _) in enumerate(rows):
        xy = (margin + padding, margin + (index + 1) * row_height - 2)
        cv2.putText(canvas, line, xy, FONT, scale, color if index == 0 else (235, 241, 247),
                    thickness, cv2.LINE_AA)


def draw(frame: np.ndarray, tracker: BehaviorTracker, events: list[dict],
         fps: float, inference_ms: float, image: bool, *, debug: bool = False,
         with_head: bool = False, with_gaze: bool = False, notice: str = "") -> np.ndarray:
    canvas = frame.copy()
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = tracker.roi
    left, top, right, bottom = round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)
    if debug:
        cv2.rectangle(canvas, (left, top), (right, bottom), (187, 160, 68), 1)
    else:
        length = max(5, min(20, (right - left) // 5, (bottom - top) // 5))
        color = (132, 214, 158) if tracker.last_observation["driver_visible"] else (187, 160, 68)
        for x, dx in ((left, length), (right, -length)):
            for y, dy in ((top, length), (bottom, -length)):
                cv2.line(canvas, (x + dx, y), (x, y), color, 2, cv2.LINE_AA)
                cv2.line(canvas, (x, y), (x, y + dy), color, 2, cv2.LINE_AA)
    for track_id, person in (tracker.people.items() if debug else ()):
        driver = track_id == tracker.lock.driver_id
        color = (100, 235, 139) if driver else (202, 139, 222)
        if debug:
            cv2.rectangle(canvas, point(person.bbox[:2]), point(person.bbox[2:]), color, 1)
            cv2.putText(canvas, f"{'driver' if driver else 'other'} #{track_id} {person.conf:.2f}",
                        point((person.bbox[0], max(15, person.bbox[1]))), FONT, 0.48, color, 1, cv2.LINE_AA)
        for first, second in SKELETON:
            a = person.point(first, tracker.minimum)
            b = person.point(second, tracker.minimum)
            if a is not None and b is not None:
                cv2.line(canvas, point(a), point(b), color, 2 if driver or debug else 1, cv2.LINE_AA)
        if debug:
            for index in range(13):
                keypoint = person.point(index, tracker.minimum)
                if keypoint is not None:
                    cv2.circle(canvas, point(keypoint), 3, color, -1, cv2.LINE_AA)
    if debug:
        for item in tracker.objects:
            color = (0, 210, 255)
            cv2.rectangle(canvas, point(item.bbox[:2]), point(item.bbox[2:]), color, 2)
            cv2.putText(canvas, f"{item.label} {item.conf:.2f}",
                        point((item.bbox[0], max(15, item.bbox[1]))), FONT, 0.5, color, 1, cv2.LINE_AA)
        for a, b in tracker.rules.links:
            cv2.line(canvas, point(a), point(b), (0, 255, 255), 2)
    interference = any(event["label"] == "driver_interference" for event in events)
    protection = tracker.rules.protection
    if protection and (debug or interference):
        color = (255, 205, 30)
        if protection.head:
            cv2.circle(canvas, point(protection.head[0]), round(protection.head[1]), color, 1)
        if protection.torso:
            cv2.rectangle(canvas, point(protection.torso[:2]), point(protection.torso[2:]), color, 1)
        for a, b in protection.arms:
            cv2.line(canvas, point(a), point(b), color, 2, cv2.LINE_AA)
            cv2.circle(canvas, point(b), round(protection.arm_radius), color, 1)
    if debug or interference:
        for a, b in tracker.rules.intrusions:
            cv2.line(canvas, point(a), point(b), (65, 87, 246), 4)
    status = tracker.last_observation
    expected = {"phone_call", "phone_use", "smoking", "drinking"}
    if with_head:
        expected.update(HEAD_LABELS)
        if not with_gaze:
            expected.difference_update(GAZE_LABELS)
    missing = expected.difference(status["observed_labels"], status["unsupported_labels"])
    recovering = status["driver_lock"] == "lost" and status["driver_id"] in tracker.lock.tracks
    if status["driver_lock"] == "lost":
        title = "RECOVERING DRIVER" if recovering else "DRIVER LOST"
        tone = (108, 197, 251)
    elif status["state"] != "observed" and status["driver_lock"] == "searching" and not image:
        title, tone = "LOOKING FOR DRIVER", (108, 197, 251)
    elif status["state"] != "observed":
        title, tone = "OBSERVATION UNAVAILABLE", (108, 197, 251)
    elif image:
        title, tone = "SINGLE FRAME", (194, 205, 235)
    elif events:
        title, tone = "ALERT", (110, 149, 252)
    elif with_head and all(label in missing for label in HEAD_LABELS if label not in GAZE_LABELS):
        title, tone = "FACE NOT IN VIEW", (108, 197, 251)
    else:
        title, tone = "MONITORING", (150, 230, 162)
    lock = "RECOVERING" if recovering else status["driver_lock"].upper()
    if status["driver_id"] is not None:
        lock += f" #{status['driver_id']}"
    device = f"{tracker.onnx_device.upper()} " if tracker.onnx_device else ""
    lines = [title, f"Driver {lock}   |   {fps:.1f} FPS   |   {device}Infer {inference_ms:.0f} ms"] if debug else [title]
    if notice:
        lines.append(notice)
    if status["driver_lock"] == "lost" and not recovering:
        lines.append("R: reselect with the driver alone in the ROI")
    if status["driver_lock_reason"] == "ambiguous_candidates":
        lines.append("Keep only the driver in the ROI")
    if not debug and status["driver_lock"] == "searching":
        lines.append("Move into the center frame")
    active = {event["label"] for event in events}
    for event in events:
        label = event["label"]
        if not debug and label == "driver_interference" and active.intersection(("possible_shove", "possible_fight")):
            continue
        hold = " (held)" if label in status["held_labels"] else ""
        confidence = f"   {event['conf']:.0%}" if debug else ""
        lines.append(f"{EVENT_NAMES[label]}{hold}{confidence}   {event['duration_sec']:.1f}s")
    reasons = status["reasons"].get("driver_interference", ())
    if reasons and debug:
        lines.extend(reason.replace("_", " ").capitalize() for reason in reasons)
    if image or debug:
        lines.extend(f"Candidate: {EVENT_NAMES[label]} {signal.conf:.0%}"
                     for label, signal in tracker.candidates.items() if label not in active)
    if debug:
        lines.append(f"Source {width}x{height}  |  Objects {len(tracker.objects)}")
        if status["cached"]:
            lines.append("Object and pose sample: cached")
        if status["driver_visible"] and missing:
            lines.append("Unavailable: " + ", ".join(EVENT_NAMES[label] for label in sorted(missing)))
        if status["unsupported_labels"] and status["driver_visible"]:
            lines.append("Model unavailable: " + ", ".join(EVENT_NAMES[label]
                                                         for label in status["unsupported_labels"]))
        head = status["orientation"]
        for axis in ("pitch", "yaw"):
            angle = head.get(f"head_{axis}_delta_deg")
            if angle is not None:
                lines.append(f"Head {axis} delta {angle:+.1f} deg")
        if with_gaze and head:
            lines.append(f"Gaze {head['gaze_zone']}  |  Attention {head['attention_source']}")
        values = status["face_actions"]
        geometry = [f"{key.replace('_', ' ').capitalize()} {values[key]:.2f}"
                    for key in ("eye_opening", "mouth_opening") if values.get(key) is not None]
        if values.get("mouth_covered"):
            geometry.append("Mouth covered")
        if geometry:
            lines.append("  |  ".join(geometry))
    elif not image:
        lines.append(("C Calibrate   " if with_head else "") + "D Diagnostics   Q Exit")
    status_panel(canvas, lines, tone)
    return canvas


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="SmartDMS behavior and pose demo")
    cli.add_argument("source", help="Camera index, image file, or video file")
    cli.add_argument("--config", type=Path)
    cli.add_argument("--detect", type=Path)
    cli.add_argument("--pose", type=Path)
    cli.add_argument("--onnx-device", choices=("auto", "cpu", "cuda"), help="Execution device for the two ONNX models")
    cli.add_argument("--stride", type=int)
    cli.add_argument("--camera-size", nargs=2, type=int, default=WIDE_SIZE, metavar=("WIDTH", "HEIGHT"),
                     help="Requested camera capture size (default: 1280 720)")
    cli.add_argument("--window-size", nargs=2, type=int, default=WIDE_SIZE, metavar=("WIDTH", "HEIGHT"),
                     help="Initial wide preview size (default: 1280 720)")
    cli.add_argument("--driver-roi", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                     help="Normalized driver-seat monitoring area")
    cli.add_argument("--objects-only", action="store_true")
    cli.add_argument("--no-temporal", action="store_true")
    cli.add_argument("--no-driver-filter", action="store_true")
    cli.add_argument("--interference", choices=("intrusion", "crossing", "full"))
    cli.add_argument("--mode", choices=("presentation", "debug"), default="presentation")
    cli.add_argument("--with-head", action="store_true", help="Use the existing HeadTracker for orientation")
    cli.add_argument("--with-gaze", action="store_true", help="Enable head, eye and gaze tracking")
    cli.add_argument("--head-baseline", nargs=2, type=float, metavar=("PITCH", "YAW"),
                     help="Neutral head pitch and yaw in degrees")
    cli.add_argument("--output", type=Path, help="Annotated image, .mp4 or .avi")
    cli.add_argument("--jsonl", type=Path, help="One record per input frame")
    cli.add_argument("--no-display", action="store_true")
    cli.add_argument("--max-frames", type=int)
    return cli


def config_for(args) -> dict:
    params = load_params(args.config)
    config = get_module_config("behavior_tracker", params)
    if "driver_roi" in params:
        config.setdefault("driver_roi", params["driver_roi"])
    config.setdefault("driver_selection", "seat")
    config.setdefault("hand_path", "weights/hand_landmarker.task")
    config.setdefault("phone_detect_path", "weights/behavior_coco.onnx")
    config.setdefault("phone_use_front", True)
    config.setdefault("smoking_crop", True)
    if (args.config is None and config["driver_selection"] == "seat"
            and tuple(config.get("driver_roi", ())) == DEFAULT_TRACK_ROI):
        config.pop("driver_roi")
    orientation = dict(config.get("head_orientation", {}))
    if args.with_gaze:
        gating = get_module_config("eye_tracker", params).get("gaze_gating") or {}
        if "yaw_sign" in gating:
            orientation["yaw_sign"] = gating["yaw_sign"]
    if "down_enter_deg" not in orientation and "down_exit_deg" not in orientation:
        orientation.update(down_enter_deg=18.0, down_exit_deg=12.0)
    if "look_enter_deg" not in orientation and "look_exit_deg" not in orientation:
        orientation.update(look_enter_deg=22.0, look_exit_deg=14.0)
    config["head_orientation"] = orientation
    for key, value in (("detect_path", args.detect), ("pose_path", args.pose), ("driver_roi", args.driver_roi),
                       ("stride", args.stride), ("interference", args.interference),
                       ("onnx_device", args.onnx_device)):
        if value is not None:
            config[key] = value
    if args.objects_only:
        config["interaction"] = "objects"
    if args.no_temporal:
        config["temporal"] = False
    if args.no_driver_filter:
        config["filter_driver"] = False
    return config


def demo(args, tracker: BehaviorTracker) -> dict:
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    source = Path(args.source).resolve()
    outputs = [output.resolve() for output in (args.output, args.jsonl) if output]
    if source in outputs or len(set(outputs)) != len(outputs):
        raise ValueError("Source and output paths must be distinct")
    camera_size, window_size = tuple(args.camera_size), tuple(args.window_size)
    if min(*camera_size, *window_size) < 1:
        raise ValueError("--camera-size and --window-size must be positive")
    with ExitStack() as stack:
        frames = stack.enter_context(Frames(args.source, camera_size=camera_size))
        head_tracker = None
        eye_tracker = None
        occlusion_hint = None
        profile = None
        if args.head_baseline is not None:
            profile = dict(zip(("pitch_base", "yaw_base"), args.head_baseline))
        params = load_params(args.config)
        if (args.with_head or args.with_gaze) and tracker.interaction != "objects":
            from perception.head_tracker import HeadTracker

            head_config = get_module_config("head_tracker", params)
            head_config["running_mode"] = "image" if frames.image else "video"
            head_config.setdefault("driver_roi", tracker.roi)
            head_tracker = HeadTracker(head_config)
            stack.callback(head_tracker.close)
        if args.with_gaze and head_tracker is not None:
            from perception.eye_tracker import EyeTracker

            eye_config = get_module_config("eye_tracker", params)
            gating = dict(eye_config.get("gaze_gating") or {})
            for key, value in (("yaw_sign", tracker.orientation.yaw_sign),
                               ("head_pitch_sign", tracker.orientation.pitch_sign),
                               ("head_pitch_base", tracker.orientation.pitch_base),
                               ("head_yaw_base", tracker.orientation.yaw_base)):
                gating.setdefault(key, value)
            eye_tracker = EyeTracker({**eye_config, "gaze_enabled": True, "gaze_gating": gating})
            stack.callback(eye_tracker.close)
        if not args.no_display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
            cv2.resizeWindow(WINDOW, *window_size)
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
        log = stack.enter_context(args.jsonl.open("w", encoding="utf-8")) if args.jsonl else None
        writer = None
        origin = None
        start = time.perf_counter()
        latency = []
        count = 0
        last_ms = 0.0
        last_head_ms = -1
        notice, notice_until = "", 0.0
        debug = args.mode == "debug"
        for index, timestamp, frame in frames:
            if origin is None:
                origin = timestamp
            before = time.perf_counter()
            relative = timestamp - origin
            head = None
            if head_tracker is not None:
                last_head_ms = max(last_head_ms + 1, round(relative * 1000))
                head = head_tracker.run(frame, timestamp_ms=last_head_ms)
            eye_gaze = (eye_tracker.run(frame, head, profile, timestamp=relative, occlusion_hint=occlusion_hint)
                        if eye_tracker is not None else None)
            events = tracker.run(frame, head, timestamp=relative, frame_id=index, single_frame=frames.image,
                                 profile=profile, eye_gaze=eye_gaze)
            occlusion_hint = tracker.last_observation["occlusion_hint"] if head and head.get("detected") else None
            if eye_tracker is not None and occlusion_hint is not None:
                eye_tracker.apply_occlusion(
                    eye_gaze, relative, occlusion_hint,
                    eyes_unreliable=tracker.face_sample.get("tilted_drinking", False),
                )
            step_ms = (time.perf_counter() - before) * 1000
            if not tracker.last_observation["cached"]:
                last_ms = step_ms
                latency.append(step_ms)
            count += 1
            fps = count / max(time.perf_counter() - start, 1e-9)
            if log:
                log.write(json.dumps({
                    "frame_id": index, "timestamp": timestamp - origin,
                    "observation": tracker.last_observation, "behaviors": events,
                    "gaze_zone": eye_gaze["gaze_target"] if eye_gaze is not None else None,
                    "gaze_valid": eye_gaze["gaze_valid"] if eye_gaze is not None else None,
                    "gaze_confidence": eye_gaze["gaze_confidence"] if eye_gaze is not None else None,
                    "candidates": sorted(tracker.candidates), "objects": len(tracker.objects),
                    "people": len(tracker.people), "step_ms": step_ms,
                    "driver_bbox": (tracker.people[tracker.lock.driver_id].bbox
                                    if tracker.lock.driver_id in tracker.people else None),
                }) + "\n")
            if args.output or not args.no_display:
                canvas = draw(frame, tracker, events, fps, last_ms, frames.image,
                              debug=debug, with_head=head_tracker is not None,
                              with_gaze=eye_tracker is not None,
                              notice=notice if relative < notice_until else "")
                if args.output:
                    if frames.image:
                        write_image(args.output, canvas)
                    else:
                        if writer is None:
                            writer = video_writer(args.output, (canvas.shape[1], canvas.shape[0]), frames.fps or 30)
                            stack.callback(writer.release)
                        writer.write(canvas)
                if not args.no_display:
                    cv2.imshow(WINDOW, fit_preview(canvas, window_size))
                    key = cv2.waitKey(0 if frames.image else 1) & 0xff
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if key in (ord("r"), ord("R")):
                        tracker.reset()
                        if head_tracker is not None:
                            head_tracker.reset()
                        if eye_tracker is not None:
                            eye_tracker.reset()
                        occlusion_hint = None
                        profile = dict(zip(("pitch_base", "yaw_base"), args.head_baseline)) if args.head_baseline else None
                    if key in (ord("d"), ord("D")):
                        debug = not debug
                    if key in (ord("c"), ord("C")) and head_tracker is not None:
                        angles = (head or {}).get("euler_angles") or {}
                        if all(axis in angles for axis in ("pitch", "yaw")) and tracker.orientation_sample:
                            profile = {**(profile or {}), "pitch_base": angles["pitch"], "yaw_base": angles["yaw"]}
                            opening = tracker.face_sample.get("eye_opening")
                            if opening is not None and opening > 0.12:
                                profile["ear_base"] = opening
                            for label in ORIENTATION_LABELS:
                                tracker.events.pop(label, None)
                            notice = "Forward reference saved"
                        else:
                            notice = "Face the camera to calibrate"
                        notice_until = relative + 2.0
            if count == args.max_frames:
                break
    return {"frames": count, "inferences": len(latency), "onnx_device": tracker.onnx_device,
            "mean_step_ms": round(float(np.mean(latency)), 2),
            "p95_step_ms": round(float(np.percentile(latency, 95)), 2),
            "fps": round(count / max(time.perf_counter() - start, 1e-9), 2),
            "source_size": [frame.shape[1], frame.shape[0]],
            "objects_last_frame": len(tracker.objects), "people_last_frame": len(tracker.people)}


def main() -> None:
    args = parser().parse_args()
    tracker = BehaviorTracker(config_for(args))
    try:
        print(json.dumps(demo(args, tracker), indent=2))
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
