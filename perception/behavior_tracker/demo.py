from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from utils import get_module_config, load_params

from .inference.types import SKELETON
from .media import Frames, video_writer, write_image
from .tracker import BehaviorTracker


def point(xy) -> tuple[int, int]:
    return tuple(round(float(value)) for value in xy)


def draw(frame: np.ndarray, tracker: BehaviorTracker, events: list[dict],
         fps: float, inference_ms: float, image: bool) -> np.ndarray:
    canvas = frame.copy()
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = tracker.roi
    cv2.rectangle(canvas, point((x1 * width, y1 * height)), point((x2 * width, y2 * height)),
                  (255, 200, 55), 1)
    for track_id, person in tracker.people.items():
        driver = track_id == tracker.lock.driver_id
        color = (70, 225, 90) if driver else (200, 120, 255)
        cv2.rectangle(canvas, point(person.bbox[:2]), point(person.bbox[2:]), color, 1)
        cv2.putText(canvas, f"{'driver' if driver else 'passenger'} #{track_id} {person.conf:.2f}",
                    point(person.bbox[:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        for first, second in SKELETON:
            a = person.point(first, tracker.minimum)
            b = person.point(second, tracker.minimum)
            if a is not None and b is not None:
                cv2.line(canvas, point(a), point(b), color, 2, cv2.LINE_AA)
        for index in range(13):
            keypoint = person.point(index, tracker.minimum)
            if keypoint is not None:
                cv2.circle(canvas, point(keypoint), 3, color, -1, cv2.LINE_AA)
    for item in tracker.objects:
        color = (0, 210, 255)
        cv2.rectangle(canvas, point(item.bbox[:2]), point(item.bbox[2:]), color, 2)
        cv2.putText(canvas, f"{item.label} {item.conf:.2f}", point(item.bbox[:2]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    protection = tracker.rules.protection
    if protection:
        color = (255, 205, 30)
        if protection.head:
            cv2.circle(canvas, point(protection.head[0]), round(protection.head[1]), color, 1)
        if protection.torso:
            cv2.rectangle(canvas, point(protection.torso[:2]), point(protection.torso[2:]), color, 1)
        for a, b in protection.arms:
            cv2.line(canvas, point(a), point(b), color, 2, cv2.LINE_AA)
            cv2.circle(canvas, point(b), round(protection.arm_radius), color, 1)
    for a, b in tracker.rules.links:
        cv2.line(canvas, point(a), point(b), (0, 255, 255), 2)
    for a, b in tracker.rules.intrusions:
        cv2.line(canvas, point(a), point(b), (40, 30, 255), 4)
    status = tracker.last_observation
    lines = [f"{status['state']} | {fps:.1f} FPS | inference {inference_ms:.1f} ms"]
    if status["unsupported_labels"]:
        lines.append("Unsupported: " + ", ".join(status["unsupported_labels"]))
    lines += [f"{event['label']} {event['duration_sec']:.2f}s  {event['conf']:.2f}"
              for event in events]
    if image:
        lines += [f"Candidate: {label} {signal.conf:.2f}" for label, signal in tracker.candidates.items()]
    lines += [", ".join(reasons) for reasons in status["reasons"].values()]
    for index, line in enumerate(lines):
        xy = (12, 24 + index * 22)
        cv2.putText(canvas, line, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 250, 250), 1, cv2.LINE_AA)
    return canvas


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="SmartDMS behavior and pose demo")
    cli.add_argument("source", help="Camera index, image file, or video file")
    cli.add_argument("--config", type=Path)
    cli.add_argument("--detect", type=Path)
    cli.add_argument("--pose", type=Path)
    cli.add_argument("--stride", type=int)
    cli.add_argument("--objects-only", action="store_true")
    cli.add_argument("--no-temporal", action="store_true")
    cli.add_argument("--no-driver-filter", action="store_true")
    cli.add_argument("--interference", choices=("intrusion", "crossing", "full"))
    cli.add_argument("--output", type=Path, help="Annotated image, .mp4 or .avi")
    cli.add_argument("--jsonl", type=Path, help="One record per input frame")
    cli.add_argument("--no-display", action="store_true")
    cli.add_argument("--max-frames", type=int)
    return cli


def config_for(args) -> dict:
    config = get_module_config("behavior_tracker", load_params(args.config))
    for key, value in (("detect_path", args.detect), ("pose_path", args.pose),
                       ("stride", args.stride), ("interference", args.interference)):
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
    with ExitStack() as stack:
        frames = stack.enter_context(Frames(args.source))
        if not args.no_display:
            stack.callback(cv2.destroyAllWindows)
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
        log = stack.enter_context(args.jsonl.open("w", encoding="utf-8")) if args.jsonl else None
        writer = None
        origin = None
        start = time.perf_counter()
        latency = []
        count = 0
        last_ms = 0.0
        for index, timestamp, frame in frames:
            if origin is None:
                origin = timestamp
            before = time.perf_counter()
            events = tracker.run(frame, timestamp=timestamp - origin, frame_id=index, single_frame=frames.image)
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
                    "candidates": sorted(tracker.candidates), "objects": len(tracker.objects),
                    "people": len(tracker.people), "step_ms": step_ms,
                    "driver_bbox": (tracker.people[tracker.lock.driver_id].bbox
                                    if tracker.lock.driver_id in tracker.people else None),
                }) + "\n")
            if args.output or not args.no_display:
                canvas = draw(frame, tracker, events, fps, last_ms, frames.image)
                if args.output:
                    if frames.image:
                        write_image(args.output, canvas)
                    else:
                        if writer is None:
                            writer = video_writer(args.output, (canvas.shape[1], canvas.shape[0]), frames.fps or 30)
                            stack.callback(writer.release)
                        writer.write(canvas)
                if not args.no_display:
                    cv2.imshow("SmartDMS behavior", canvas)
                    if cv2.waitKey(0 if frames.image else 1) & 0xff in (ord("q"), 27):
                        break
            if count == args.max_frames:
                break
    return {"frames": count, "inferences": len(latency),
            "mean_step_ms": round(float(np.mean(latency)), 2),
            "p95_step_ms": round(float(np.percentile(latency, 95)), 2),
            "fps": round(count / max(time.perf_counter() - start, 1e-9), 2),
            "objects_last_frame": len(tracker.objects), "people_last_frame": len(tracker.people)}


def main() -> None:
    args = parser().parse_args()
    print(json.dumps(demo(args, BehaviorTracker(config_for(args))), indent=2))


if __name__ == "__main__":
    main()
