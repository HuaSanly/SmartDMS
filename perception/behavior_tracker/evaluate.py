"""Evaluate confirmed behavior events and driver tracking against annotated video."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .inference.geometry import iou
from .inference.types import BEHAVIOR_LABELS


@dataclass(frozen=True)
class Interval:
    label: str
    start: float
    end: float

    def overlap(self, other: Interval) -> float:
        return max(0.0, min(self.end, other.end) - max(self.start, other.start))


def read_annotations(path: Path) -> tuple[list[Interval], list[Interval]]:
    driver, passengers = [], []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            label = row["label"]
            start, end = float(row["start_sec"]), float(row["end_sec"])
            role = row["is_driver"]
            if (label not in BEHAVIOR_LABELS or not row["person_id"] or role not in ("0", "1")
                    or not math.isfinite(end) or not 0 <= start < end):
                raise ValueError(f"Invalid annotation in {path}: {row}")
            (driver if role == "1" else passengers).append(Interval(label, start, end))
    return driver, passengers


def read_predictions(path: Path) -> tuple[list[Interval], list[dict], float]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    times = np.array([float(row["timestamp"]) for row in rows])
    if len(rows) < 2 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError(f"Expected strictly increasing video timestamps: {path}")
    active: dict[str, float] = {}
    intervals = []
    end = float(times[-1] + np.median(np.diff(times)))
    for timestamp, row in zip(times, rows):
        confirmed = {event["label"] for event in row["behaviors"]}
        for label in set(active) - confirmed:
            intervals.append(Interval(label, active.pop(label), float(timestamp)))
        for label in confirmed:
            active.setdefault(label, float(timestamp))
    intervals.extend(Interval(label, start, end) for label, start in active.items())
    return intervals, rows, end - float(times[0])


def match(predictions: list[Interval], truth: list[Interval],
          cutoff: float) -> tuple[dict[str, Counter], dict[str, list[float]]]:
    scores = {}
    delays = defaultdict(list)
    for label in BEHAVIOR_LABELS:
        expected = [row for row in truth if row.label == label]
        detected = [row for row in predictions if row.label == label]
        pairs = []
        for i, prediction in enumerate(detected):
            for j, target in enumerate(expected):
                overlap = prediction.overlap(target)
                union = max(prediction.end, target.end) - min(prediction.start, target.start)
                if overlap / union >= cutoff:
                    pairs.append((overlap / union, i, j))
        used_predictions, used_truth = set(), set()
        for _, i, j in sorted(pairs, reverse=True):
            if i not in used_predictions and j not in used_truth:
                used_predictions.add(i)
                used_truth.add(j)
                delays[label].append(detected[i].start - expected[j].start)
        scores[label] = Counter(tp=len(used_truth), fp=len(detected) - len(used_predictions),
                                fn=len(expected) - len(used_truth))
    return scores, delays


def identity_errors(path: Path, rows: list[dict]) -> int:
    by_frame = {row["frame_id"]: row for row in rows}
    errors = 0
    was_wrong = False
    with path.open(encoding="utf-8-sig", newline="") as file:
        last = -1
        for row in csv.DictReader(file):
            frame_id = int(row["frame_id"])
            if frame_id <= last or frame_id not in by_frame or row["visible"] not in ("0", "1"):
                raise ValueError(f"Invalid driver annotation for frame {frame_id}: {path}")
            last = frame_id
            actual = by_frame[frame_id]["driver_bbox"]
            expected = None if row["visible"] == "0" else tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            wrong = actual is not None and (expected is None or iou(expected, actual) < 0.3)
            errors += int(wrong and not was_wrong)
            was_wrong = wrong
    return errors


def metrics(counts: Counter) -> dict:
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def evaluate_sessions(sessions: list[dict], base: Path, cutoff: float) -> dict:
    totals = defaultdict(Counter)
    elapsed, passenger_fp, passenger_count, switches, wrong_episodes = 0.0, 0, 0, 0, 0
    latency, identity_sessions = [], 0
    delays = defaultdict(list)
    coverage_seconds = Counter()
    scored_seconds = Counter()
    for session in sessions:
        predictions, rows, seconds = read_predictions(base / session["predictions"])
        driver, passengers = read_annotations(base / session["events"])
        labels = set(session.get("scored_labels", BEHAVIOR_LABELS))
        if not labels or not labels <= set(BEHAVIOR_LABELS):
            raise ValueError(f"{session['id']}: scored_labels must be behavior codes")
        if any(event.label not in labels for event in driver + passengers):
            raise ValueError(f"{session['id']}: annotation outside scored_labels")
        predictions = [event for event in predictions if event.label in labels]
        result, timing = match(predictions, driver, cutoff)
        for label, counts in result.items():
            if label in labels:
                totals[label].update(counts)
                delays[label].extend(timing[label])
        timestamps = [row["timestamp"] for row in rows]
        finish = timestamps[0] + seconds
        for index, (row, until) in enumerate(zip(rows, timestamps[1:] + [finish])):
            observed = row["observation"].get("observed_labels")
            if observed is None:
                continue
            span = until - timestamps[index]
            for label in labels:
                scored_seconds[label] += span
                if label in observed:
                    coverage_seconds[label] += span
        elapsed += seconds
        latency.extend(row["step_ms"] for row in rows if not row["observation"]["cached"])
        for passenger in passengers:
            if any(passenger.label == item.label and passenger.overlap(item) > 0 for item in driver):
                continue
            passenger_count += 1
            passenger_fp += any(passenger.label == item.label and passenger.overlap(item) > 0
                                for item in predictions)
        ids = [row["observation"]["driver_id"] for row in rows if row["observation"]["driver_id"] is not None]
        switches += sum(a != b for a, b in zip(ids, ids[1:]))
        if "driver_frames" in session:
            wrong_episodes += identity_errors(base / session["driver_frames"], rows)
            identity_sessions += 1
    combined = sum(totals.values(), Counter())
    all_delays = [delay for values in delays.values() for delay in values]
    return {
        "session_count": len(sessions),
        "per_label": {label: {**metrics(totals[label]),
                              "mean_confirmation_delay_sec": mean(delays[label]),
                              "p95_confirmation_delay_sec": p95(delays[label]),
                              "observed_fraction": (coverage_seconds[label] / scored_seconds[label]
                                                    if scored_seconds[label] else None)}
                      for label in BEHAVIOR_LABELS if label in totals},
        "overall": metrics(combined),
        "false_positives_per_hour": combined["fp"] * 3600 / elapsed,
        "mean_confirmation_delay_sec": mean(all_delays),
        "p95_confirmation_delay_sec": p95(all_delays),
        "passenger_only_events": passenger_count,
        "passenger_false_positive_rate": passenger_fp / passenger_count if passenger_count else None,
        "driver_id_changes": switches, "identity_annotated_sessions": identity_sessions,
        "driver_wrong_identity_episodes": wrong_episodes if identity_sessions else None,
        "mean_inference_step_ms": mean(latency),
        "p95_inference_step_ms": p95(latency),
        "footage_sec": elapsed,
    }


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def p95(values: list[float]) -> float | None:
    return float(np.percentile(values, 95)) if values else None


def load_sessions(manifest: Path) -> list[dict]:
    sessions = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not sessions or len({session["id"] for session in sessions}) != len(sessions):
        raise ValueError("Evaluation requires unique session IDs")
    return sessions


def evaluate(manifest: Path, cutoff: float) -> dict:
    sessions = load_sessions(manifest)
    result = evaluate_sessions(sessions, manifest.parent, cutoff)
    conditions = defaultdict(list)
    for session in sessions:
        tags = session.get("conditions", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) and tag for tag in tags):
            raise ValueError(f"{session['id']}: conditions must be a list of nonempty strings")
        for tag in set(tags):
            conditions[tag].append(session)
    if conditions:
        result["per_condition"] = {
            tag: evaluate_sessions(sessions, manifest.parent, cutoff)
            for tag, sessions in sorted(conditions.items())
        }
    return result


def run_videos(manifest: Path, directory: Path, config: Path | None, with_head: bool) -> Path:
    from .demo import config_for, demo, parser
    from .media import IMAGE_SUFFIXES
    from .tracker import BehaviorTracker

    sessions = load_sessions(manifest)
    directory.mkdir(parents=True, exist_ok=False)
    tracker = None
    try:
        for index, session in enumerate(sessions, 1):
            source = (manifest.parent / session["video"]).resolve()
            if not source.is_file() or source.suffix.lower() in IMAGE_SUFFIXES:
                raise ValueError(f"{session['id']}: expected a local video file")
            session["video"] = str(source)
            for key in ("events", "driver_frames"):
                if key in session:
                    session[key] = str((manifest.parent / session[key]).resolve())
            session["predictions"] = f"{index:03d}.jsonl"
            argv = [str(source), "--no-display", "--jsonl", str(directory / session["predictions"])]
            if config:
                argv.extend(("--config", str(config)))
            if with_head:
                argv.append("--with-head")
                if (baseline := session.get("head_baseline")) is not None:
                    if not isinstance(baseline, list) or len(baseline) != 2:
                        raise ValueError(f"{session['id']}: head_baseline must be [pitch, yaw] in degrees")
                    argv.extend(("--head-baseline", *map(str, baseline)))
            options = parser().parse_args(argv)
            if tracker is None:
                tracker = BehaviorTracker(config_for(options))
            tracker.reset()
            session["runtime"] = demo(options, tracker)
    finally:
        if tracker is not None:
            tracker.close()
    result = directory / "sessions.json"
    result.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--temporal-iou", type=float, default=0.3)
    cli.add_argument("--run-videos", type=Path, metavar="NEW_RUN_DIR",
                     help="Run each manifest video and save frame logs before evaluation")
    cli.add_argument("--config", type=Path, help="Configuration to use with --run-videos")
    cli.add_argument("--with-head", action="store_true", help="Use HeadTracker with --run-videos")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not 0 < args.temporal_iou <= 1:
        cli.error("--temporal-iou must be in (0, 1]")
    if args.run_videos:
        manifest = run_videos(args.manifest, args.run_videos, args.config, args.with_head)
    else:
        if args.config or args.with_head:
            cli.error("--config and --with-head require --run-videos")
        manifest = args.manifest
    payload = json.dumps(evaluate(manifest, args.temporal_iou), indent=2)
    output = args.output or (manifest.parent / "report.json" if args.run_videos else None)
    if output:
        output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
