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


def match(predictions: list[Interval], truth: list[Interval], cutoff: float) -> tuple[dict, list[float]]:
    scores = {}
    delays = []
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
                delays.append(detected[i].start - expected[j].start)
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


def evaluate(manifest: Path, cutoff: float) -> dict:
    sessions = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not sessions or len({session["id"] for session in sessions}) != len(sessions):
        raise ValueError("Evaluation requires unique session IDs")
    totals = defaultdict(Counter)
    elapsed, passenger_fp, passenger_count, switches, wrong_episodes = 0.0, 0, 0, 0, 0
    latency, delays, identity_sessions = [], [], 0
    for session in sessions:
        predictions, rows, seconds = read_predictions(manifest.parent / session["predictions"])
        driver, passengers = read_annotations(manifest.parent / session["events"])
        result, timing = match(predictions, driver, cutoff)
        for label, counts in result.items():
            totals[label].update(counts)
        delays.extend(timing)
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
            wrong_episodes += identity_errors(manifest.parent / session["driver_frames"], rows)
            identity_sessions += 1
    combined = sum(totals.values(), Counter())
    return {
        "per_label": {label: metrics(counts) for label, counts in totals.items()},
        "overall": metrics(combined),
        "false_positives_per_hour": combined["fp"] * 3600 / elapsed,
        "mean_confirmation_delay_sec": float(np.mean(delays)) if delays else None,
        "p95_confirmation_delay_sec": float(np.percentile(delays, 95)) if delays else None,
        "passenger_only_events": passenger_count,
        "passenger_false_positive_rate": passenger_fp / passenger_count if passenger_count else None,
        "driver_id_changes": switches, "identity_annotated_sessions": identity_sessions,
        "driver_wrong_identity_episodes": wrong_episodes if identity_sessions else None,
        "mean_inference_step_ms": float(np.mean(latency)) if latency else None,
        "p95_inference_step_ms": float(np.percentile(latency, 95)) if latency else None,
        "footage_sec": elapsed,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--temporal-iou", type=float, default=0.3)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not 0 < args.temporal_iou <= 1:
        cli.error("--temporal-iou must be in (0, 1]")
    payload = json.dumps(evaluate(args.manifest, args.temporal_iou), indent=2)
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
