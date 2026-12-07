"""Score original COCO, DMS checkpoints and ONNX on identical DMS labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from ..inference.geometry import iou
from ..inference.onnx_backend import OnnxModel
from ..inference.types import OBJECT_NAMES, Detection
from ..media import IMAGE_SUFFIXES, read_image
from .collect import xyxy
from .dataset import load_labels


def predictor(weights, imgsz, device, minimum):
    if weights.suffix.lower() == ".onnx":
        runtime = OnnxModel(weights, "detect", minimum, 4)
        return runtime.infer
    from ultralytics import YOLO

    from ..inference.types import object_class_map

    model = YOLO(str(weights), task="detect")
    mapping = object_class_map(model.names)

    def predict(frame):
        result, = model.predict(frame, rect=False, nms=False, imgsz=imgsz, device=device,
                                conf=minimum, verbose=False)
        boxes = result.boxes
        return [Detection(mapping[int(category)], float(conf), tuple(map(float, bbox)))
                for category, conf, bbox in zip(boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(),
                                                boxes.xyxy.cpu().numpy())
                if int(category) in mapping]

    return predict


def score_class(predicted, actual, conf: float) -> dict:
    candidates = sorted(predicted, key=lambda row: row[0], reverse=True)
    truth_count = sum(len(boxes) for boxes in actual.values())
    if truth_count == 0:
        return {"instances": 0, "tp": 0, "fp": sum(row[0] >= conf for row in candidates),
                "fn": 0, "map50": None, "map50_95": None}
    ap = []
    for threshold in np.linspace(0.5, 0.95, 10):
        used = defaultdict(set)
        hits = []
        for _, image_id, box in candidates:
            matches = [(iou(box, truth), index) for index, truth in enumerate(actual.get(image_id, ()))
                       if index not in used[image_id]]
            overlap, index = max(matches, default=(0.0, -1))
            matched = overlap >= threshold
            if matched:
                used[image_id].add(index)
            hits.append(matched)
        tp = np.cumsum(hits)
        precision = tp / np.arange(1, len(candidates) + 1)
        recall = tp / truth_count
        ap.append(float(np.mean([max(precision[recall >= mark], default=0.0)
                                 for mark in np.linspace(0, 1, 101)])))
        if threshold == 0.5:
            accepted = [hit for hit, item in zip(hits, candidates) if item[0] >= conf]
            fixed_tp = int(sum(accepted))
            fixed_fp = len(accepted) - fixed_tp
    return {"instances": truth_count, "map50": ap[0], "map50_95": float(np.mean(ap)),
            "tp": fixed_tp, "fp": fixed_fp, "fn": truth_count - fixed_tp}


def evaluate(data: Path, split: str, weights: Path, imgsz: int, device: str, conf: float) -> dict:
    metadata = yaml.safe_load(data.read_text(encoding="utf-8"))
    if tuple(metadata["names"]) != OBJECT_NAMES or split not in metadata:
        raise ValueError(f"Expected a DMS dataset with split {split}")
    root = data.parent / metadata.get("path", ".")
    image_root = root / metadata[split]
    images = sorted(path for path in image_root.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No images in {image_root}")
    truth = {name: defaultdict(list) for name in OBJECT_NAMES}
    predictions = defaultdict(list)
    predict = predictor(weights, imgsz, device, min(0.001, conf))
    for index, path in enumerate(images):
        image = read_image(path)
        if image is None:
            raise ValueError(f"Could not decode {path}")
        scale = np.tile(image.shape[1::-1], 2)
        label = root / "labels" / split / path.with_suffix(".txt").name
        for category, box in load_labels(label, dict(enumerate(OBJECT_NAMES))):
            truth[OBJECT_NAMES[category]][index].append(tuple(np.array(xyxy(box)) * scale))
        for item in predict(image):
            predictions[item.label].append((item.conf, index, item.bbox))
    scores = {name: score_class(predictions[name], truth[name], conf) for name in OBJECT_NAMES}
    tp, fp, fn = (sum(row[key] for row in scores.values()) for key in ("tp", "fp", "fn"))
    supported = [row for row in scores.values() if row["instances"]]
    return {"weights": weights.name, "split": split, "images": len(images), "operating_conf": conf,
            "precision_at_iou50": tp / (tp + fp) if tp + fp else None,
            "recall_at_iou50": tp / (tp + fn) if tp + fn else None,
            "map50": float(np.mean([row["map50"] for row in supported])) if supported else None,
            "map50_95": float(np.mean([row["map50_95"] for row in supported])) if supported else None,
            "classes": scores}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--split", choices=("val", "test"), default="val")
    cli.add_argument("--imgsz", type=int, default=640)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--conf", type=float, default=0.25)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not 0 < args.conf <= 1:
        cli.error("--conf must be in (0, 1]")
    payload = json.dumps(evaluate(args.data, args.split, args.weights, args.imgsz, args.device, args.conf), indent=2)
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
