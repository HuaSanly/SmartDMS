from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

from ..inference.geometry import iou
from ..inference.onnx_backend import OnnxBackend, OnnxModel
from ..inference.types import OBJECT_NAMES
from ..media import read_image


def train(args) -> None:
    import torch
    from ultralytics import YOLO

    if args.resume:
        YOLO(str(args.resume), task="detect").train(resume=True)
        return
    if args.data is None or not args.data.is_file():
        raise ValueError("--data must point to a generated five-class dataset")
    manifest = args.data.with_name("dataset.json")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    names = yaml.safe_load(args.data.read_text(encoding="utf-8"))["names"]
    if record["stage"] != args.stage or not record["training_ready"] or tuple(names) != OBJECT_NAMES:
        raise ValueError("Dataset stage, readiness or class order does not match the training request")
    if args.stage == 2 and args.weights is None:
        raise ValueError("Stage two requires --weights pointing to the stage-one best.pt")
    weights = args.weights or Path("weights/yolo26s.pt")
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights), task="detect")
    if args.stage == 2 and tuple(model.names.values()) != OBJECT_NAMES:
        raise ValueError("Stage two requires a five-class DMS checkpoint")
    overrides = {}
    if args.augmentation is not None:
        overrides = yaml.safe_load(args.augmentation.read_text(encoding="utf-8"))
        allowed = {"hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
                   "perspective", "flipud", "fliplr", "mosaic", "mixup", "copy_paste", "close_mosaic"}
        if not isinstance(overrides, dict) or set(overrides) - allowed:
            raise ValueError(f"--augmentation accepts only {sorted(allowed)}")
    augmentation = {"mosaic": 0.15 if args.stage == 1 else 0, "mixup": 0,
                    "translate": 0.05, "scale": 0.20, "degrees": 3, "fliplr": 0.5} | overrides
    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    model.train(
        data=str(args.data.resolve()), epochs=args.epochs or (35 if args.stage == 1 else 15),
        batch=args.batch, imgsz=args.imgsz, device=device, workers=args.workers,
        lr0=args.lr if args.lr is not None else (0.001 if args.stage == 1 else 0.0002),
        optimizer="AdamW", project=str(args.project.resolve()), name=args.name or f"stage{args.stage}",
        seed=args.seed, amp=not args.no_amp, **augmentation,
    )


def export(args) -> None:
    from ultralytics import YOLO, __version__

    if args.weights.suffix != ".pt" or args.output.suffix != ".onnx":
        raise ValueError("Use a .pt source and an .onnx destination")
    model = YOLO(str(args.weights))
    if model.task not in ("detect", "pose"):
        raise ValueError("Only detect and pose weights can be exported")
    generated = Path(model.export(format="onnx", imgsz=args.imgsz, batch=1, opset=args.opset,
                                  dynamic=False, half=False, simplify=False, nms=False, device="cpu"))
    # Validate the source artifact before publishing to the deployment filename.
    runtime = OnnxModel(generated, model.task, 0.25, 4)
    runtime.infer(np.zeros((args.imgsz, args.imgsz, 3), np.uint8))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if generated.resolve() != args.output.resolve():
        temporary = args.output.with_suffix(".onnx.part")
        shutil.copyfile(generated, temporary)
        temporary.replace(args.output)
    receipt = {
        "weights": args.weights.name, "ultralytics": __version__, "task": model.task,
        "opset": args.opset, "input": runtime.session.get_inputs()[0].shape,
        "output": runtime.session.get_outputs()[0].shape, "layout": "YOLO26 end-to-end xyxy score class",
        "preprocess": "letterbox 114, RGB float32 / 255", "names": model.names,
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }
    print(json.dumps(receipt, indent=2))
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def compare(reference, actual, *, pose: bool) -> dict:
    if len(reference) != len(actual):
        raise ValueError(f"{'Pose' if pose else 'Object'} counts differ: {len(reference)} vs {len(actual)}")
    remaining = list(actual)
    worst_iou, worst_conf, worst_points, worst_point_conf = 1.0, 0.0, 0.0, 0.0
    for expected in reference:
        matches = [(iou(expected.bbox, item.bbox), i) for i, item in enumerate(remaining)
                   if pose or expected.label == item.label]
        score, index = max(matches, default=(0.0, -1))
        if score < 0.95:
            raise ValueError(f"No same-task/same-class ONNX match at IoU >= 0.95 for {expected.bbox}: {score}")
        found = remaining.pop(index)
        worst_iou = min(worst_iou, score)
        worst_conf = max(worst_conf, abs(expected.conf - found.conf))
        if pose:
            a, b = expected.keypoints, found.keypoints
            worst_point_conf = max(worst_point_conf, float(np.max(np.abs(a[:, 2] - b[:, 2]))))
            visible = (a[:, 2] >= 0.5) & (b[:, 2] >= 0.5)
            if visible.any():
                worst_points = max(worst_points, float(np.max(np.abs(a[visible, :2] - b[visible, :2]))))
    if max(worst_conf, worst_point_conf) > 0.01 or worst_points > 2.0:
        raise ValueError(f"ONNX mismatch: conf={worst_conf}, keypoint conf={worst_point_conf}, px={worst_points}")
    return {"count": len(reference), "min_iou": worst_iou, "max_conf_delta": worst_conf,
            "max_keypoint_delta_px": worst_points, "max_keypoint_conf_delta": worst_point_conf}


def parity(args) -> None:
    from .pt_backend import TorchBackend

    onnx = OnnxBackend(args.detect_onnx, args.pose_onnx, args.object_conf, args.pose_conf, 4)
    if (onnx.detect.height != onnx.detect.width or onnx.pose.height != onnx.pose.width
            or onnx.detect.width != onnx.pose.width):
        raise ValueError("Parity expects matching square detect and pose inputs")
    torch = TorchBackend(args.detect_pt, args.pose_pt, imgsz=onnx.detect.width,
                         object_conf=args.object_conf, pose_conf=args.pose_conf)
    results = {}
    for path in args.images:
        frame = read_image(path)
        if frame is None:
            raise ValueError(f"Unreadable parity image: {path}")
        pt_objects, pt_people = torch.infer(frame)
        onnx_objects, onnx_people = onnx.infer(frame)
        results[str(path)] = {"objects": compare(pt_objects, onnx_objects, pose=False),
                              "people": compare(pt_people, onnx_people, pose=True)}
    if (not any(row["objects"]["count"] for row in results.values())
            or not any(row["people"]["count"] >= 2 for row in results.values())):
        raise ValueError("Parity needs both supported object detections and an image with multiple people")
    payload = json.dumps(results, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload)


def main() -> None:
    cli = argparse.ArgumentParser(description="Train or verify five-class YOLO26 and export ONNX")
    commands = cli.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path)
    fit.add_argument("--stage", type=int, choices=(1, 2), default=1)
    fit.add_argument("--weights", type=Path)
    fit.add_argument("--resume", type=Path, help="Resume training directly from last.pt")
    fit.add_argument("--project", type=Path, default=Path("runs/behavior"))
    fit.add_argument("--name")
    fit.add_argument("--epochs", type=int)
    fit.add_argument("--imgsz", type=int, default=640)
    fit.add_argument("--batch", type=int, default=8)
    fit.add_argument("--device", help="Defaults to CUDA, then MPS, then CPU")
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--lr", type=float)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--augmentation", type=Path)
    fit.add_argument("--no-amp", action="store_true")
    convert = commands.add_parser("export")
    convert.add_argument("weights", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--imgsz", type=int, default=640)
    convert.add_argument("--opset", type=int, default=17)
    convert.add_argument("--receipt", type=Path)
    check = commands.add_parser("parity")
    check.add_argument("--detect-pt", type=Path, required=True)
    check.add_argument("--detect-onnx", type=Path, required=True)
    check.add_argument("--pose-pt", type=Path, required=True)
    check.add_argument("--pose-onnx", type=Path, required=True)
    check.add_argument("--object-conf", type=float, default=0.25)
    check.add_argument("--pose-conf", type=float, default=0.35)
    check.add_argument("--report", type=Path)
    check.add_argument("images", type=Path, nargs="+")
    args = cli.parse_args()
    {"train": train, "export": export, "parity": parity}[args.command](args)


if __name__ == "__main__":
    main()
