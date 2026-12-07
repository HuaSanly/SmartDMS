"""Record a camera session, select stills, and generate reviewable YOLO proposals."""

from __future__ import annotations

import argparse
import csv
import json
import re
from contextlib import ExitStack
from pathlib import Path

import cv2
import yaml

from ..inference.geometry import iou
from ..inference.types import OBJECT_NAMES, object_class_map
from ..media import IMAGE_SUFFIXES, Frames, video_writer, write_image
from .dataset import load_labels, write_labels


def write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def record(args) -> None:
    if args.seconds <= 0 or not args.output.suffix.lower() in (".mp4", ".avi"):
        raise ValueError("Choose a positive duration and .mp4 or .avi output")
    timing = args.output.with_suffix(".frames.csv")
    if args.output.exists() or timing.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ExitStack() as stack:
        source = stack.enter_context(Frames(str(args.camera)))
        if not args.headless:
            stack.callback(cv2.destroyAllWindows)
        writer, start = None, None
        fps = source.fps or 30
        for index, timestamp, frame in source:
            if start is None:
                start = timestamp
                writer = video_writer(args.output, (frame.shape[1], frame.shape[0]), fps)
                stack.callback(writer.release)
            writer.write(frame)
            rows.append({"frame_id": index, "capture_sec": timestamp - start, "video_sec": index / fps})
            if not args.headless:
                cv2.imshow("Record SmartDMS (Q: stop)", frame)
                if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                    break
            if timestamp - start >= args.seconds:
                break
    write_csv(timing, ("frame_id", "capture_sec", "video_sec"), rows)


def extract(args) -> None:
    if (args.every <= 0 or not re.fullmatch(r"[A-Za-z0-9_-]+", args.session)
            or not args.group.strip()):
        raise ValueError("Use a safe session ID, nonempty person/session group and positive frame interval")
    if not args.video.is_file() or args.video.suffix.lower() in IMAGE_SUFFIXES:
        raise ValueError("Extract requires a local video file")
    images = args.output / "images" / args.split
    labels = args.output / "labels" / args.split
    review = args.output / f"{args.session}.review.csv"
    timing = args.output / f"{args.session}.frames.csv"
    if review.exists() or timing.exists() or any(images.glob(f"{args.session}_*")):
        raise FileExistsError(f"Session already exists: {args.session}")
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rows, frame_rows = [], []
    next_sample = 0.0
    with Frames(str(args.video)) as video:
        for index, timestamp, frame in video:
            if timestamp + 1e-5 < next_sample:
                continue
            next_sample = timestamp + args.every
            path = images / f"{args.session}_{index:07d}.jpg"
            write_image(path, frame)
            relative = path.relative_to(args.output).as_posix()
            rows.append({"image": relative, "approved": 0, "priority": 0, "group": args.group})
            frame_rows.append({"image": relative, "frame_id": index, "timestamp_sec": timestamp})
    write_csv(review, ("image", "approved", "priority", "group"), rows)
    write_csv(timing, ("image", "frame_id", "timestamp_sec"), frame_rows)
    data = {split: f"images/{split}" for split in ("train", "val", "test")
            if (args.output / "images" / split).is_dir()}
    (args.output / "data.yaml").write_text(yaml.safe_dump(
        {**data, "names": list(OBJECT_NAMES)}, sort_keys=False,
    ), encoding="utf-8")
    print(f"Extracted {len(rows)} frames. Review: {review}")


def prelabel(args) -> None:
    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="detect")
    mapping = object_class_map(model.names)
    reviewed = None
    if args.review:
        with args.review.open(encoding="utf-8-sig", newline="") as file:
            reviewed = {row["image"] for row in csv.DictReader(file) if row["approved"] == "1"}
    rows = []
    for image in sorted((args.root / "images").rglob("*")):
        if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
            continue
        relative = image.relative_to(args.root / "images")
        source_relative = image.relative_to(args.root).as_posix()
        if reviewed is not None and source_relative not in reviewed:
            continue
        if args.split and relative.parts[0] != args.split:
            continue
        label = (args.root / "labels" / relative).with_suffix(".txt")
        if label.exists() and args.audit is None:
            continue
        result, = model.predict(str(image), rect=False, nms=False, imgsz=args.imgsz,
                                device=args.device, conf=args.conf, verbose=False)
        boxes = [(OBJECT_NAMES.index(mapping[int(category)]), tuple(map(float, box)))
                 for box, category in zip(result.boxes.xywhn.cpu().numpy(), result.boxes.cls.cpu().numpy())
                 if int(category) in mapping]
        if args.audit is None:
            label.parent.mkdir(parents=True, exist_ok=True)
            write_labels(label, boxes)
        else:
            existing = load_labels(label, dict(enumerate(OBJECT_NAMES))) if label.is_file() else []
            for category, box in boxes:
                overlaps = [iou(xyxy(box), xyxy(other)) for own_class, other in existing
                            if own_class == category]
                if max(overlaps, default=0) < 0.3:
                    rows.append({"image": source_relative,
                                 "suspected_missing": OBJECT_NAMES[category], "box": json.dumps(box)})
    if args.audit:
        write_csv(args.audit, ("image", "suspected_missing", "box"), rows)
        print(f"{len(rows)} possible missing annotations, each needs visual review")


def xyxy(box: tuple[float, ...]) -> tuple[float, ...]:
    x, y, w, h = box
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    camera = commands.add_parser("record")
    camera.add_argument("output", type=Path)
    camera.add_argument("--camera", type=int, default=0)
    camera.add_argument("--seconds", type=float, default=20)
    camera.add_argument("--headless", action="store_true")
    stills = commands.add_parser("extract")
    stills.add_argument("video", type=Path)
    stills.add_argument("output", type=Path)
    stills.add_argument("--session", required=True)
    stills.add_argument("--group", required=True, help="Person ID, or recording session ID")
    stills.add_argument("--split", choices=("train", "val", "test"), required=True)
    stills.add_argument("--every", type=float, default=0.6)
    proposal = commands.add_parser("prelabel")
    proposal.add_argument("root", type=Path)
    proposal.add_argument("--weights", type=Path, default=Path("weights/yolo26s.pt"))
    proposal.add_argument("--device", default="cpu")
    proposal.add_argument("--imgsz", type=int, default=640)
    proposal.add_argument("--conf", type=float, default=0.25)
    proposal.add_argument("--split", choices=("train", "val", "test"))
    proposal.add_argument("--audit", type=Path, help="Report possible missing labels without changing labels")
    proposal.add_argument("--review", type=Path, help="Limit processing to approved images in a review CSV")
    args = cli.parse_args()
    {"record": record, "extract": extract, "prelabel": prelabel}[args.command](args)


if __name__ == "__main__":
    main()
