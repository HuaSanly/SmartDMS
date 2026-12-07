"""Download, audit and assemble SmartDMS five-class detection datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np
import yaml

from ..inference.types import COCO_OBJECTS, OBJECT_NAMES
from ..media import IMAGE_SUFFIXES, read_image

COCO_HOST = "https://s3.amazonaws.com/images.cocodataset.org"
CIGDET_URL = ("https://data.mendeley.com/public-files/datasets/6hyrr8typ7/files/"
              "24e3327e-155e-4565-ab44-8b45dc6445ee/file_downloaded")
CIGDET_SHA256 = "ef2ab181b62e93198654a333ae82b80bf3e08eafcc53e3c865340665936bae41"
SPLITS = ("test", "val", "train")
SOURCE_LICENSE = "COCO annotations CC BY 4.0; images retain per-image Flickr licenses"


def download(url: str, path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    for attempt in range(3):
        offset = temporary.stat().st_size if temporary.exists() else 0
        try:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urlopen(Request(url, headers=headers), timeout=45) as response:
                partial = response.status == 206
                if partial and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected range response for {path.name}")
                size = response.headers.get("Content-Length")
                with temporary.open("ab" if partial else "wb") as writer:
                    shutil.copyfileobj(response, writer)
                if size is not None and temporary.stat().st_size != int(size) + (offset if partial else 0):
                    raise OSError("Incomplete download")
            temporary.replace(path)
            return
        except HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise RuntimeError(f"Download for {path.name} returned HTTP {error.code}") from None
        except (OSError, ValueError):
            pass
        time.sleep(attempt + 1)
    raise RuntimeError(f"Could not download {path.name} from {urlsplit(url).hostname}")


def download_roboflow(project: str, version: int, output: Path) -> None:
    token = os.environ.get("ROBOFLOW_API_KEY")
    if not token:
        raise ValueError("Set ROBOFLOW_API_KEY locally or use an exported YOLO ZIP")
    if not all(part.replace("-", "").replace("_", "").isalnum() for part in project.split("/")) or project.count("/") != 1:
        raise ValueError("Roboflow project must be workspace/project")
    if output.is_file():
        return
    endpoint = f"https://api.roboflow.com/{project}/{version}/yolov5pytorch"
    for _ in range(30):
        try:
            with urlopen(Request(endpoint, headers={"Authorization": f"Bearer {token}"}), timeout=45) as response:
                payload = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"Roboflow export returned HTTP {error.code} for {project}/{version}") from None
        except URLError:
            raise RuntimeError(f"Roboflow unavailable for {project}/{version}") from None
        link = payload.get("export", {}).get("link")
        if link:
            if urlsplit(link).scheme != "https":
                raise ValueError("Roboflow download URL must use HTTPS")
            download(link, output)
            return
        time.sleep(4)
    raise RuntimeError(f"Roboflow export is still processing for {project}/{version}")


def unpack_zip(archive: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary, zipfile.ZipFile(archive) as content:
        destination = Path(temporary) / "files"
        destination.mkdir()
        for member in content.infolist():
            path = (destination / member.filename).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise ValueError(f"Invalid ZIP member: {member.filename}")
        content.extractall(destination)
        destination.rename(output)


def valid_box(box: tuple[float, ...]) -> bool:
    x, y, w, h = box
    return (all(math.isfinite(value) for value in box) and w > 0 and h > 0
            and min(x - w / 2, y - h / 2) >= -1e-6
            and max(x + w / 2, y + h / 2) <= 1 + 1e-6)


def load_labels(path: Path, classes: dict[int, str | None]) -> list[tuple[int, tuple]]:
    boxes = []
    for index, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, *coordinates = line.split()
            name = classes[int(category)]
            box = tuple(map(float, coordinates))
            if len(box) != 4 or not valid_box(box):
                raise ValueError("expected nonempty in-bounds boxes")
        except (KeyError, ValueError) as error:
            raise ValueError(f"{path.name}:{index}: {error}") from error
        if name is not None:
            boxes.append((OBJECT_NAMES.index(name), box))
    return list(dict.fromkeys(boxes))


def coco_box(box: list[float], width: int, height: int) -> tuple[float, ...]:
    x, y, w, h = box
    return (x + w / 2) / width, (y + h / 2) / height, w / width, h / height


def coco_selection(annotation: Path, limit: int, seed: int) -> list[dict]:
    data = json.loads(annotation.read_text(encoding="utf-8"))
    categories = {row["id"]: COCO_OBJECTS[row["name"]] for row in data["categories"]
                  if row["name"] in COCO_OBJECTS}
    person_category = next(row["id"] for row in data["categories"] if row["name"] == "person")
    images = {row["id"]: row for row in data["images"]}
    poses, objects = defaultdict(list), defaultdict(list)
    excluded = set()
    for row in data["annotations"]:
        category, image_id = row["category_id"], row["image_id"]
        if category not in categories and category != person_category:
            continue
        if row.get("iscrowd"):
            if category in categories:
                excluded.add(image_id)
            continue
        image = images[image_id]
        box = coco_box(row["bbox"], image["width"], image["height"])
        if category == person_category:
            poses[image_id].append(box)
        elif valid_box(box):
            objects[image_id].append((OBJECT_NAMES.index(categories[category]), box))
        else:
            excluded.add(image_id)
    by_class = defaultdict(list)
    rng = random.Random(seed)
    for image_id, labels in objects.items():
        if image_id in excluded:
            continue
        people = poses.get(image_id, ())
        for category, (x, y, w, h) in labels:
            near_person = any(abs(x - px) <= pw * 0.65 and abs(y - py) <= ph * 0.6
                              for px, py, pw, ph in people)
            by_class[category].append((near_person, w * h <= 0.06, rng.random(), image_id))
    selected = {}
    for candidates in by_class.values():
        unique = dict.fromkeys(row[-1] for row in sorted(candidates, reverse=True))
        for image_id in list(unique)[:limit]:
            image = images[image_id]
            selected[image_id] = {
                "file": image["file_name"], "url": image.get("flickr_url"),
                "license": image.get("license"), "labels": objects[image_id],
            }
    return list(selected.values())


def write_labels(path: Path, labels: list[tuple[int, tuple]]) -> None:
    path.write_text("".join(f"{category} " + " ".join(f"{value:.8f}" for value in box) + "\n"
                            for category, box in labels), encoding="utf-8")


def prepare_coco(raw: Path, output: Path, train: int, val: int, workers: int, seed: int) -> None:
    archive = raw / "annotations_trainval2017.zip"
    download(f"{COCO_HOST}/annotations/{archive.name}", archive)
    manifest = []
    with zipfile.ZipFile(archive) as content:
        licenses = None
        for split, limit in (("val", val), ("train", train)):
            if limit <= 0:
                continue
            edition = f"{split}2017"
            member = f"annotations/instances_{edition}.json"
            annotation = raw / member
            if not annotation.is_file():
                content.extract(member, raw)
            selection = coco_selection(annotation, limit, seed)
            image_dir, label_dir = output / "images" / split, output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            if licenses is None:
                with content.open("annotations/instances_val2017.json") as data:
                    licenses = json.load(data)["licenses"]

            def acquire(row):
                path = raw / edition / row["file"]
                download(f"{COCO_HOST}/{edition}/{row['file']}", path)
                shutil.copyfile(path, image_dir / row["file"])
                write_labels(label_dir / Path(row["file"]).with_suffix(".txt"), row["labels"])
                return {key: value for key, value in row.items() if key != "labels"} | {"split": split}

            with ThreadPoolExecutor(max_workers=workers) as pool:
                manifest.extend(pool.map(acquire, selection))
    (output / "data.yaml").write_text(yaml.safe_dump({
        "train": "images/train", "val": "images/val", "names": list(OBJECT_NAMES),
    }), encoding="utf-8")
    (output / "source.json").write_text(json.dumps({
        "license": SOURCE_LICENSE, "image_licenses": licenses, "seed": seed,
        "selection": {"train_per_class": train, "val_per_class": val}, "images": manifest,
    }, indent=2), encoding="utf-8")
    print(json.dumps(Counter(row["split"] for row in manifest)))


def prepare_cigdet(raw: Path, output: Path, validation: int, seed: int) -> None:
    archive = raw / "CigDet_dataset.zip"
    download(CIGDET_URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CIGDET_SHA256:
        raise ValueError(f"CigDet archive SHA-256 mismatch: {archive}")
    extracted = raw / "files"
    if not extracted.exists():
        unpack_zip(archive, extracted)
    original = extracted / "CigDet_dataset"
    if output.exists():
        raise FileExistsError(output)
    training = sorted((original / "train").glob("*.jpg"))
    if not 0 < validation < len(training):
        raise ValueError("CigDet validation count must be between zero and the original train count")
    validation_images = set(random.Random(seed).sample(training, validation))
    rows = []
    for image in training + sorted((original / "test").glob("*.jpg")):
        split = "val" if image in validation_images else image.parent.name
        labels = load_labels(image.with_suffix(".txt"), {0: "cigarette"})
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, image_dir / image.name)
        write_labels(label_dir / image.with_suffix(".txt").name, labels)
        rows.append({"image": f"images/{split}/{image.name}", "approved": 0, "priority": 0,
                     "group": "", "max_box_area": max((box[2] * box[3] for _, box in labels), default=0)})
    (output / "data.yaml").write_text(yaml.safe_dump({
        **{split: f"images/{split}" for split in SPLITS}, "names": list(OBJECT_NAMES),
    }), encoding="utf-8")
    with (output / "review.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "source.json").write_text(json.dumps({
        "doi": "10.17632/6hyrr8typ7.1", "license": "CC BY 4.0", "sha256": CIGDET_SHA256,
        "seed": seed, "splits": Counter(row["image"].split("/")[1] for row in rows),
    }, indent=2), encoding="utf-8")


def image_hashes(image: np.ndarray) -> tuple[int, ...]:
    # Compare left/right differences and their mirror, so an augmented flip can be removed.
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return tuple(int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big")
                 for gray in (small, small[:, ::-1]))


class Duplicates:
    def __init__(self):
        self.exact = {}
        self.buckets = defaultdict(list)

    def register(self, sha: str, fingerprints: tuple[int, ...], identifier: str) -> str | None:
        if sha in self.exact:
            return self.exact[sha]
        for fingerprint in fingerprints:
            for band in range(4):
                key = band, (fingerprint >> (band * 16)) & 65535
                for known, name in self.buckets[key]:
                    if (known ^ fingerprint).bit_count() <= 3:
                        return name
        self.exact[sha] = identifier
        for fingerprint in set(fingerprints):
            for band in range(4):
                self.buckets[(band, (fingerprint >> (band * 16)) & 65535)].append((fingerprint, identifier))
        return None


def source_records(spec: dict, base: Path):
    root = (base / spec["root"]).resolve()
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    names = data["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else names
    mapping = {int(index): spec.get("map", {}).get(name, name if name in OBJECT_NAMES else None)
               for index, name in names.items()}
    if not set(mapping.values()) <= {*OBJECT_NAMES, None}:
        raise ValueError(f"{spec['id']}: mapping must use DMS names or null")
    review = {}
    reviews = spec.get("review", [])
    for name in [reviews] if isinstance(reviews, str) else reviews:
        with (base / name).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["image"] in review:
                    raise ValueError(f"Conflicting reviews for {row['image']}")
                review[row["image"]] = row
    for split in SPLITS:
        key = split
        if split == "val" and "val" not in data:
            key = "valid"
        if not data.get(key):
            continue
        # Roboflow YAML frequently gives ../train/images relative to the training launcher.
        alternatives = [root / "images" / split, root / split / "images",
                        root / ("valid" if split == "val" else split) / "images",
                        root / data[key]]
        images = next((p for p in alternatives if p.is_dir()), None)
        if images is None:
            raise FileNotFoundError(f"{spec['id']}: missing images for {split}")
        parts = list(images.relative_to(root).parts)
        parts[parts.index("images")] = "labels"
        labels = root.joinpath(*parts)
        for image in sorted(images.rglob("*")):
            if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
                continue
            relative = image.relative_to(root).as_posix()
            approval = review.get(relative, {})
            group = approval.get("group") or spec.get("group")
            priority = int(approval.get("priority") or 0)
            yield (split, priority, spec, image, relative,
                   (labels / image.relative_to(images)).with_suffix(".txt"),
                   approval.get("approved") == "1", group, mapping)


def build(manifest: Path, output: Path, *, stage: int, public_per_local: float, seed: int) -> None:
    spec = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    sources = spec["sources"]
    if len({source["id"] for source in sources}) != len(sources):
        raise ValueError("Dataset source IDs must be unique")
    for source in sources:
        if source["kind"] not in {"public", "local"} or not all(source.get(key) for key in ("id", "url", "license")):
            raise ValueError("Sources require id, kind, url and license")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    records = [record for source in sources if stage == 2 or source["kind"] == "public"
               for record in source_records(source, manifest.parent)]
    if stage == 2:
        if not math.isfinite(public_per_local) or public_per_local <= 0:
            raise ValueError("public-per-local must be positive")
        records = [row for row in records if row[2]["kind"] == "local" or row[0] == "train"]
        local_training = [row for row in records if row[0] == "train" and row[2]["kind"] == "local" and row[6]]
        if not local_training:
            raise ValueError("Stage two requires reviewed local training frames")
    groups = {}
    for split, _, source, _, relative, _, approved, group, _ in records:
        if source["kind"] == "local" and approved and not group:
            raise ValueError(f"{relative}: reviewed local frames require a person/session group")
        if group and (approved or source.get("allow_unreviewed", False)):
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Group {group} spans {groups[group]} and {split}")
    random.Random(seed).shuffle(records)
    records.sort(key=lambda row: (SPLITS.index(row[0]), row[2]["kind"] != "local", -row[1]))
    duplicates, counts, labels_by_split = Duplicates(), Counter(), defaultdict(Counter)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        for split in SPLITS:
            for folder in ("images", "labels"):
                (staging / folder / split).mkdir(parents=True)
        public_limit = None
        with (staging / "audit.jsonl").open("w", encoding="utf-8") as audit:
            for split, _, source, image_file, relative, label_file, approved, group, mapping in records:
                identifier = f"{source['id']}:{relative}"
                issue = {"source": source["id"], "image": relative, "split": split, "group": group}
                if stage == 2 and source["kind"] == "public" and public_limit is None:
                    public_limit = math.ceil(counts["local_train"] * public_per_local)
                try:
                    if stage == 2 and source["kind"] == "public" and counts["public_train"] >= public_limit:
                        raise ValueError("public rehearsal quota")
                    if not approved and not source.get("allow_unreviewed", False):
                        raise ValueError("requires review of object extents and missing classes")
                    image = read_image(image_file)
                    if image is None or min(image.shape[:2]) < 16:
                        raise ValueError("corrupt or undersized image")
                    labels = load_labels(label_file, mapping)
                    if not labels and not approved:
                        raise ValueError("empty label requires explicit negative review")
                    sha = hashlib.sha256(image_file.read_bytes()).hexdigest()
                    duplicate = duplicates.register(sha, image_hashes(image), identifier)
                    if duplicate is not None:
                        raise ValueError(f"duplicate of {duplicate}")
                    filename = hashlib.sha256(identifier.encode()).hexdigest()[:24] + image_file.suffix.lower()
                    shutil.copyfile(image_file, staging / "images" / split / filename)
                    write_labels(staging / "labels" / split / Path(filename).with_suffix(".txt"), labels)
                    counts[split] += 1
                    counts[f"{source['kind']}_{split}"] += 1
                    labels_by_split[split].update(OBJECT_NAMES[category] for category, _ in labels)
                    issue.update({"status": "accepted", "output": filename, "sha256": sha,
                                  "approved": approved, "classes": sorted({OBJECT_NAMES[i] for i, _ in labels})})
                except (ValueError, OSError, cv2.error) as error:
                    issue.update({"status": "rejected", "reason": str(error)})
                    counts["rejected"] += 1
                audit.write(json.dumps(issue, ensure_ascii=False) + "\n")
        metadata = {"stage": stage, "seed": seed, "counts": counts,
                    "labels": labels_by_split, "sources": sources,
                    "training_ready": bool(counts["val"] and set(labels_by_split["train"]) == set(OBJECT_NAMES)
                                           and (stage == 1 or counts["public_train"] and counts["local_train"]))}
        (staging / "dataset.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        data = {"path": output.resolve().as_posix(), "train": "images/train", "val": "images/val",
                "names": list(OBJECT_NAMES)}
        if counts["test"]:
            data["test"] = "images/test"
        (staging / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
        staging.rename(output)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    coco = commands.add_parser("coco")
    coco.add_argument("raw", type=Path)
    coco.add_argument("output", type=Path)
    coco.add_argument("--train-per-class", type=int, default=500)
    coco.add_argument("--val-per-class", type=int, default=120)
    coco.add_argument("--workers", type=int, default=8)
    coco.add_argument("--seed", type=int, default=42)
    cigdet = commands.add_parser("cigdet")
    cigdet.add_argument("raw", type=Path)
    cigdet.add_argument("output", type=Path)
    cigdet.add_argument("--validation", type=int, default=70)
    cigdet.add_argument("--seed", type=int, default=42)
    roboflow = commands.add_parser("roboflow")
    roboflow.add_argument("project")
    roboflow.add_argument("version", type=int)
    roboflow.add_argument("zip", type=Path)
    unpack = commands.add_parser("unpack")
    unpack.add_argument("zip", type=Path)
    unpack.add_argument("output", type=Path)
    merge = commands.add_parser("build")
    merge.add_argument("manifest", type=Path)
    merge.add_argument("output", type=Path)
    merge.add_argument("--stage", type=int, choices=(1, 2), default=1)
    merge.add_argument("--public-per-local", type=float, default=2)
    merge.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.command == "coco":
        prepare_coco(args.raw, args.output, args.train_per_class, args.val_per_class, args.workers, args.seed)
    elif args.command == "cigdet":
        prepare_cigdet(args.raw, args.output, args.validation, args.seed)
    elif args.command == "roboflow":
        download_roboflow(args.project, args.version, args.zip)
    elif args.command == "unpack":
        unpack_zip(args.zip, args.output)
    else:
        build(args.manifest, args.output, stage=args.stage,
              public_per_local=args.public_per_local, seed=args.seed)


if __name__ == "__main__":
    main()
