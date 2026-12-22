"""Phase 2 local command line entry point."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository


def read_image(path: Path) -> np.ndarray:
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    height, width = frame.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(tempfile.gettempdir())/"smartdms-phase1-zoo")
    parser.add_argument("--db", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    register.add_argument("--user-id", required=True)
    register.add_argument("--name")
    register.add_argument("--voice-style")
    register.add_argument("--replace", action="store_true")
    register.add_argument("images", nargs="+", type=Path)
    sub.add_parser("recognize").add_argument("image", type=Path)
    args = parser.parse_args()
    service = IdentityService(FaceEncoder(args.models), SQLiteIdentityRepository(args.db))
    if args.action == "register":
        profile = DriverProfile(args.user_id, args.name, args.voice_style)
        value = {"user_id": profile.user_id, "registered_templates": service.register(
            profile, (read_image(path) for path in args.images), replace=args.replace)}
    else:
        value = asdict(service.recognize(read_image(args.image)))
    print(json.dumps(value, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
