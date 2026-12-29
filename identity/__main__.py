"""Phase 2 local command line entry point."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from . import DriverProfile, FaceEncoder, IdentityService, SQLiteIdentityRepository
from .settings import CALIBRATION_SOURCES, SETTINGS
from .paths import DriverPaths, memory_path
from utils import load_params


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
    parser.add_argument("--models", type=Path, help="覆盖项目配置中的人脸模型目录")
    parser.add_argument("--db", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    register = sub.add_parser("register")
    register.add_argument("--user-id", required=True)
    register.add_argument("--name")
    register.add_argument("--voice-style")
    register.add_argument("--replace", action="store_true")
    register.add_argument("images", nargs="+", type=Path)
    sub.add_parser("recognize").add_argument("image", type=Path)
    show_profile = sub.add_parser("profile-show", help="查看一位已注册驾驶员的本地档案")
    show_profile.add_argument("--user-id", required=True)
    history = sub.add_parser("history", help="查看本地已结束行程，按驾驶员和数据来源隔离")
    history.add_argument("--user-id", required=True)
    history.add_argument("--memory-db", type=Path)
    history.add_argument("--source", choices=CALIBRATION_SOURCES, default="perception")
    history.add_argument("--limit", type=int, default=20)
    update_profile = sub.add_parser("profile-set", help="修改档案设置，保留已注册的人脸模板")
    update_profile.add_argument("--user-id", required=True)
    update_profile.add_argument("--ear-base", type=float, help="个人睁眼 EAR")
    update_profile.add_argument("--blink-rate-base", type=float, help="个人眨眼率，次/分钟")
    update_profile.add_argument("--voice-style", help="个人语音偏好")
    update_profile.add_argument("--seat-position-pct", type=float, help="座椅前后位置，0 到 100 %")
    update_profile.add_argument("--cabin-temperature-c", type=float, help="空调目标温度，摄氏度")
    update_profile.add_argument("--calibration-source", choices=CALIBRATION_SOURCES)
    update_profile.add_argument("--clear", action="append", default=[], choices=SETTINGS, help="清空指定字段")
    args = parser.parse_args()
    if args.action in ("profile-show", "profile-set", "history"):
        if not args.db.is_file():
            parser.error("--db 需要指向已有的身份 SQLite 文件")
        repo = SQLiteIdentityRepository(args.db)
        if args.action == "history":
            from personalization.repository import MemoryStore

            if not repo.get_profile(args.user_id):
                parser.error("驾驶员尚未注册")
            paths = DriverPaths.from_config(load_params())
            path = memory_path(repo.path, args.memory_db) if args.memory_db or repo.path != paths.database else paths.memory
            if not path.is_file():
                parser.error("找不到驾驶记忆库")
            try:
                rows = MemoryStore(path).driver_history(args.user_id, args.source,
                                                        gallery_key=str(repo.path), limit=args.limit)
            except ValueError as error:
                parser.error(str(error))
            print(json.dumps(rows, ensure_ascii=False, indent=2))
            return
        if args.action == "profile-show":
            profile = repo.get_profile(args.user_id)
            if profile is None:
                parser.error("驾驶员尚未注册")
        else:
            changes = {key: getattr(args, key) for key in SETTINGS if getattr(args, key) is not None}
            if changes.keys() & set(args.clear):
                parser.error("同一字段不能同时设置和清空")
            changes.update(dict.fromkeys(args.clear))
            try:
                profile = repo.update_settings(args.user_id, changes, calibration_source=args.calibration_source)
            except KeyError:
                parser.error("驾驶员尚未注册")
            except ValueError as error:
                parser.error(str(error))
        print(json.dumps(asdict(profile), ensure_ascii=True, indent=2))
        return

    models = args.models or DriverPaths.from_config(load_params()).models
    service = IdentityService(FaceEncoder(models), SQLiteIdentityRepository(args.db))
    if args.action == "register":
        profile = DriverProfile(args.user_id, args.name, args.voice_style)
        value = {"user_id": profile.user_id, "registered_templates": service.register(
            profile, (read_image(path) for path in args.images), replace=args.replace)}
    else:
        value = asdict(service.recognize(read_image(args.image)))
    print(json.dumps(value, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
