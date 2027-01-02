"""Local driver photo, uploaded avatar and per-driver wake word helpers."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re

import cv2
import numpy as np

from interaction.dialogue.config import model_files
from interaction.dialogue.wake_word import check_words, encode_words
from utils import get_module_config, resolve_path


def parse_wake_words(raw: str | Sequence[str] | None) -> list[str]:
    """Split user input into deduplicated wake words. Empty input means system default."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in re.split(r"[,，、;\n\s]+", raw) if part.strip()]
    else:
        items = [str(part).strip() for part in raw if str(part).strip()]
    return list(dict.fromkeys(items))


def validate_wake_words(raw: str | Sequence[str] | None, *, params: dict | None = None) -> list[str]:
    """Validate optional per-driver Chinese wake words against KWS rules and token table."""
    words = parse_wake_words(raw)
    if not words:
        return []
    checked = list(check_words(words))
    kws_dir = None
    if params:
        interaction = get_module_config("interaction", params)
        dialogue = get_module_config("dialogue", interaction)
        kws_dir = dialogue.get("kws_dir")
    kws_path = resolve_path(kws_dir or "weights/kws")
    try:
        files = model_files(str(kws_path), "epoch-12-avg-2-chunk-16-left-64")
    except FileNotFoundError:
        files = None
    if files and Path(files["tokens"]).is_file():
        encode_words(checked, files["tokens"])
    return checked


def _center_square(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return image[y0:y0 + side, x0:x0 + side]


def crop_registration_photo(frame: np.ndarray, face: np.ndarray | None = None,
                            *, size: int = 480) -> np.ndarray:
    """Create a clean square portrait from a BGR camera frame without saving raw video."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise ValueError("无效的相机画面，无法保存注册照片。")
    h, w = frame.shape[:2]
    if face is not None and len(face) >= 4 and np.isfinite(face[:4]).all():
        x, y, fw, fh = [float(v) for v in face[:4]]
        if fw > 0 and fh > 0:
            side = max(fw, fh) * 2.1
            cx = x + fw / 2.0
            cy = y + fh * 0.45
            side = min(side, float(min(w, h)))
            x1 = int(round(max(0.0, min(cx - side / 2.0, w - side))))
            y1 = int(round(max(0.0, min(cy - side / 2.0, h - side))))
            span = max(1, int(round(side)))
            crop = frame[y1:min(h, y1 + span), x1:min(w, x1 + span)]
        else:
            crop = _center_square(frame)
    else:
        crop = _center_square(frame)
    if not crop.size:
        crop = _center_square(frame)
    interp = cv2.INTER_AREA if min(crop.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def save_registration_photo(frame: np.ndarray, dest: Path, face: np.ndarray | None = None) -> Path:
    """Encode and write a cropped JPEG registration photo (safe for non-ASCII Windows paths)."""
    portrait = crop_registration_photo(frame, face)
    ok, encoded = cv2.imencode(".jpg", portrait, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise OSError("无法编码注册照片。")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(encoded.tobytes())
    return dest


def save_avatar_file(source: str | Path, dest: Path, *, max_side: int = 256) -> Path:
    """Read a user-selected image file, center-crop to square and save as a PNG avatar."""
    src = Path(source)
    if not src.is_file():
        raise ValueError("所选头像文件不存在。")
    data = src.read_bytes()
    if not data:
        raise ValueError("所选头像文件为空。")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ValueError("无法读取该图片，请选择有效的 PNG / JPG / WebP 图片。")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    square = _center_square(image)
    side = min(square.shape[0], max_side)
    interp = cv2.INTER_AREA if square.shape[0] > side else cv2.INTER_LINEAR
    resized = cv2.resize(square, (side, side), interpolation=interp)
    ok, encoded = cv2.imencode(".png", resized)
    if not ok:
        raise OSError("无法编码头像文件。")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(encoded.tobytes())
    return dest


def remove_media_file(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.is_file() and not path.is_symlink():
            path.unlink()
    except OSError:
        pass
