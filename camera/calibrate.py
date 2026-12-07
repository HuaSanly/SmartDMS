"""从实时采图或离线图片中检测棋盘格角点并标定相机。"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

from utils import get_logger, get_module_config, resolve_path

from .capture import CameraCapture
from .undistort import DEFAULT_INTRINSICS_PATH, CameraIntrinsics, Undistorter

logger = get_logger(__name__)

_MIN_SAMPLES = 5
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def detect_chessboard_corners(
    frame: NDArray[np.uint8], pattern_size: tuple[int, int]
) -> NDArray[np.float32] | None:
    """检测完整的棋盘格，返回亚像素角点坐标。"""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(
        gray, pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if found:
        return corners

    found, corners = cv2.findChessboardCorners(
        gray, pattern_size, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return None

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def calibrate_from_corners(
    image_points: Sequence[NDArray[np.float32]],
    image_size: tuple[int, int],
    pattern_size: tuple[int, int],
    square_size_mm: float,
) -> tuple[CameraIntrinsics, float]:
    """标定相机，返回内参与所有角点的平均欧氏重投影误差（像素）。"""
    if not math.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("棋盘格单格边长必须为有限正数")
    if len(image_points) == 0:
        raise ValueError("至少需要一组棋盘格角点")

    cols, rows = pattern_size
    world = np.zeros((cols * rows, 3), dtype=np.float32)
    world[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square_size_mm
    corners = [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2) for points in image_points]
    _, matrix, dist, rotations, translations = cv2.calibrateCamera(
        [world] * len(corners), corners, image_size, None, None
    )
    dist = dist.reshape(-1)[:5]

    total_error = 0.0
    for observed, rotation, translation in zip(corners, rotations, translations, strict=True):
        projected, _ = cv2.projectPoints(world, rotation, translation, matrix, dist)
        total_error += float(np.linalg.norm(projected - observed, axis=2).sum(dtype=np.float64))
    mean_error = total_error / (len(corners) * len(world))
    if not (np.isfinite(matrix).all() and np.isfinite(dist).all() and math.isfinite(mean_error)):
        raise ValueError("标定结果含非有限数值，请更换棋盘格视角重新采集")

    width, height = image_size
    return CameraIntrinsics(matrix, dist, width, height, calibrated=True), mean_error


def save_camera_intrinsics(
    intrinsics: CameraIntrinsics,
    output_path: str | Path,
    *,
    reprojection_error: float | None = None,
    sample_count: int | None = None,
    pattern_size: tuple[int, int] | None = None,
    square_size_mm: float | None = None,
) -> Path:
    """将标定结果保存为与相机加载器兼容的 YAML。"""
    matrix = intrinsics.camera_matrix
    data = {
        "calibrated": intrinsics.calibrated,
        "image_size": {"width": int(intrinsics.image_width), "height": int(intrinsics.image_height)},
        "intrinsics": {
            "fx": float(matrix[0, 0]),
            "fy": float(matrix[1, 1]),
            "cx": float(matrix[0, 2]),
            "cy": float(matrix[1, 2]),
        },
        "distortion_coefficients": intrinsics.dist_coeffs.tolist(),
    }
    if reprojection_error is not None:
        data["reprojection_error"] = float(reprojection_error)
    if sample_count is not None:
        data["sample_count"] = int(sample_count)
    if pattern_size is not None:
        data["pattern_size"] = {"cols": int(pattern_size[0]), "rows": int(pattern_size[1])}
    if square_size_mm is not None:
        data["square_size_mm"] = float(square_size_mm)

    header = (
        "# Smart-DMS 棋盘格相机标定结果。图像尺寸、焦距和主点坐标的单位为像素。\n"
        "# OpenCV 五参数畸变系数顺序为 [k1, k2, p1, p2, k3]。\n"
        "# reprojection_error 为全部角点的平均欧氏重投影误差，单位为像素。\n"
        "# pattern_size 记录内角点列数和行数，square_size_mm 为单格边长（毫米）。\n"
    )
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temp_path = Path(directory) / path.name
        temp_path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        temp_path.replace(path)
    return path


def _load_samples(
    directory: str, pattern_size: tuple[int, int]
) -> tuple[list[NDArray[np.float32]], NDArray[np.uint8]]:
    samples = []
    reference = None
    image_size = None
    for path in sorted(resolve_path(directory).iterdir()):
        if not path.is_file() or path.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if frame is None:
            logger.warning("无法读取图片，已跳过：%s", path)
            continue

        size = frame.shape[1::-1]
        if image_size is None:
            image_size = size
        elif image_size != size:
            raise ValueError(f"图片分辨率 {size} 与首张图片 {image_size} 不一致：{path}")

        corners = detect_chessboard_corners(frame, pattern_size)
        if corners is None:
            logger.warning("未检出完整棋盘格，已跳过：%s", path)
            continue
        samples.append(corners)
        reference = frame
        logger.info("已检出棋盘格角点 | 样本 %d | %s", len(samples), path.name)

    if reference is None or len(samples) < _MIN_SAMPLES:
        raise ValueError(f"仅获得 {len(samples)} 张有效样本，至少需要 {_MIN_SAMPLES} 张，建议 ≥15 张")
    return samples, reference


def _window_open(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def _draw_text(
    frame: NDArray[np.uint8], text: str, origin: tuple[int, int], *, scale: float = 0.65
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    width = cv2.getTextSize(text, font, scale, 1)[0][0]
    scale *= min(1.0, max(1, frame.shape[1] - origin[0] - 8) / width)
    cv2.putText(frame, text, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, origin, font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _capture_samples(
    source_override: str | None, pattern_size: tuple[int, int], square_size_mm: float
) -> tuple[list[NDArray[np.float32]], NDArray[np.uint8]] | None:
    config = get_module_config("camera")
    config.update(undistort=False, flip=False)
    if source_override is not None:
        try:
            config["source"] = int(source_override)
        except ValueError:
            config["source"] = source_override

    name = "Camera calibration"
    cols, rows = pattern_size
    samples = []
    reference = None
    notice = ""
    notice_until = 0.0
    with CameraCapture(config) as camera:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        try:
            while True:
                packet = camera.read()
                if packet is None:
                    logger.info("视频源结束，采集到 %d 张有效样本", len(samples))
                    return None
                frame = packet[2]
                corners = detect_chessboard_corners(frame, pattern_size)
                display = frame.copy()
                if corners is not None:
                    cv2.drawChessboardCorners(display, pattern_size, corners, True)
                _draw_text(
                    display,
                    f"Samples: {len(samples)} | Board: {cols}x{rows} ({square_size_mm:.1f}mm) | "
                    "[SPACE] Capture [C] Calibrate [R] Reset [Q] Quit",
                    (12, 28),
                )
                if time.monotonic() < notice_until:
                    _draw_text(display, notice, (12, 55))
                cv2.imshow(name, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")) or not _window_open(name):
                    return None
                if key == ord(" "):
                    if corners is None:
                        notice = "Show the full board before capturing."
                    elif reference is not None and frame.shape[:2] != reference.shape[:2]:
                        notice = "Frame size changed. Reset before capturing."
                    else:
                        samples.append(corners)
                        reference = frame
                        notice = f"Captured sample {len(samples)}."
                elif key in (ord("r"), ord("R")):
                    samples.clear()
                    reference = None
                    notice = "Samples cleared."
                elif key in (ord("c"), ord("C")):
                    if reference is not None and len(samples) >= _MIN_SAMPLES:
                        return samples, reference
                    notice = f"Capture at least {_MIN_SAMPLES} samples (15 or more recommended)."
                else:
                    continue
                notice_until = time.monotonic() + 2.0
        finally:
            cv2.destroyAllWindows()


def _preview(frame: NDArray[np.uint8], intrinsics: CameraIntrinsics) -> bool:
    corrected = Undistorter(intrinsics).apply(frame)
    comparison = np.hstack((frame, corrected))
    _draw_text(comparison, "Original", (12, 28))
    _draw_text(comparison, "Undistorted", (frame.shape[1] + 12, 28))
    _draw_text(comparison, "[S] Save  [Q / ESC] Discard", (12, comparison.shape[0] - 12))
    name = "Calibration preview"
    height, width = comparison.shape[:2]
    scale = min(1.0, 1280 / width, 720 / height)
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(name, round(width * scale), round(height * scale))
        cv2.imshow(name, comparison)
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")) or not _window_open(name):
                return False
            if key in (ord("s"), ord("S")):
                return True
    finally:
        cv2.destroyAllWindows()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析棋盘格标定命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="python -m camera.calibrate", description="使用棋盘格标定相机内参和畸变系数"
    )
    parser.add_argument("--cols", type=int, default=11, help="棋盘格内角点列数（默认 11）")
    parser.add_argument("--rows", type=int, default=8, help="棋盘格内角点行数（默认 8）")
    parser.add_argument(
        "--square-size", type=float, default=20.0, help="棋盘格单格边长，单位为毫米（默认 20.0）"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", help="临时覆盖采集用的摄像头编号或视频路径")
    source.add_argument("--images", help="包含棋盘格图片的目录，用于离线标定")
    parser.add_argument(
        "--output", default=str(DEFAULT_INTRINSICS_PATH), help="输出 YAML（默认 configs/camera_intrinsics.yaml）"
    )
    parser.add_argument("--no-preview", action="store_true", help="跳过对比预览，直接保存标定结果")
    args = parser.parse_args(argv)
    if args.cols < 3 or args.rows < 3:
        parser.error("--cols 和 --rows 都必须至少为 3")
    if not math.isfinite(args.square_size) or args.square_size <= 0:
        parser.error("--square-size 必须是有限正数")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """采集样本、执行标定并按用户选择保存结果。"""
    args = parse_args(argv)
    pattern_size = (args.cols, args.rows)
    try:
        if args.images is not None:
            captured = _load_samples(args.images, pattern_size)
        else:
            captured = _capture_samples(args.source, pattern_size, args.square_size)
        if captured is None:
            return 0

        samples, reference = captured
        intrinsics, error = calibrate_from_corners(
            samples, reference.shape[1::-1], pattern_size, args.square_size
        )
        if error < 0.5:
            rating = "优秀"
        elif error <= 1.0:
            rating = "可用"
        else:
            rating = "建议重拍"
        logger.info(
            "标定完成 | 样本 %d | 平均重投影误差 %.4f px（%s）\n内参矩阵\n%s\n畸变系数\n%s",
            len(samples),
            error,
            rating,
            intrinsics.camera_matrix,
            intrinsics.dist_coeffs,
        )
        if args.no_preview or _preview(reference, intrinsics):
            path = save_camera_intrinsics(
                intrinsics,
                args.output,
                reprojection_error=error,
                sample_count=len(samples),
                pattern_size=pattern_size,
                square_size_mm=args.square_size,
            )
            logger.info("标定结果已保存到 %s", path)
        else:
            logger.info("已放弃保存标定结果")
    except (OSError, ValueError, RuntimeError, cv2.error, yaml.YAMLError) as error:
        logger.error("标定失败：%s", error)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
