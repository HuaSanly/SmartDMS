"""Fixed-size YOLO26 one-to-one ONNX inference."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .types import Detection, Person, object_class_map

_CUDA_DLL_HANDLES: list[object] = []


def _register_cuda_dll_dirs() -> None:
    """Register pip-installed nvidia/*/bin directories so cuDNN 9 sublibraries load on Windows."""
    if os.name != "nt":
        return
    candidates: list[Path] = []
    if custom := os.environ.get("SMARTDMS_CUDA_DLL_DIR"):
        candidates.append(Path(custom))
    for base in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",):
        if base.is_dir():
            candidates.extend(sorted(p for p in base.glob("*/bin") if p.is_dir()))
    current_path = os.environ.get("PATH", "")
    existing = {entry.lower() for entry in current_path.split(os.pathsep) if entry}
    added: list[str] = []
    for directory in candidates:
        if not directory.is_dir():
            continue
        resolved = str(directory.resolve())
        if hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(resolved))
            except OSError:
                pass
        if resolved.lower() not in existing:
            added.append(resolved)
            existing.add(resolved.lower())
    if added:
        os.environ["PATH"] = os.pathsep.join([*added, current_path]) if current_path else os.pathsep.join(added)


def letterbox(frame: np.ndarray, height: int, width: int) -> tuple[np.ndarray, float, int, int]:
    source_height, source_width = frame.shape[:2]
    gain = min(width / source_width, height / source_height)
    resized_width, resized_height = max(1, round(source_width * gain)), max(1, round(source_height * gain))
    half_x, half_y = (width - resized_width) / 2, (height - resized_height) / 2
    left, top = round(half_x - 0.1), round(half_y - 0.1)
    resized = cv2.resize(frame, (resized_width, resized_height))
    padded = cv2.copyMakeBorder(
        resized, top, round(half_y + 0.1), left, round(half_x + 0.1),
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, gain, left, top


def decode(
    output: np.ndarray, *, pose: bool, conf: float, original: tuple[int, int],
    gain: float, left: int, top: int, classes: dict[int, str],
) -> list[Person] | list[Detection]:
    columns = 57 if pose else 6
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[-1] != columns:
        raise ValueError(f"Unexpected YOLO26 output {output.shape}, expected (1, N, {columns})")
    rows = output[0]
    rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= conf) & (rows[:, 4] <= 1)]
    height, width = original
    boxes = rows[:, :4]
    boxes[:, ::2] = np.clip((boxes[:, ::2] - left) / gain, 0, width)
    boxes[:, 1::2] = np.clip((boxes[:, 1::2] - top) / gain, 0, height)
    people: list[Person] = []
    objects: list[Detection] = []
    for row in rows:
        x1, y1, x2, y2 = bbox = tuple(map(float, row[:4]))
        confidence, class_id = float(row[4]), int(row[5])
        if x2 <= x1 or y2 <= y1 or class_id != row[5]:
            continue
        if pose and class_id == 0:
            points = row[6:].reshape(17, 3).copy()
            points[:, 0] = np.clip((points[:, 0] - left) / gain, 0, width)
            points[:, 1] = np.clip((points[:, 1] - top) / gain, 0, height)
            people.append(Person(bbox, confidence, points))
        if not pose and class_id in classes:
            objects.append(Detection(classes[class_id], confidence, bbox))
    return people if pose else objects


class OnnxModel:
    def __init__(self, path: Path, task: str, conf: float, threads: int, *,
                 provider: str = "CPUExecutionProvider"):
        if not path.is_file():
            raise FileNotFoundError(path)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=[provider],
        )
        if provider == "CUDAExecutionProvider":
            if provider not in self.session.get_providers():
                raise RuntimeError(f"CUDA could not load {path.name}. Check the CUDA 12 and cuDNN 9 runtime DLLs.")
            self.session.disable_fallback()
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        shape = inputs[0].shape
        if (len(inputs) != 1 or len(shape) != 4 or shape[:2] != [1, 3]
                or any(not isinstance(size, int) or size <= 0 for size in shape[2:])
                or inputs[0].type != "tensor(float)"):
            raise ValueError(f"{path}: expected fixed FP32 input (1, 3, H, W), found {shape}")
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.pose = task == "pose"
        columns = 57 if self.pose else 6
        if metadata.get("task") != task or len(outputs) != 1 or len(outputs[0].shape) != 3:
            raise ValueError(f"{path}: export YOLO26 {task} with the module's export command")
        output_columns = outputs[0].shape[-1]
        if isinstance(output_columns, int) and output_columns != columns:
            raise ValueError(f"{path}: export YOLO26 {task} with the module's export command")
        self.classes = {}
        if self.pose:
            if tuple(ast.literal_eval(metadata.get("kpt_shape", "[]"))) != (17, 3):
                raise ValueError(f"{path}: expected 17 COCO pose keypoints with confidence")
        else:
            names = ast.literal_eval(metadata.get("names", "{}"))
            self.classes = object_class_map({int(k): v for k, v in names.items()})
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        self.height, self.width = shape[2:]
        self.conf = conf

    def infer(self, frame: np.ndarray) -> list[Person] | list[Detection]:
        tensor, gain, left, top = letterbox(frame, self.height, self.width)
        output, = self.session.run([self.output_name], {self.input_name: tensor})
        return decode(output, pose=self.pose, conf=self.conf, original=frame.shape[:2],
                      gain=gain, left=left, top=top, classes=self.classes)


class OnnxBackend:
    def __init__(self, detect: Path, pose: Path | None, object_conf: float, pose_conf: float,
                 threads: int, *, device: str = "cpu", phone_detect: Path | None = None):
        provider = "CPUExecutionProvider"
        if device == "cuda":
            import onnxruntime as ort

            provider = "CUDAExecutionProvider"
            if provider not in ort.get_available_providers():
                raise RuntimeError("CUDA requires an ONNX Runtime GPU environment (onnxruntime-gpu).")
            _register_cuda_dll_dirs()
            ort.preload_dlls(directory=os.environ.get("SMARTDMS_CUDA_DLL_DIR"))
        self.detect = OnnxModel(detect, "detect", object_conf, threads, provider=provider)
        self.pose = (OnnxModel(pose, "pose", pose_conf, threads, provider=provider)
                     if pose is not None else None)
        self.phone_detector = None
        if phone_detect is not None:
            self.phone_detector = (self.detect if phone_detect == detect else
                                   OnnxModel(phone_detect, "detect", 0.25, threads, provider=provider))
        self.object_classes = frozenset(self.detect.classes.values())

    def infer_objects(self, frame: np.ndarray) -> list[Detection]:
        return self.detect.infer(frame)

    def infer_phones(self, frame: np.ndarray) -> list[Detection]:
        if self.phone_detector is None:
            return []
        return [item for item in self.phone_detector.infer(frame) if item.label == "phone"]

    def infer(self, frame: np.ndarray) -> tuple[list[Detection], list[Person]]:
        if self.pose is None:
            raise RuntimeError("Pose weights are required for human interaction")
        return self.infer_objects(frame), self.pose.infer(frame)
