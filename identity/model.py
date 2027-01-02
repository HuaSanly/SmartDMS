"""Local YuNet detection and SFace alignment, embedding and cosine similarity."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

MODELS = {
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "face_recognition_sface_2021dec.onnx": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
}
TEMPLATE_ID = "opencv-sface-bgr-aligncrop-v1:" + next(reversed(MODELS.values()))
THRESHOLD = 0.50
MARGIN = 0.10


def embedding_is_valid(value):
    return (isinstance(value, np.ndarray) and value.shape == (128,)
            and value.dtype == np.float32 and np.isfinite(value).all()
            and np.linalg.norm(value.astype(np.float64)) > 0)


@dataclass
class FaceObservation:
    status: str
    faces: tuple
    elapsed_ms: float
    aligned: np.ndarray | None = None
    embedding: np.ndarray | None = None


class FaceEncoder:
    def __init__(self, model_dir: str | Path):
        paths = [Path(model_dir) / name for name in MODELS]
        for path, expected in zip(paths, MODELS.values()):
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Unexpected model SHA-256: {path.name}")
        backend = (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
        self.detector = cv2.FaceDetectorYN.create(str(paths[0]), "", (320, 320), .85, .3, 5000, *backend)
        self.recognizer = cv2.FaceRecognizerSF.create(str(paths[1]), "", *backend)

    def detect(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        return () if faces is None else tuple(faces)

    def align(self, frame, face):
        return self.recognizer.alignCrop(frame, face)

    def embed(self, aligned):
        result = self.recognizer.feature(aligned)
        return None if result is None else result.reshape(-1).copy()

    def cosine(self, query, reference):
        # OpenCV normalizes its input Mats in-place; keep registered and reused probes unchanged.
        return self.recognizer.match(query[None].copy(), reference[None].copy(), cv2.FaceRecognizerSF_FR_COSINE)

    def analyze(self, frame, *, target_bbox=None) -> FaceObservation:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        start = perf_counter()
        faces = ()
        aligned = None

        def result(status, embedding=None):
            return FaceObservation(status, faces, (perf_counter()-start)*1000, aligned, embedding)

        try:
            faces = self.detect(frame)
        except cv2.error:
            return result("detection_error")
        if target_bbox is not None:
            # Only monitoring supplies a primary face. Enrollment still requires exactly one face.
            left, top, right, bottom = target_bbox
            best_overlap = 0
            target_area = (right - left) * (bottom - top)
            primary = None
            for candidate in faces:
                x, y, w, h = candidate[:4]
                if not (left <= x + w / 2 <= right and top <= y + h / 2 <= bottom):
                    continue
                overlap = (min(right, x + w) - max(left, x)) * (min(bottom, y + h) - max(top, y))
                union = target_area + w * h - overlap
                iou = overlap / union if union > 0 else 0
                if iou > best_overlap:
                    best_overlap, primary = iou, candidate
            faces = () if primary is None else (primary,)
        if len(faces) != 1:
            return result("no_face" if not faces else "multiple_faces")
        face = faces[0]
        if face.shape != (15,) or not np.isfinite(face).all() or np.any(face[2:4] <= 0):
            return result("invalid_detection")
        points = face[4:14].reshape(5, 2)
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            return result("alignment_failed")
        try:
            aligned = self.align(frame, face)
        except cv2.error:
            return result("alignment_failed")
        if aligned is None or aligned.shape != (112, 112, 3):
            return result("alignment_failed")
        try:
            embedding = self.embed(aligned)
        except cv2.error:
            return result("embedding_failed")
        if not embedding_is_valid(embedding):
            return result("embedding_failed")
        return result("embedded", embedding)
