from __future__ import annotations

import numpy as np
from ultralytics import YOLO

from ..inference.types import Detection, Person, object_class_map


class TorchBackend:
    def __init__(self, detect, pose, *, imgsz=640, device="cpu", object_conf=0.25, pose_conf=0.35):
        self.detect = YOLO(str(detect), task="detect")
        self.pose = None if pose is None else YOLO(str(pose), task="pose")
        self.mapping = object_class_map(self.detect.names)
        self.object_classes = frozenset(self.mapping.values())
        self.options = {"imgsz": imgsz, "device": device, "rect": False,
                        "nms": False, "verbose": False}
        self.object_conf, self.pose_conf = object_conf, pose_conf

    def infer_objects(self, frame: np.ndarray) -> list[Detection]:
        detect, = self.detect.predict(frame, conf=self.object_conf, **self.options)
        return [Detection(self.mapping[int(category)], float(conf), tuple(map(float, box)))
                for box, conf, category in zip(detect.boxes.xyxy.cpu().numpy(),
                                              detect.boxes.conf.cpu().numpy(),
                                              detect.boxes.cls.cpu().numpy())
                if int(category) in self.mapping]

    def infer(self, frame: np.ndarray) -> tuple[list[Detection], list[Person]]:
        objects = self.infer_objects(frame)
        if self.pose is None:
            raise RuntimeError("Pose weights are required for human interaction")
        pose, = self.pose.predict(frame, conf=self.pose_conf, **self.options)
        people = [Person(tuple(map(float, box)), float(conf), points.copy())
                  for box, conf, points in zip(pose.boxes.xyxy.cpu().numpy(),
                                               pose.boxes.conf.cpu().numpy(),
                                               pose.keypoints.data.cpu().numpy())]
        return objects, people
