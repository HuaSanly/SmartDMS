"""独占视频源和推理管线，按最新帧向 Qt 提供有界快照。"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import replace
from threading import Lock
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QThread, pyqtSignal

from camera import CameraCapture
from perception.eye_tracker.inference import GazeZones
from pipeline import SmartDMSPipeline
from utils import get_logger, get_module_config, is_module_enabled

from .session import Session, gaze_readout
from .voice import VoiceSession

if TYPE_CHECKING:
    from interaction import LLMBridge

logger = get_logger(__name__)


class MonitorThread(QThread):
    status = pyqtSignal(str)

    def __init__(self, params: Mapping[str, Any], vehicle=None, *, llm_bridge: LLMBridge | None = None) -> None:
        super().__init__()
        self.params = params
        self.vehicle = vehicle
        interaction = get_module_config("interaction", params)
        enabled = (is_module_enabled("interaction", params)
                   and is_module_enabled("dialogue", interaction, default=True))
        self.voice = VoiceSession(enabled, llm_bridge)
        self.report_path = None
        self.archived = False
        self.review_session = None
        self._lock = Lock()
        self._latest: dict[str, Any] | None = None
        self._pending_profile: Any = None

    def apply_profile_update(self, profile: Any) -> None:
        """Queue an online DriverProfile edit to refresh the active pipeline safely."""
        with self._lock:
            self._pending_profile = profile

    def _consume_profile_update(self, pipeline: SmartDMSPipeline) -> None:
        with self._lock:
            updated, self._pending_profile = self._pending_profile, None
        if updated is None:
            return
        user_id = getattr(updated, "user_id", None)
        if not user_id:
            return
        session = getattr(pipeline, "driver_session", None)
        if session is not None and getattr(session, "identity", None) is not None:
            if session.identity.profile.user_id == user_id:
                session.identity = replace(session.identity, profile=updated)
                if updated.name:
                    session.driver_names[user_id] = updated.name
        current = getattr(pipeline, "profile", None)
        if isinstance(current, Mapping) and current.get("user_id") == user_id:
            merged = updated.as_pipeline_mapping()
            for key in ("ear_base", "pitch_base", "yaw_base", "blink_rate_base",
                        "calibration_source", "calibration_version"):
                if current.get(key) is not None and merged.get(key) is None:
                    merged[key] = current[key]
            pipeline.profile = merged

    def take(self) -> dict[str, Any] | None:
        with self._lock:
            packet, self._latest = self._latest, None
            return packet

    def run(self) -> None:
        try:
            with (
                CameraCapture(get_module_config("camera", self.params)) as camera,
                SmartDMSPipeline(self.params, intrinsics=camera.intrinsics, vehicle=self.vehicle) as pipeline,
                self.voice.attach(pipeline.interaction, pipeline=pipeline),
            ):
                session = pipeline.driver_session
                if session is not None:
                    self.report_path = session.directory / "trip_report.json"
                    session.allow_vehicle_commands = camera.is_live_camera
                    session.risk_source = "实时摄像头" if camera.is_live_camera else "本地视频"
                self._monitor(camera, pipeline)
            if self.report_path:
                self.archived = self.report_path.is_file() and self.report_path.with_suffix(".md").is_file()
                if self.archived and session.profile and session.last_at is not None:
                    self.review_session = session
        except Exception as error:
            logger.exception("桌面监测启动或运行失败")
            self.status.emit(f"监测失败 · {error}")

    def _monitor(self, camera: CameraCapture, pipeline: SmartDMSPipeline) -> None:
        session = Session()
        devices = tuple((getattr(module, "onnx_device", None) or "—").upper()
                        for module in (pipeline.eye_tracker, pipeline.behavior_tracker))
        eye_config = get_module_config("eye_tracker", self.params)
        zone_config = eye_config.get("gaze_zones") or {}
        unavailable = None
        if not is_module_enabled("head_tracker", self.params):
            unavailable = "头部追踪已关闭"
        elif not is_module_enabled("eye_tracker", self.params):
            unavailable = "眼部检测已关闭"
        elif not eye_config.get("gaze_enabled", True):
            unavailable = "视线估计已关闭"
        elif pipeline.head_tracker is None or pipeline.eye_tracker is None or devices[0] == "—":
            unavailable = "视线模型不可用"
        zones = (GazeZones(driver_side=zone_config.get("driver_side", "left"))
                 if unavailable else GazeZones(**zone_config))
        previous = None
        fps = None
        while not self.isInterruptionRequested():
            packet = camera.read()
            if packet is None:
                if self.isInterruptionRequested():
                    return
                self.status.emit("摄像头连接中断" if camera.is_live_camera else "视频已结束")
                return
            frame_id, timestamp, frame = packet
            self._consume_profile_update(pipeline)
            state = pipeline.process_frame(frame, frame_id=frame_id, timestamp=timestamp)
            session.update(state)
            now = time.monotonic()
            if previous is not None and now > previous:
                instant = 1 / (now - previous)
                fps = instant if fps is None else 0.9 * fps + 0.1 * instant
            previous = now
            # 传递未经绘制的帧，切换图层时无需再次执行推理。
            snapshot = dict(frame=frame, intrinsics=camera.intrinsics, state=state,
                            gaze=gaze_readout(state, unavailable, zones=zones), gaze_zones=zones,
                            devices=devices, fps=fps, **session.snapshot())
            with self._lock:
                self._latest = snapshot


class ReviewThread(QThread):
    status = pyqtSignal(str)

    def __init__(self, session, config, assistant, user_id):
        super().__init__()
        self.session = session
        self.config = config
        self.assistant = assistant
        self.user_id = user_id

    def run(self):
        from personalization.driver_dialogue import run_report_voice

        try:
            self.session.capture_report_question(self.user_id)
            run_report_voice(self.session, self.config, assistant=self.assistant,
                             stop_requested=self.isInterruptionRequested, on_status=self.status.emit)
        except Exception:
            logger.exception("桌面语音复盘失败")
            self.status.emit("语音复盘失败，请检查驾驶员身份、报告、麦克风权限和语音模型。")
        else:
            self.status.emit("语音复盘已结束。")
