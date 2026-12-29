"""极简两步驾驶员注册与姿态校准对话框。"""
from __future__ import annotations

from contextlib import ExitStack
from math import ceil
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QSizePolicy,
    QVBoxLayout,
)
from qfluentwidgets import (
    AvatarWidget, BodyLabel, CaptionLabel, CheckBox, FluentIcon as Icon, LineEdit,
    PrimaryPushButton, ProgressBar, PushButton, SimpleCardWidget, StrongBodyLabel, SubtitleLabel,
    Theme, setTheme, setThemeColor,
)

from camera import CameraCapture
from identity import FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.enrollment import Enrollment, STYLES
from identity.media import (
    crop_registration_photo, remove_media_file, save_avatar_file, save_registration_photo,
    validate_wake_words,
)
from identity.paths import DriverPaths
from interaction import VoiceManager
from interaction.reply_speech import reply_wav
from interaction.vehicle import read_vehicle
from perception.eye_tracker.inference.eye_state import EyeState
from perception.head_tracker import HeadTracker
from personalization.driver_data import DriverData

COUNTDOWN_SECONDS = 2.4
PROBE_INTERVAL_SECONDS = 0.25


def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        setTheme(Theme.LIGHT)
        setThemeColor("#008c91")
    return app


def _bgr_to_pixmap(frame) -> QPixmap:
    height, width = frame.shape[:2]
    image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
    return QPixmap.fromImage(image.copy())


class CameraPreview(QLabel):
    """Copy the frame before the camera reuses its buffer and render optional guide HUD."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(460, 280)
        self.setStyleSheet("background:#0f1722; color:#d7e0ea; border-radius:14px;")
        self._frame_pixmap: QPixmap | None = None
        self._guide_enabled = False
        self._guide_tone = "idle"
        self._countdown: int | None = None
        self._banner = ""

    def set_guide(self, *, enabled: bool = True, tone: str = "idle",
                  countdown: int | None = None, banner: str = "") -> None:
        self._guide_enabled = enabled
        self._guide_tone = tone
        self._countdown = countdown
        self._banner = banner
        self.update()

    def clear_preview(self, text: str = "") -> None:
        self._frame_pixmap = None
        self._countdown = None
        self.setPixmap(QPixmap())
        self.setText(text)
        self.update()

    def show_frame(self, frame) -> None:
        self._frame_pixmap = _bgr_to_pixmap(frame)
        self.setText("")
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        rect = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(rect, 14, 14)
        painter.setClipPath(clip)
        painter.fillRect(rect, QColor("#0f1722"))

        if self._frame_pixmap is not None and not self._frame_pixmap.isNull():
            scaled = self._frame_pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) / 2
            y = (self.height() - scaled.height()) / 2
            painter.drawPixmap(int(x), int(y), scaled)
        else:
            painter.setPen(QColor("#c7d4e2"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text() or "正在打开摄像头…")

        if self._guide_enabled:
            colors = {
                "idle": QColor(255, 255, 255, 130),
                "countdown": QColor("#18b5be"),
                "calibrating": QColor("#3cc47c"),
                "warning": QColor("#f0a030"),
            }
            guide_color = colors.get(self._guide_tone, colors["idle"])
            oval_h = min(self.height() * 0.66, self.width() * 0.46)
            oval_w = oval_h * 0.78
            oval = QRectF(
                (self.width() - oval_w) / 2,
                (self.height() - oval_h) / 2 - 12,
                oval_w,
                oval_h,
            )
            pen = QPen(guide_color, 2.5 if self._guide_tone != "idle" else 2.0)
            if self._guide_tone == "idle":
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(oval)

            if self._countdown is not None:
                badge = QRectF(self.width() / 2 - 34, self.height() / 2 - 46, 68, 68)
                painter.setPen(QPen(QColor("#18b5be"), 2))
                painter.setBrush(QColor(15, 23, 34, 195))
                painter.drawEllipse(badge)
                font = QFont(self.font())
                font.setPointSize(26)
                font.setBold(True)
                painter.setFont(font)
                painter.setPen(QColor("#ffffff"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(self._countdown))

            if self._banner:
                font = QFont(self.font())
                font.setPointSize(10)
                painter.setFont(font)
                metrics = painter.fontMetrics()
                pill_w = min(self.width() - 36, metrics.horizontalAdvance(self._banner) + 34)
                pill_h = 32
                pill = QRectF((self.width() - pill_w) / 2, self.height() - pill_h - 14, pill_w, pill_h)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(15, 23, 34, 190))
                painter.drawRoundedRect(pill, 16, 16)
                painter.setPen(QColor("#f5f8fb"))
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._banner)
        painter.end()


class EnrollmentView(QDialog):
    """极简两步流程：1) 直接开摄像头自动倒计时+校准；2) 个性化设置并确认。"""

    def __init__(self, params, vehicle=None, *, calibrate_only=False, manage_only=False,
                 trial_driver=None, target_user_id=None, parent=None):
        super().__init__(parent)
        self.params, self.vehicle = params, vehicle
        self.demo = isinstance(params["camera"]["source"], str)
        self.calibrate_only = calibrate_only
        self.manage_only = manage_only
        self.trial_driver = trial_driver
        self.target_user_id = target_user_id
        self.resources = ExitStack()
        self.camera = self.head = self.eyes = self.voice = self.enrollment = None
        self.profile = self.data = self.frame = self.result_code = None
        self.saved_profile = None
        self.existing_profile_id: str | None = None
        self.captured_frame = None
        self.captured_face = None
        self.avatar_source: Path | None = None
        self.stage = "init"
        self._countdown_started: float | None = None
        self._last_probe_at = 0.0
        self._last_probe_status = "no_face"
        self._retry_after = 0.0
        self.style = "neutral"
        self.settings = {
            "name": trial_driver or "",
            "wake_words": "",
            "seat": "",
            "temperature": "",
            "assist": True,
            "learn": False,
        }
        self.capture_timer = QTimer(self)
        self.capture_timer.timeout.connect(self.update_camera)
        self.voice_timer = QTimer(self)
        self.voice_timer.timeout.connect(self.check_preview)
        self._init_timer = QTimer(self)
        self._init_timer.setSingleShot(True)
        self._init_timer.timeout.connect(self._open_camera_and_start)
        self.setWindowTitle("Smart-DMS · 驾驶员注册与校准")
        self.setMinimumSize(720, 560)
        self.resize(860, 650)
        self.setStyleSheet(
            "QDialog {background:#f2f5f8;} "
            "#desktopPage {background:#ffffff; border:1px solid #e1e8ef; border-radius:16px;}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 18)
        self.panel = QFrame(self)
        self.panel.setObjectName("desktopPage")
        layout.addWidget(self.panel)
        self.content = QVBoxLayout(self.panel)
        self.content.setContentsMargins(28, 24, 28, 24)
        self.content.setSpacing(12)
        self._render_video_step()
        self._init_timer.start(30)

    def page(self, title: str, hint: str) -> None:
        self.capture_timer.stop()
        self.voice_timer.stop()
        if self.voice:
            self.voice.stop_voice()
        while self.content.count():
            item = self.content.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header_box = QFrame(self.panel)
        header_layout = QVBoxLayout(header_box)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(2)
        header_layout.addWidget(SubtitleLabel(title, header_box))
        caption = CaptionLabel(hint, header_box)
        caption.setWordWrap(True)
        header_layout.addWidget(caption)
        self.content.addWidget(header_box)

        body = QFrame(self.panel)
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 6, 0, 4)
        self.body.setSpacing(12)
        self.content.addWidget(body, 1)

        self.message = BodyLabel(self.panel)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color:#b34717;")
        self.content.addWidget(self.message)

        footer = QFrame(self.panel)
        self.footer = QHBoxLayout(footer)
        self.footer.setContentsMargins(0, 0, 0, 0)
        self.footer.setSpacing(10)
        self.footer.addStretch()
        self.content.addWidget(footer)

    def button(self, title: str, action, primary: bool = False):
        btn = (PrimaryPushButton if primary else PushButton)(title, self.panel)
        btn.clicked.connect(action)
        self.footer.addWidget(btn)
        return btn

    def is_parked(self) -> bool:
        if self.demo or self.vehicle is None:
            return True
        return read_vehicle(self.vehicle).parked is True

    # ── Step 1: 实时视频 + 自动倒计时 + 5 秒姿态校准 ──────────────────────

    def _render_video_step(self) -> None:
        if self.trial_driver:
            title = f"换驾测试 · 驾驶员 {self.trial_driver}"
            hint = "请单独正视镜头，检测到清晰正脸后自动倒计时并完成 5 秒校准。"
        elif self.calibrate_only:
            title = "重新校准驾驶姿态"
            hint = "请自然坐好并正视前方，检测到正脸后自动倒计时并开始 5 秒基线校准。"
        else:
            title = "第 1 步 / 共 2 步 · 人脸采集与姿态校准"
            hint = "请单独入镜并正视前方，检测到清晰正脸后将自动倒计时并开始 5 秒校准。"
        self.page(title, hint)
        self.preview = CameraPreview(self.panel)
        self.preview.set_guide(enabled=True, tone="idle", banner="正在打开摄像头…")
        self.body.addWidget(self.preview, 1)

        self.progress = ProgressBar(self.panel)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.body.addWidget(self.progress)

        self.button("取消", self.reject)
        if self.trial_driver == "B":
            self.button("只有一人 · 只测 A", lambda: self.finish("single"))
        self.retry_button = self.button("重新检测", self._resume_detecting)
        self.retry_button.hide()
        self.view_existing_button = self.button("查看已有档案", self._open_existing_profile, True)
        self.view_existing_button.hide()
        self.skip_button = None
        if not self.calibrate_only:
            self.skip_button = self.button("跳过校准，直接下一步", self._skip_calibration)
            self.skip_button.setEnabled(False)

    def _open_camera_and_start(self) -> None:
        self._init_timer.stop()
        if self.stage != "init":
            return
        if not self.is_parked():
            self.message.setText("请确认车辆已停稳后再进行注册或校准。")
            self.preview.set_guide(enabled=True, tone="warning", banner="请先停车")
            return
        try:
            paths = DriverPaths.from_config(self.params)
            db = paths.database
            if self.calibrate_only and not db.is_file():
                raise ValueError("还没有已注册的驾驶员档案，请先注册。")
            if self.demo:
                db = Path(self.resources.enter_context(TemporaryDirectory())) / "drivers.sqlite3"
            encoder = FaceEncoder(paths.models)
            self.camera = self.resources.enter_context(CameraCapture(self.params["camera"]))
            db.parent.mkdir(parents=True, exist_ok=True)
            self.enrollment = Enrollment(IdentityService(encoder, SQLiteIdentityRepository(db)))
            self.data = DriverData(self.enrollment.identity.repository, paths.memory, paths.reports)
            self.head = HeadTracker(self.params["head_tracker"], intrinsics=self.camera.intrinsics)
            self.eyes = EyeState(self.params["eye_tracker"]["eye_state"])
        except (OSError, RuntimeError, ImportError, ValueError, cv2.error, sqlite3.Error) as error:
            self.stop_head()
            self.resources.close()
            self.camera = self.enrollment = None
            self.message.setText(f"无法打开摄像头或初始化模型：{error}")
            self.preview.set_guide(enabled=False)
            self.preview.clear_preview("摄像头暂不可用")
            self.retry_button.setText("重试")
            self.retry_button.clicked.disconnect()
            self.retry_button.clicked.connect(self._restart_video_step)
            self.retry_button.show()
            return
        self.stage = "detecting"
        self._countdown_started = None
        self._last_probe_at = 0.0
        self._last_probe_status = "no_face"
        self._retry_after = 0.0
        self.message.setText("")
        self.preview.set_guide(enabled=True, tone="idle", banner="请正视前方，保持面部清晰")
        self.capture_timer.start(32)

    def _restart_video_step(self) -> None:
        self._init_timer.stop()
        self.stop_head()
        self.resources.close()
        self.camera = self.enrollment = self.frame = self.captured_frame = self.captured_face = None
        self.profile = self.data = None
        self.existing_profile_id = None
        self.stage = "init"
        self._render_video_step()
        self._init_timer.start(30)

    def _resume_detecting(self) -> None:
        if self.camera is None or self.enrollment is None:
            self._restart_video_step()
            return
        self.existing_profile_id = None
        self.enrollment.reset_calibration()
        self.enrollment.frame = self.enrollment.face = self.enrollment.reference = None
        self.captured_frame = self.captured_face = None
        self.stage = "detecting"
        self._countdown_started = None
        self._last_probe_at = 0.0
        self._last_probe_status = "no_face"
        self._retry_after = 0.0
        self.progress.setValue(0)
        self.message.setText("")
        self.retry_button.hide()
        self.view_existing_button.hide()
        if self.skip_button is not None:
            self.skip_button.setEnabled(False)
        self.preview.set_guide(enabled=True, tone="idle", banner="请正视前方，保持面部清晰")
        if not self.capture_timer.isActive():
            self.capture_timer.start(32)

    def _open_existing_profile(self) -> None:
        self.finish("existing")

    def stop_head(self) -> None:
        self.capture_timer.stop()
        if self.head is not None:
            self.head.close()
            self.head = None

    @staticmethod
    def _is_clear_frontal(head: dict, eyes: dict) -> tuple[bool, str]:
        if not head.get("detected"):
            return False, "未检测到人脸，请正视摄像头"
        if head.get("other_face_bboxes"):
            return False, "请仅保留一名驾驶员在画面中"
        angles = head.get("euler_angles") or {}
        if any(abs(angles.get(axis, 180)) > 26 for axis in ("pitch", "yaw", "roll")):
            return False, "请摆正头部，自然正视前方"
        if eyes.get("eye_occluded"):
            return False, "请勿遮挡眼部区域"
        if eyes.get("eyes_closed") is True:
            return False, "请自然睁眼并正视前方"
        return True, ""

    def update_camera(self) -> None:
        if not self.is_parked():
            self.reject()
            return
        try:
            packet = self.camera.read(timeout=0.015)
            if packet is None:
                if self.demo:
                    self.capture_timer.stop()
                    self.message.setText("演示录像已结束，可重试或跳过校准。")
                    self.retry_button.show()
                return
            _, timestamp, self.frame = packet
            self.preview.show_frame(self.frame)
            if self.stage in ("detecting", "countdown"):
                self._tick_auto_countdown(timestamp)
            elif self.stage == "calibrating":
                self._tick_calibration(timestamp)
        except (RuntimeError, OSError, cv2.error) as error:
            self.capture_timer.stop()
            self.message.setText(f"读取摄像头画面失败：{error}")
            self.preview.set_guide(enabled=True, tone="warning", banner="画面读取中断")
            self.retry_button.show()

    def _tick_auto_countdown(self, timestamp: float) -> None:
        now = time.monotonic()
        if now < self._retry_after:
            return
        head = self.head.run(self.frame, timestamp_ms=round(timestamp * 1000))
        eyes = self.eyes.measure(head["landmarks_2d"], None, timestamp)
        clear, reason = self._is_clear_frontal(head, eyes)
        if not clear:
            self.stage = "detecting"
            self._countdown_started = None
            self._last_probe_status = "no_face"
            if self.skip_button is not None:
                self.skip_button.setEnabled(False)
            self.preview.set_guide(enabled=True, tone="idle", countdown=None, banner=reason)
            return

        if now - self._last_probe_at >= PROBE_INTERVAL_SECONDS or self._last_probe_status != "ready":
            self._last_probe_at = now
            status, _, result = self.enrollment.inspect_frame(
                self.frame, existing=self.calibrate_only, expected_user_id=self.target_user_id,
            )
            self._last_probe_status = status
            if status == "existing" and result and result.profile is not None:
                self.stage = "duplicate"
                self._countdown_started = None
                existing_name = result.profile.name or "已注册驾驶员"
                self.existing_profile_id = result.profile.user_id
                self.message.setText(f"检测到已有档案「{existing_name}」，无需重复注册。")
                self.preview.set_guide(
                    enabled=True, tone="warning", countdown=None,
                    banner=f"已存在档案：{existing_name}",
                )
                self.retry_button.show()
                self.view_existing_button.setVisible(not self.trial_driver and not self.demo)
                if self.skip_button is not None:
                    self.skip_button.setEnabled(False)
                return
            if status == "wrong_driver":
                self._countdown_started = None
                self.preview.set_guide(enabled=True, tone="warning", banner="当前入镜者与所选档案不符，请本人正视镜头")
                return
            if status == "not_found":
                self._countdown_started = None
                self.preview.set_guide(enabled=True, tone="warning", banner="未匹配到已有档案，请本人正视镜头")
                return
            if status != "ready":
                self._countdown_started = None
                self.preview.set_guide(enabled=True, tone="idle", banner="正在确认人脸清晰度，请保持正视")
                return

        if self.skip_button is not None:
            self.skip_button.setEnabled(True)
        if self._countdown_started is None:
            self._countdown_started = now
            self.stage = "countdown"
        elapsed = now - self._countdown_started
        remaining = COUNTDOWN_SECONDS - elapsed
        if remaining > 0 and not self.demo:
            step = max(1, min(3, ceil(remaining / (COUNTDOWN_SECONDS / 3))))
            self.preview.set_guide(
                enabled=True, tone="countdown", countdown=step,
                banner=f"检测到清晰正脸 · {step} 秒后自动开始校准",
            )
            return

        # 倒计时结束，自动锁定人脸特征与照片并无缝进入 5 秒校准
        try:
            self.profile = self.enrollment.capture(
                self.frame, existing=self.calibrate_only, expected_user_id=self.target_user_id,
            )
        except ValueError as error:
            self._countdown_started = None
            self.stage = "detecting"
            self.message.setText(str(error))
            self.preview.set_guide(enabled=True, tone="warning", banner=str(error))
            self._retry_after = time.monotonic() + 1.0
            return

        self.captured_frame = self.frame.copy()
        self.captured_face = self.enrollment.face.copy() if self.enrollment.face is not None else None
        self.stage = "calibrating"
        self.message.setText("")
        self.progress.setValue(0)
        self.preview.set_guide(
            enabled=True, tone="calibrating", countdown=None,
            banner="正在校准驾驶姿态（5 秒），保持自然正视即可正常眨眼",
        )

    def _tick_calibration(self, timestamp: float) -> None:
        try:
            head = self.head.run(self.frame, timestamp_ms=round(timestamp * 1000))
            eyes = self.eyes.measure(head["landmarks_2d"], None, timestamp)
            progress = self.enrollment.observe(self.frame, timestamp, head, eyes)
        except (ValueError, RuntimeError, cv2.error) as error:
            self.message.setText(f"{error} 将重新检测正脸。")
            self.progress.setValue(0)
            self.preview.set_guide(enabled=True, tone="warning", banner="姿态变化较大，正在重新检测…")
            if self.enrollment.frame is None:
                self.stage = "detecting"
                self._countdown_started = None
                self._retry_after = time.monotonic() + 1.2
            else:
                self.enrollment.reset_calibration()
                self.stage = "countdown"
                self._countdown_started = time.monotonic()
            return

        percent = round(progress * 100)
        self.progress.setValue(percent)
        self.preview.set_guide(
            enabled=True, tone="calibrating", countdown=None,
            banner=f"姿态校准中 {percent}% · 保持正视，可正常眨眼" if percent else "请保持面部清晰，正视前方",
        )
        if progress >= 1.0:
            self.stop_head()
            if self.camera is not None:
                self.camera.stop()
            self.frame = None
            if self.calibrate_only:
                self.stage = "saving"
                self.save()
            else:
                self.stage = "preferences"
                self._show_preferences_step()

    def _skip_calibration(self) -> None:
        if self.enrollment is None or self.calibrate_only:
            return
        if self.enrollment.frame is None:
            if self.frame is None:
                self.message.setText("请先正视摄像头后再跳过校准。")
                return
            try:
                status, _, result = self.enrollment.inspect_frame(self.frame, existing=False)
                if status == "existing" and result and result.profile is not None:
                    existing_name = result.profile.name or "已注册驾驶员"
                    self.existing_profile_id = result.profile.user_id
                    self.stage = "duplicate"
                    self.message.setText(f"检测到已有档案「{existing_name}」，无需重复注册。")
                    self.retry_button.show()
                    self.view_existing_button.setVisible(not self.trial_driver and not self.demo)
                    return
                self.profile = self.enrollment.capture(self.frame, existing=False)
                self.captured_frame = self.frame.copy()
                self.captured_face = self.enrollment.face.copy() if self.enrollment.face is not None else None
            except ValueError as error:
                self.message.setText(str(error))
                return
        else:
            self.enrollment.reset_calibration()
        self.stop_head()
        if self.camera is not None:
            self.camera.stop()
        self.frame = None
        self.stage = "preferences"
        self._show_preferences_step()

    # ── Step 2: 个性化选项与一键确认 ──────────────────────────────────────

    def _show_preferences_step(self) -> None:
        if self.enrollment is None or self.enrollment.frame is None:
            return
        calibrated = self.enrollment.calibration.ear_base is not None
        self.page(
            "第 2 步 / 共 2 步 · 个性化设置",
            "姿态校准已完成，确认个人偏好后即可保存。" if calibrated else "已采集人脸特征（使用默认姿态参数），确认后即可保存。",
        )

        # 顶部：头像上传（独立） + 姓名 + 已拍注册照片缩略图
        identity_card = SimpleCardWidget(self.panel)
        id_row = QHBoxLayout(identity_card)
        id_row.setContentsMargins(18, 14, 18, 14)
        id_row.setSpacing(16)

        avatar_col = QVBoxLayout()
        avatar_col.setSpacing(6)
        avatar_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.avatar_preview = AvatarWidget(identity_card)
        self.avatar_preview.setRadius(32)
        self.avatar_preview.setBackgroundColor(QColor("#e1f2f3"), QColor("#e1f2f3"))
        avatar_col.addWidget(self.avatar_preview, 0, Qt.AlignmentFlag.AlignCenter)
        avatar_btns = QHBoxLayout()
        avatar_btns.setSpacing(6)
        self.upload_avatar_btn = PushButton("上传头像", identity_card)
        self.upload_avatar_btn.clicked.connect(self._choose_avatar)
        self.clear_avatar_btn = PushButton("清除", identity_card)
        self.clear_avatar_btn.clicked.connect(self._clear_avatar)
        avatar_btns.addWidget(self.upload_avatar_btn)
        avatar_btns.addWidget(self.clear_avatar_btn)
        avatar_col.addLayout(avatar_btns)
        id_row.addLayout(avatar_col)

        name_col = QVBoxLayout()
        name_col.setSpacing(6)
        name_col.addWidget(StrongBodyLabel("驾驶员姓名", identity_card))
        self.name = LineEdit(identity_card)
        self.name.setMaxLength(24)
        self.name.setPlaceholderText("选填，最多 24 个字符（例如：张三）")
        self.name.setText(self.settings["name"])
        self.name.textChanged.connect(self._refresh_avatar_preview)
        name_col.addWidget(self.name)
        name_col.addWidget(CaptionLabel("头像用于界面展示（支持自定义上传），与右侧注册照片相互独立。", identity_card))
        name_col.addStretch()
        id_row.addLayout(name_col, 1)

        photo_col = QVBoxLayout()
        photo_col.setSpacing(4)
        photo_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_thumb = QLabel(identity_card)
        self.photo_thumb.setFixedSize(76, 76)
        self.photo_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_thumb.setStyleSheet("background:#eef3f7; border:1px solid #d5e0ea; border-radius:10px;")
        if self.captured_frame is not None:
            portrait = crop_registration_photo(self.captured_frame, self.captured_face, size=152)
            self.photo_thumb.setPixmap(_bgr_to_pixmap(portrait).scaled(
                76, 76, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation,
            ))
        else:
            self.photo_thumb.setText("已采集")
        photo_col.addWidget(self.photo_thumb, 0, Qt.AlignmentFlag.AlignCenter)
        photo_cap = CaptionLabel("注册照片", identity_card)
        photo_cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        photo_col.addWidget(photo_cap)
        retake = PushButton("重拍", identity_card)
        retake.clicked.connect(self._retake)
        photo_col.addWidget(retake)
        id_row.addLayout(photo_col)
        self.body.addWidget(identity_card)
        self._refresh_avatar_preview()

        # 独立唤醒词
        wake_card = SimpleCardWidget(self.panel)
        wake_layout = QVBoxLayout(wake_card)
        wake_layout.setContentsMargins(18, 12, 18, 12)
        wake_layout.setSpacing(6)
        wake_layout.addWidget(StrongBodyLabel("独立唤醒词", wake_card))
        self.wake_input = LineEdit(wake_card)
        self.wake_input.setPlaceholderText("选填，2~16 个汉字，多个用逗号分隔（如：你好小安，小智同学）；留空使用系统默认")
        self.wake_input.setText(self.settings["wake_words"])
        self.wake_input.textChanged.connect(self._validate_wake_hint)
        wake_layout.addWidget(self.wake_input)
        self.wake_hint = CaptionLabel("留空将自动沿用系统默认唤醒词。", wake_card)
        self.wake_hint.setWordWrap(True)
        wake_layout.addWidget(self.wake_hint)
        self.body.addWidget(wake_card)
        self._validate_wake_hint()

        # 语音风格与偏好设置
        pref_card = SimpleCardWidget(self.panel)
        pref_layout = QVBoxLayout(pref_card)
        pref_layout.setContentsMargins(18, 14, 18, 14)
        pref_layout.setSpacing(10)

        style_header = QHBoxLayout()
        style_header.addWidget(StrongBodyLabel("语音播报风格", pref_card))
        style_header.addStretch()
        self.preview_btn = PushButton(Icon.VOLUME, "试听当前风格", pref_card)
        self.preview_btn.clicked.connect(lambda: self.play(self.style))
        style_header.addWidget(self.preview_btn)
        pref_layout.addLayout(style_header)

        style_row = QHBoxLayout()
        style_row.setSpacing(10)
        self.style_buttons = QButtonGroup(pref_card)
        for key, (title, _) in STYLES.items():
            btn = PushButton(title, pref_card)
            btn.setCheckable(True)
            btn.setChecked(key == self.style)
            self.style_buttons.addButton(btn)
            btn.clicked.connect(lambda checked, k=key: self.select_style(k))
            style_row.addWidget(btn, 1)
        pref_layout.addLayout(style_row)
        self.style_sample = CaptionLabel(STYLES[self.style][1], pref_card)
        pref_layout.addWidget(self.style_sample)

        toggles = QHBoxLayout()
        toggles.setSpacing(20)
        self.assist = CheckBox("风险解除后主动跟进说明", pref_card)
        self.assist.setChecked(self.settings["assist"])
        self.learn = CheckBox("稳定驾驶时自动学习基线", pref_card)
        self.learn.setChecked(self.settings["learn"])
        toggles.addWidget(self.assist)
        toggles.addWidget(self.learn)
        toggles.addStretch()
        pref_layout.addLayout(toggles)

        comfort = QHBoxLayout()
        comfort.setSpacing(10)
        comfort.addWidget(BodyLabel("座椅位置", pref_card))
        self.seat = LineEdit(pref_card)
        self.seat.setPlaceholderText("选填 0–100%")
        self.seat.setText(self.settings["seat"])
        comfort.addWidget(self.seat, 1)
        comfort.addSpacing(12)
        comfort.addWidget(BodyLabel("空调温度", pref_card))
        self.temperature = LineEdit(pref_card)
        self.temperature.setPlaceholderText("选填 16–30 °C")
        self.temperature.setText(self.settings["temperature"])
        comfort.addWidget(self.temperature, 1)
        pref_layout.addLayout(comfort)
        self.body.addWidget(pref_card)
        self.body.addStretch()

        self.button("取消", self.reject)
        self.button("确认并完成", self.save, True)

    def _choose_avatar(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择自定义头像", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not file_path:
            return
        self.avatar_source = Path(file_path)
        self._refresh_avatar_preview()

    def _clear_avatar(self) -> None:
        self.avatar_source = None
        self._refresh_avatar_preview()

    def _refresh_avatar_preview(self) -> None:
        if not hasattr(self, "avatar_preview"):
            return
        if self.avatar_source and self.avatar_source.is_file():
            pixmap = QPixmap(str(self.avatar_source))
            if not pixmap.isNull():
                self.avatar_preview.setImage(pixmap)
                self.avatar_preview.setRadius(32)
                self.clear_avatar_btn.setVisible(True)
                return
        self.avatar_preview.setImage(QImage())
        display = (self.name.text().strip() if hasattr(self, "name") else "") or "驾"
        self.avatar_preview.setText(display[0])
        self.clear_avatar_btn.setVisible(False)

    def _validate_wake_hint(self) -> None:
        raw = self.wake_input.text().strip()
        if not raw:
            self.wake_hint.setStyleSheet("")
            self.wake_hint.setText("留空将自动沿用系统默认唤醒词。")
            return
        try:
            words = validate_wake_words(raw, params=self.params)
        except ValueError as error:
            self.wake_hint.setStyleSheet("color:#b34717;")
            self.wake_hint.setText(str(error))
            return
        self.wake_hint.setStyleSheet("color:#116937;")
        self.wake_hint.setText("独立唤醒词可用：" + "、".join(words))

    def _retake(self) -> None:
        self.remember_settings()
        self._restart_video_step()

    def select_style(self, key: str) -> None:
        self.style = key
        self.style_buttons.buttons()[list(STYLES).index(key)].setChecked(True)
        if hasattr(self, "style_sample"):
            self.style_sample.setText(STYLES[key][1])

    def remember_settings(self) -> None:
        self.settings.update(
            name=self.name.text() if hasattr(self, "name") else self.settings["name"],
            wake_words=self.wake_input.text() if hasattr(self, "wake_input") else self.settings["wake_words"],
            seat=self.seat.text() if hasattr(self, "seat") else self.settings["seat"],
            temperature=self.temperature.text() if hasattr(self, "temperature") else self.settings["temperature"],
            assist=self.assist.isChecked() if hasattr(self, "assist") else self.settings["assist"],
            learn=self.learn.isChecked() if hasattr(self, "learn") else self.settings["learn"],
        )

    def play(self, key: str) -> None:
        if not self.is_parked():
            self.message.setText("请停车后再试听。")
            return
        self.select_style(key)
        if self.voice is None:
            self.voice = VoiceManager(self.params["interaction"])
            self.resources.callback(self.voice.close)
        self.voice.stop_voice()
        self.future = self.voice.play_llm_text(STYLES[key][1], tts=lambda text: reply_wav(text, tone=key))
        self.message.setText("正在试听语音风格…")
        self.voice_timer.start(80)

    def check_preview(self) -> None:
        if self.future.done():
            self.voice_timer.stop()
            failed = self.future.cancelled() or self.future.exception() or not self.future.result()
            self.message.setText("试听失败，请检查本机中文音色。" if failed else "")

    def save(self) -> None:
        if not self.is_parked():
            self.message.setText("请停车后再保存档案。")
            return
        written_files: list[Path] = []
        try:
            if self.calibrate_only:
                captured = getattr(self, "captured_frame", None)
                params = getattr(self, "params", None)
                if isinstance(captured, np.ndarray) and isinstance(params, dict):
                    paths = DriverPaths.from_config(params)
                    photo_name = f"{self.profile.user_id}.jpg"
                    photo_dest = paths.photo_path(self.profile.user_id, photo_name)
                    save_registration_photo(captured, photo_dest, getattr(self, "captured_face", None))
                    self.saved_profile = self.data.recalibrate(
                        self.profile, self.enrollment.calibration, photo=photo_name,
                    )
                else:
                    self.saved_profile = self.data.recalibrate(self.profile, self.enrollment.calibration)
                self.finish("monitor")
                return

            self.remember_settings()
            values = self.settings
            wake_words = validate_wake_words(values["wake_words"], params=self.params)
            seat = float(values["seat"]) if values["seat"].strip() else None
            temp = float(values["temperature"]) if values["temperature"].strip() else None
            paths = DriverPaths.from_config(self.params)
            user_id = uuid4().hex
            photo_name = None
            avatar_name = None
            if not self.demo and not self.trial_driver:
                if self.captured_frame is not None:
                    photo_name = f"{user_id}.jpg"
                    dest = paths.photo_path(user_id, photo_name)
                    save_registration_photo(self.captured_frame, dest, self.captured_face)
                    written_files.append(dest)
                if self.avatar_source is not None and self.avatar_source.is_file():
                    avatar_name = f"{user_id}.png"
                    dest = paths.avatar_path(user_id, avatar_name)
                    save_avatar_file(self.avatar_source, dest)
                    written_files.append(dest)

            profile = self.enrollment.save(
                values["name"], self.style, values["assist"], seat, temp,
                learn=values["learn"], user_id=user_id,
                wake_words=wake_words or None, photo=photo_name, avatar=avatar_name,
            )
            self.saved_profile = profile
        except ValueError as error:
            for path in written_files:
                remove_media_file(path)
            self.message.setText(
                str(error) if not str(error).startswith("could not convert") else "座椅位置和空调温度请填写数字。"
            )
            return
        except (OSError, sqlite3.Error) as error:
            for path in written_files:
                remove_media_file(path)
            self.message.setText(f"保存失败，请检查本地档案库：{error}")
            return

        self.finish("saved" if (self.demo or self.trial_driver) else "monitor")

    def finish(self, result: str) -> None:
        self.result_code = result
        self.accept()

    def done(self, result: int) -> None:
        self._init_timer.stop()
        self.stage = "closed"
        self.stop_head()
        self.voice_timer.stop()
        self.resources.close()
        self.frame = self.enrollment = None
        super().done(result)


def run_enrollment_session(params, vehicle=None, *, calibrate_only=False, manage_only=False,
                           trial_driver=None, target_user_id=None, parent=None):
    """Run simplified enrollment dialog and return (result_code, saved_profile, existing_profile_id)."""
    if (calibrate_only or manage_only or trial_driver) and isinstance(params["camera"]["source"], str):
        raise ValueError("现场校准和换驾需要摄像头。")
    application()
    view = EnrollmentView(
        params, vehicle, calibrate_only=calibrate_only, manage_only=manage_only,
        trial_driver=trial_driver, target_user_id=target_user_id, parent=parent,
    )
    view.exec()
    return view.result_code, view.saved_profile, view.existing_profile_id


def run_enrollment(params, vehicle=None, *, calibrate_only=False, manage_only=False,
                   trial_driver=None, target_user_id=None, parent=None):
    result, _, _ = run_enrollment_session(
        params, vehicle, calibrate_only=calibrate_only, manage_only=manage_only,
        trial_driver=trial_driver, target_user_id=target_user_id, parent=parent,
    )
    return result
