"""Local PyQt6 driver setup. Camera access starts only after individual consent."""
from contextlib import ExitStack
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CheckBox, LineEdit, PrimaryPushButton, ProgressBar, PushButton,
    SubtitleLabel, Theme, setTheme, setThemeColor,
)

from camera import CameraCapture
from identity import FaceEncoder, IdentityService, SQLiteIdentityRepository
from identity.enrollment import Enrollment, STYLES
from identity.paths import DriverPaths
from interaction import VoiceManager
from interaction.reply_speech import reply_wav
from interaction.vehicle import read_vehicle
from perception.eye_tracker.inference.eye_state import EyeState
from perception.head_tracker import HeadTracker
from personalization.driver_data import DriverData


def application():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        setTheme(Theme.LIGHT)
        setThemeColor("#008c91")
    return app


class CameraPreview(QLabel):
    """Copy the frame before the camera reuses its buffer and preserve the aspect ratio."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(420, 235)
        self.setStyleSheet("background:#0b1b30; color:white; border-radius:12px;")

    def show_frame(self, frame):
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        self.setPixmap(QPixmap.fromImage(image.copy()).scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class EnrollmentView(QDialog):
    def __init__(self, params, vehicle=None, *, calibrate_only=False, manage_only=False,
                 trial_driver=None, parent=None):
        super().__init__(parent)
        self.params, self.vehicle = params, vehicle
        self.demo = isinstance(params["camera"]["source"], str)
        self.calibrate_only = calibrate_only
        self.manage_only = manage_only
        self.trial_driver = trial_driver
        self.resources = ExitStack()
        self.camera = self.head = self.voice = self.enrollment = None
        self.profile = self.data = self.frame = self.result_code = None
        self.managing = False
        self.parking_confirmed = False
        self.style = "neutral"
        self.settings = {"name": "", "seat": "", "temperature": "", "assist": True, "learn": False}
        self.capture_timer = QTimer(self)
        self.capture_timer.timeout.connect(self.update_camera)
        self.voice_timer = QTimer(self)
        self.voice_timer.timeout.connect(self.check_preview)
        self.setWindowTitle("SmartDMS · 驾驶员档案")
        self.setMinimumSize(760, 580)
        self.resize(940, 690)
        self.setStyleSheet("QDialog {background:#edf4fa;} #desktopPage {background:#fcfdff;"
                           "border:1px solid #dbe5ef; border-radius:16px;}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        self.panel = QFrame(self)
        self.panel.setObjectName("desktopPage")
        layout.addWidget(self.panel)
        self.content = QVBoxLayout(self.panel)
        self.content.setContentsMargins(30, 26, 30, 26)
        self.content.setSpacing(12)
        self.welcome()

    def page(self, title, hint):
        self.capture_timer.stop()
        self.voice_timer.stop()
        if self.voice:
            self.voice.stop_voice()
        while self.content.count():
            widget = self.content.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.content.addWidget(SubtitleLabel(title, self.panel))
        self.content.addWidget(CaptionLabel(hint, self.panel))
        body = QFrame(self.panel)
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 8, 0, 8)
        self.body.setSpacing(12)
        self.content.addWidget(body, 1)
        self.message = BodyLabel(self.panel)
        self.message.setWordWrap(True)
        self.message.setStyleSheet("color:#a64816;")
        self.content.addWidget(self.message)
        footer = QFrame(self.panel)
        self.footer = QHBoxLayout(footer)
        self.footer.setContentsMargins(0, 0, 0, 0)
        self.footer.addStretch()
        self.content.addWidget(footer)

    def button(self, title, action, primary=False):
        button = (PrimaryPushButton if primary else PushButton)(title, self.panel)
        button.clicked.connect(action)
        self.footer.addWidget(button)
        return button

    def field(self, layout, label, value, hint):
        layout.addWidget(BodyLabel(label, self.panel))
        edit = LineEdit(self.panel)
        edit.setPlaceholderText(hint)
        edit.setText(value)
        layout.addWidget(edit, 1)
        return edit

    def welcome(self):
        self.parking_confirmed = False
        if self.trial_driver:
            title = f"换驾测试 · 驾驶员 {self.trial_driver}"
            hint = "请单独入镜。临时档案将在测试结束时清除。"
            self.settings["name"] = self.trial_driver
        elif self.calibrate_only:
            title, hint = "校准驾驶姿态", "确认已有档案 · 姿态校准 · 开始监测"
        elif self.manage_only:
            title, hint = "管理我的档案", "请通过人脸确认身份后修改偏好、校准或删除档案。"
        else:
            title, hint = "创建个人档案", "身份确认 · 姿态校准 · 语音与偏好"
        self.page(title, hint)
        if not self.calibrate_only and not self.manage_only and not self.trial_driver:
            row = QHBoxLayout()
            self.name = self.field(row, "昵称", self.settings["name"], "选填，最多 24 个字符")
            self.name.setMaxLength(24)
            self.body.addLayout(row)
        self.body.addWidget(BodyLabel("在本机识别驾驶员，加载个人设置和驾驶记录。", self.panel))
        self.body.addWidget(BodyLabel("注册照片和视频不会保存。人脸特征和记录仅保存在本机。", self.panel))
        if self.demo or self.trial_driver:
            self.body.addWidget(CaptionLabel("本次测试结束后自动清除临时档案。", self.panel))
        self.parked = CheckBox("车辆已停稳或正在室内模拟", self.panel)
        if not self.demo and self.vehicle is None:
            self.parked.toggled.connect(self.set_parking_confirmation)
            self.body.addWidget(self.parked)
        self.consent = CheckBox("我同意本次本地人脸识别和档案保存", self.panel)
        self.body.addWidget(self.consent)
        self.body.addStretch()
        self.button("取消", self.reject)
        if self.trial_driver == "B":
            self.button("只有一人 · 只测 A", lambda: self.finish("single"))
        if not self.calibrate_only and not self.manage_only and not self.trial_driver:
            self.button("访客模式" if self.demo else "访客模式 · 开始监测", lambda: self.finish("guest"))
            if not self.demo:
                self.button("管理我的档案", self.manage)
        existing = self.manage_only or self.calibrate_only
        self.button("确认身份" if existing else "开始拍摄", self.manage if existing else self.open_camera, True)

    def set_parking_confirmation(self, checked):
        self.parking_confirmed = checked

    def is_parked(self):
        if self.demo:
            return True
        if self.vehicle is not None:
            return read_vehicle(self.vehicle).parked is True
        return self.parking_confirmed

    def manage(self):
        self.managing = True
        self.open_camera()

    def open_camera(self):
        if not self.is_parked() or not self.consent.isChecked():
            self.message.setText("请确认车辆已停稳，并同意本地识别后再开始。")
            self.managing = False
            return
        if not self.calibrate_only and not self.manage_only and not self.trial_driver:
            self.settings["name"] = self.name.text()
        try:
            paths = DriverPaths.from_config(self.params)
            db = paths.database
            if self.managing and not db.is_file():
                raise ValueError("还没有驾驶员档案，请先注册。")
            if self.demo:
                db = Path(self.resources.enter_context(TemporaryDirectory())) / "drivers.sqlite3"
            encoder = FaceEncoder(paths.models)
            self.camera = self.resources.enter_context(CameraCapture(self.params["camera"]))
            db.parent.mkdir(parents=True, exist_ok=True)
            self.enrollment = Enrollment(IdentityService(encoder, SQLiteIdentityRepository(db)))
            self.data = DriverData(self.enrollment.identity.repository, paths.memory, paths.reports)
        except (OSError, RuntimeError, ValueError, cv2.error, sqlite3.Error) as error:
            self.message.setText(f"无法开始拍摄。{error}")
            self.resources.close()
            self.managing = False
            return
        self.page("确认驾驶员身份" if self.managing else "拍摄驾驶员照片", "请单独入镜，正视前方。")
        self.preview = CameraPreview(self.panel)
        self.body.addWidget(self.preview, 1)
        self.button("取消", self.reject)
        self.capture_button = self.button("确认照片", self.capture, True)
        self.capture_button.setEnabled(False)
        self.capture_timer.start(32)

    def update_camera(self):
        if not self.is_parked():
            self.reject()
            return
        try:
            packet = self.camera.read(timeout=.015)
            if packet is None:
                if self.demo:
                    self.capture_timer.stop()
                    self.message.setText("录像已结束，请重新开始或跳过校准。")
                    self.button("重新开始", self.restart)
                return
            _, timestamp, self.frame = packet
            self.preview.show_frame(self.frame)
            if self.head is not None:
                self.calibrate(timestamp)
            else:
                self.capture_button.setEnabled(True)
                if self.demo:
                    self.capture_timer.stop()
        except (RuntimeError, OSError, cv2.error) as error:
            self.capture_timer.stop()
            self.message.setText(f"读取画面失败。{error}")
            self.button("重新开始", self.restart)

    def capture(self):
        if self.frame is None or not self.is_parked():
            return
        try:
            self.profile = self.enrollment.capture(self.frame, existing=self.managing)
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.frame = None
        if self.calibrate_only or not self.profile:
            self.calibration_page()
            return
        p = self.profile
        self.style = p.voice_style or "neutral"
        self.settings.update(name=p.name or "", assist=p.extra_params.get("post_alert_assist", True),
                             learn=p.extra_params.get("learn_baseline", False),
                             seat="" if p.seat_position_pct is None else f"{p.seat_position_pct:g}",
                             temperature="" if p.cabin_temperature_c is None else f"{p.cabin_temperature_c:g}")
        self.preferences()

    def calibration_page(self):
        self.page("校准驾驶姿态", "自然坐好，正视前方约 5 秒。可以正常眨眼。")
        self.preview = CameraPreview(self.panel)
        self.preview.setText("准备好后开始校准")
        self.body.addWidget(self.preview, 1)
        self.progress = ProgressBar(self.panel)
        self.body.addWidget(self.progress)
        self.button("取消", self.reject)
        if self.calibrate_only:
            self.button("沿用已有设置 · 开始监测", lambda: self.finish("monitor"))
        else:
            self.button("跳过校准", self.preferences)
        self.calibrate_button = self.button("开始校准", self.start_calibration, True)

    def start_calibration(self):
        if not self.is_parked():
            self.message.setText("请停车后再校准。")
            return
        self.enrollment.reset_calibration()
        self.progress.setValue(0)
        try:
            if not self.camera.is_running:
                self.camera = self.resources.enter_context(CameraCapture(self.params["camera"]))
            self.head = HeadTracker(self.params["head_tracker"], intrinsics=self.camera.intrinsics)
            self.eyes = EyeState(self.params["eye_tracker"]["eye_state"])
        except (OSError, RuntimeError, ImportError, ValueError) as error:
            self.stop_head()
            self.message.setText(f"校准暂不可用。{error} 可以跳过。")
            return
        self.calibrate_button.setEnabled(False)
        self.capture_timer.start(32)

    def stop_head(self):
        self.capture_timer.stop()
        if self.head is not None:
            self.head.close()
            self.head = None

    def calibrate(self, timestamp):
        try:
            head = self.head.run(self.frame, timestamp_ms=round(timestamp * 1000))
            eyes = self.eyes.measure(head["landmarks_2d"], None, timestamp)
            progress = self.enrollment.observe(self.frame, timestamp, head, eyes)
        except (ValueError, RuntimeError, cv2.error) as error:
            self.stop_head()
            self.message.setText(str(error))
            if self.enrollment.frame is None:
                self.button("重新拍摄", self.restart)
            else:
                self.calibrate_button.setEnabled(True)
            return
        self.progress.setValue(round(progress * 100))
        self.message.setText("" if progress else "请保持面部清晰，正视前方。")
        if progress == 1:
            if not self.calibrate_only:
                self.preferences()
                return
            self.stop_head()
            self.camera.stop()
            self.frame = None
            self.page("校准完成", "确认保存后将替换你的旧基线。")
            self.body.addWidget(BodyLabel(self.profile.name or "驾驶员", self.panel))
            self.body.addStretch()
            self.button("取消", self.reject)
            self.button("重新校准", self.calibration_page)
            self.button("保存校准并开始监测", self.save, True)

    def restart(self):
        self.stop_head()
        self.resources.close()
        self.frame = self.enrollment = self.camera = self.voice = None
        self.profile = self.data = None
        self.managing = False
        self.welcome()

    def preferences(self):
        if self.enrollment.frame is None:
            return
        self.stop_head()
        self.camera.stop()
        self.frame = None
        calibrated = self.enrollment.calibration.ear_base or (self.profile and self.profile.calibration.ear_base)
        self.page("管理我的档案" if self.profile else "驾驶偏好",
                  "姿态校准已完成" if calibrated else "使用默认姿态参数")
        if self.profile:
            row = QHBoxLayout()
            self.name = self.field(row, "昵称", self.settings["name"], "选填，最多 24 个字符")
            self.name.setMaxLength(24)
            self.body.addLayout(row)
        self.style_buttons = QButtonGroup(self.body.parentWidget())
        for key, (title, text) in STYLES.items():
            row = QHBoxLayout()
            select = PushButton(title, self.panel)
            select.setCheckable(True)
            select.setChecked(key == self.style)
            self.style_buttons.addButton(select)
            select.clicked.connect(lambda checked, k=key: self.select_style(k))
            row.addWidget(select)
            row.addWidget(CaptionLabel(text, self.panel), 1)
            listen = PushButton("试听", self.panel)
            listen.clicked.connect(lambda checked, k=key: self.play(k))
            row.addWidget(listen)
            self.body.addLayout(row)
        self.assist = CheckBox("风险解除后主动提供辅助说明", self.panel)
        self.assist.setChecked(self.settings["assist"])
        self.learn = CheckBox("允许在稳定驾驶时更新个人基线和眨眼频率", self.panel)
        self.learn.setChecked(self.settings["learn"])
        self.body.addWidget(self.assist)
        self.body.addWidget(self.learn)
        comfort = QHBoxLayout()
        self.seat = self.field(comfort, "座椅位置", self.settings["seat"], "选填 0–100%")
        self.temperature = self.field(comfort, "空调温度", self.settings["temperature"], "选填 16–30 °C")
        self.body.addLayout(comfort)
        self.body.addStretch()
        self.button("取消", self.reject)
        if self.profile:
            self.button("删除档案", self.confirm_delete)
            self.button("重新校准", self.recalibrate)
        self.button("保存修改" if self.profile else "保存档案", self.save, True)

    def select_style(self, key):
        self.style = key
        self.style_buttons.buttons()[list(STYLES).index(key)].setChecked(True)

    def remember_settings(self):
        self.settings.update(name=self.name.text() if self.profile else self.settings["name"],
                             seat=self.seat.text(), temperature=self.temperature.text(),
                             assist=self.assist.isChecked(), learn=self.learn.isChecked())

    def recalibrate(self):
        self.remember_settings()
        self.calibration_page()

    def play(self, key):
        if not self.is_parked():
            self.message.setText("请停车后再试听。")
            return
        self.select_style(key)
        if self.voice is None:
            self.voice = VoiceManager(self.params["interaction"])
            self.resources.callback(self.voice.close)
        self.voice.stop_voice()
        self.future = self.voice.play_llm_text(STYLES[key][1], tts=lambda text: reply_wav(text, tone=key))
        self.message.setText("正在准备试听…")
        self.voice_timer.start(80)

    def check_preview(self):
        if self.future.done():
            self.voice_timer.stop()
            failed = self.future.cancelled() or self.future.exception() or not self.future.result()
            self.message.setText("试听失败，请检查本机中文音色。" if failed else "")

    def save(self):
        if not self.is_parked():
            self.message.setText("请停车后再保存档案。")
            return
        try:
            if self.calibrate_only:
                self.data.recalibrate(self.profile, self.enrollment.calibration)
                self.finish("monitor")
                return
            self.remember_settings()
            values = self.settings
            seat = float(values["seat"]) if values["seat"].strip() else None
            temp = float(values["temperature"]) if values["temperature"].strip() else None
            if self.profile:
                calibration = self.enrollment.calibration if self.enrollment.calibration.ear_base else None
                profile = self.data.save(self.profile, values["name"], self.style, values["assist"], seat,
                                         temp, calibration, learn=values["learn"])
            else:
                profile = self.enrollment.save(values["name"], self.style, values["assist"], seat, temp,
                                               learn=values["learn"])
        except ValueError as error:
            self.message.setText(str(error) if not str(error).startswith("could not convert") else "座椅和温度请填写数字。")
            return
        except (OSError, sqlite3.Error) as error:
            self.message.setText(f"保存失败，请检查本地档案库。{error}")
            return
        self.page("档案已保存", "退出时会清除临时档案。" if self.demo or self.trial_driver else "下次识别到你时会自动加载档案。")
        self.body.addWidget(SubtitleLabel(profile.name or "驾驶员", self.panel))
        self.body.addWidget(BodyLabel(f"播报风格    {STYLES.get(profile.voice_style, ('默认',))[0]}", self.panel))
        self.body.addWidget(BodyLabel("已校准驾驶姿态" if profile.calibration.ear_base else "使用默认姿态参数", self.panel))
        self.body.addStretch()
        self.button("完成", lambda: self.finish("saved"), self.demo or bool(self.trial_driver))
        if not self.demo and not self.trial_driver:
            self.button("开始监测", lambda: self.finish("monitor"), True)

    def confirm_delete(self):
        self.remember_settings()
        self.page("删除个人档案", self.profile.name or "当前驾驶员")
        self.body.addWidget(BodyLabel("将删除你的本地人脸模板、设置、个人基线和驾驶记录。", self.panel))
        self.body.addWidget(CaptionLabel("共享行程会保留其他驾驶员的事件，移除混合统计和无法归属的旧问答。", self.panel))
        self.body.addWidget(BodyLabel("此操作无法撤销。", self.panel))
        self.body.addStretch()
        self.button("确认删除", self.delete)
        self.button("返回", self.preferences, True)

    def delete(self):
        if not self.is_parked():
            self.message.setText("请停车后再操作。")
            return
        try:
            self.data.delete(self.profile.user_id)
        except (ValueError, OSError, sqlite3.Error, KeyError) as error:
            self.message.setText(f"删除失败。{error}")
            return
        self.page("个人档案已删除", "已清除该驾驶员在本机的档案和关联记录。")
        self.body.addStretch()
        self.button("完成", self.reject, True)

    def finish(self, result):
        self.result_code = result
        self.accept()

    def done(self, result):
        self.stop_head()
        self.voice_timer.stop()
        self.resources.close()
        self.frame = self.enrollment = None
        super().done(result)


def run_enrollment(params, vehicle=None, *, calibrate_only=False, manage_only=False, trial_driver=None, parent=None):
    if (calibrate_only or manage_only or trial_driver) and isinstance(params["camera"]["source"], str):
        raise ValueError("现场校准和换驾需要摄像头。")
    app = application()
    view = EnrollmentView(params, vehicle, calibrate_only=calibrate_only, manage_only=manage_only,
                          trial_driver=trial_driver, parent=parent)
    view.exec()
    return view.result_code
