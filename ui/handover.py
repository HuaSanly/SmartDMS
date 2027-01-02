"""Temporary local handover test. The monitor owns the camera and pipeline in one thread."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import QDialog, QVBoxLayout
from qfluentwidgets import BodyLabel, CaptionLabel, PrimaryPushButton, SubtitleLabel

from camera import CameraCapture
from identity.enrollment import STYLES
from pipeline import SmartDMSPipeline
from .enrollment import CameraPreview, application, run_enrollment


class MonitorThread(QThread):
    failed = pyqtSignal(str)

    def __init__(self, params, vehicle, parent):
        super().__init__(parent)
        self.params, self.vehicle = params, vehicle
        self.lock = Lock()
        self.latest = None

    def take(self):
        with self.lock:
            packet, self.latest = self.latest, None
            return packet

    def run(self):
        try:
            with CameraCapture(self.params["camera"]) as camera, SmartDMSPipeline(
                    self.params, intrinsics=camera.intrinsics, vehicle=self.vehicle) as pipeline:
                while not self.isInterruptionRequested():
                    packet = camera.read(timeout=1)
                    if packet is None:
                        raise RuntimeError("摄像头未返回画面。")
                    frame_id, timestamp, frame = packet
                    state = pipeline.process_frame(frame, frame_id, timestamp)
                    profile = state["profile"]
                    owner = profile["user_id"] if profile else None
                    if pipeline.driver_session.memory.snapshot.session.user_id != owner:
                        raise RuntimeError("驾驶员档案与行程归属不一致。")
                    with self.lock:
                        self.latest = frame, state
        except Exception as error:
            self.failed.emit(str(error))


class HandoverView(QDialog):
    def __init__(self, params, vehicle, *, single=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SmartDMS · 换驾测试")
        self.resize(940, 680)
        self.setStyleSheet("QDialog {background:#fcfdff;}")
        self.expected = ["A", "离座", "A"] if single else ["A", "B", "A"]
        self.steps = []
        self.previous = None
        self.failed = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 26, 30, 26)
        layout.setSpacing(12)
        layout.addWidget(SubtitleLabel("驾驶员识别与换驾", self))
        layout.addWidget(CaptionLabel("请依次单独入镜，等待识别确认后再换人。目标  " + " → ".join(self.expected), self))
        self.preview = CameraPreview(self)
        self.preview.setText("正在启动监测")
        layout.addWidget(self.preview, 1)
        self.status = SubtitleLabel("等待识别", self)
        self.detail = BodyLabel(self)
        self.progress = CaptionLabel(self)
        for item in (self.status, self.detail, self.progress):
            layout.addWidget(item)
        end = PrimaryPushButton("结束并清除临时档案", self)
        end.clicked.connect(self.reject)
        layout.addWidget(end)
        self.worker = MonitorThread(params, vehicle, self)
        self.worker.failed.connect(self.show_error)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def start(self):
        self.worker.start()
        self.timer.start(33)

    def refresh(self):
        packet = self.worker.take()
        if packet is None:
            return
        frame, state = packet
        self.preview.show_frame(frame)
        profile = state["profile"]
        if profile:
            label = profile["name"]
            self.status.setText(f"驾驶员 {label}")
            calibration = "已加载个人校准" if profile.get("ear_base") is not None else "默认姿态参数"
            style = STYLES.get(profile.get("voice_style"), ("默认",))[0]
            self.detail.setText(f"{calibration}    ·    {style}")
        else:
            label = "离座" if state["phase"] == "no_driver" else "待确认"
            self.status.setText(label)
            self.detail.setText("当前未加载个人参数")
        if label != self.previous:
            self.previous = label
            if label == self.expected[len(self.steps)]:
                self.steps.append(label)
                self.progress.setText("已确认  " + " → ".join(self.steps))
        if self.steps == self.expected:
            self.timer.stop()
            self.worker.requestInterruption()
            self.progress.setText("已完成  " + " → ".join(self.steps) + "    ·    即将清除临时档案")
            QTimer.singleShot(2500, self.accept)

    def show_error(self, error):
        self.timer.stop()
        self.failed = True
        self.status.setText("监测中断")
        self.detail.setText(error)

    def done(self, result):
        self.timer.stop()
        self.worker.requestInterruption()
        self.worker.wait()
        self.worker.take()
        self.preview.clear()
        super().done(result)


def run_handover(params, vehicle=None, *, parent=None):
    app = application()
    with TemporaryDirectory(prefix="smartdms-handover-") as directory:
        root = Path(directory)
        config = {**params, "identity": {**params["identity"], "enabled": True, "lock_lost_timeout_sec": 0,
                                          "database_path": str(root / "drivers.sqlite3")},
                  "storage": {"enabled": True, "report_dir": str(root / "reports")},
                  "behavior_tracker": {"enabled": False},
                  "eye_tracker": {**params["eye_tracker"], "gaze_enabled": False},
                  "interaction": {"enabled": False}}
        if run_enrollment(config, vehicle, trial_driver="A", parent=parent) != "saved":
            return 0
        second = run_enrollment(config, vehicle, trial_driver="B", parent=parent)
        if second not in ("saved", "single"):
            return 0
        view = HandoverView(config, vehicle, single=second == "single", parent=parent)
        view.start()
        view.exec()
        return int(view.failed)
