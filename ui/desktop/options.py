"""桌面视频标注偏好。共享配置提供初始值，用户偏好仅存到本机。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from PyQt6.QtCore import QSettings, QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action, BodyLabel, CheckableMenu, CheckBox, FluentIcon, PrimaryPushButton,
    PushButton, RoundMenu, SpinBox,
)

from ..debug_view import OverlayOptions

GROUPS = (
    ("人脸与头姿", (
        ("face", "主驾人脸框"),
        ("left_eye_roi", "左眼区域框"),
        ("right_eye_roi", "右眼区域框"),
        ("mouth_roi", "嘴部区域框"),
        ("landmarks", "人脸关键点"),
        ("axes", "头部三维坐标轴"),
        ("angles", "头姿角度"),
        ("translation", "空间位置 Tvec"),
    )),
    ("眼部与视线", (
        ("gaze_vectors", "双眼视线向量"),
        ("alignment", "视线与目标对准虚线"),
        ("eye_geometry", "左右眼 EAR 与 MAR"),
        ("eye_states", "左右眼睁闭状态"),
        ("temporal", "眨眼率与 PERCLOS"),
        ("gaze_angles", "视线俯仰角与偏航角"),
        ("gaze_status", "落点、置信度与失效原因"),
        ("eye_in_head", "头眼分离角"),
    )),
    ("目标、行为与性能", (
        ("other_faces", "其他乘员人脸框"),
        ("upper_body", "上半身区域框"),
        ("objects", "物体框与置信度"),
        ("hands", "手部检测框"),
        ("behaviors", "异常行为框、得分与时长"),
        ("driver", "主驾锁定、ID 与目标数量"),
        ("events", "行为列表与持续时间"),
        ("runtime", "运行阶段与耗时"),
    )),
)
SIMPLE = {"face", "landmarks", "gaze_vectors", "behaviors", "alignment"}


class OverlayMenu(CheckableMenu):
    """监测工具栏的标注菜单，勾选状态直接生成 DebugView 的绘制选项。"""

    changed = pyqtSignal()

    def __init__(self, config: Mapping, parent):
        super().__init__(parent=parent)
        self.store = QSettings("Smart-DMS", "Desktop")
        self.store.beginGroup("overlays")
        self.defaults = {key: key in SIMPLE for key in asdict(OverlayOptions())}
        self.defaults.update({k: v for k, v in config.items()
                              if k in self.defaults and isinstance(v, bool)})
        self.default_enabled = config.get("enabled", True)
        self.master = Action("显示标注", self)
        self.master.setCheckable(True)
        self.master.setChecked(self.store.value("enabled", self.default_enabled, type=bool))
        self.master.toggled.connect(self._toggle)
        self.addAction(self.master)
        self.addSeparator()

        self.actions = {}
        for title, fields in GROUPS:
            group = CheckableMenu(title, self)
            for key, label in fields:
                action = Action(label, group)
                action.setCheckable(True)
                action.setChecked(self.store.value(key, self.defaults[key], type=bool))
                action.triggered.connect(lambda value, k=key: self._select(k, value))
                group.addAction(action)
                self.actions[key] = action
            self.addMenu(group)
        self.addSeparator()
        for title, mode in (("仅关键标注", "simple"), ("全部显示", "all"), ("恢复默认", "default")):
            action = Action(title, self)
            action.triggered.connect(lambda _, m=mode: self.preset(m))
            self.addAction(action)

    def _select(self, key, enabled):
        self.store.setValue(key, enabled)
        if self.master.isChecked():
            self.changed.emit()
        else:
            self.master.setChecked(True)

    def _toggle(self, value):
        self.store.setValue("enabled", value)
        self.changed.emit()

    def options(self) -> OverlayOptions | None:
        if not self.master.isChecked():
            return None
        return OverlayOptions(**{k: action.isChecked() for k, action in self.actions.items()})

    def preset(self, name: str):
        if name == "default":
            self.store.remove("")
        for key, action in self.actions.items():
            checked = self.defaults[key] if name == "default" else name == "all" or key in SIMPLE
            action.setChecked(checked)
            if name != "default":
                self.store.setValue(key, checked)
        with QSignalBlocker(self.master):
            self.master.setChecked(self.default_enabled if name == "default" else True)
        if name != "default":
            self.store.setValue("enabled", True)
        self.changed.emit()


class SourceMenu(RoundMenu):
    """使用采集模块的设备编号，打开菜单时不占用摄像头。"""

    requested = pyqtSignal(object)

    def __init__(self, config: Mapping, parent):
        super().__init__(parent=parent)
        panel = QWidget()
        body = QVBoxLayout(panel)
        body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(12)
        row = QHBoxLayout()
        row.addWidget(BodyLabel("摄像头编号", panel))
        self.camera = SpinBox(panel)
        self.camera.setRange(0, 99)
        self.camera.setMinimumWidth(132)
        if isinstance(config.get("source"), int):
            self.camera.setValue(config["source"])
        row.addWidget(self.camera, 1)
        self.connect_button = PrimaryPushButton("打开", panel)
        row.addWidget(self.connect_button)
        body.addLayout(row)
        self.video_button = PushButton(FluentIcon.VIDEO, "选择本地视频…", panel)
        body.addWidget(self.video_button)
        self.mirror = CheckBox("水平镜像（下次打开时生效）", panel)
        self.mirror.setChecked(config.get("flip", False))
        body.addWidget(self.mirror)
        # 菜单项两侧还会保留图标和选中标记的空间。
        panel.resize(panel.sizeHint().width() + 42, panel.sizeHint().height())
        self.addWidget(panel, selectable=False)
        self.connect_button.clicked.connect(self._camera)
        self.video_button.clicked.connect(self._browse)

    def _camera(self):
        self.close()
        self.requested.emit(self.camera.value())

    def _browse(self):
        self.close()
        path, _ = QFileDialog.getOpenFileName(
            self.parentWidget(), "打开视频", "", "视频 (*.mp4 *.avi *.mkv *.mov *.wmv)"
        )
        if path:
            self.requested.emit(path)
