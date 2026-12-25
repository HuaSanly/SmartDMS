"""视频浮动工具栏、视频源选择与本地标注偏好。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from PyQt6.QtCore import QSettings, QSignalBlocker, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QBoxLayout, QFileDialog, QFrame, QHBoxLayout, QToolButton, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action, BodyLabel, CheckableMenu, CheckBox, ComboBox, FluentIcon, PrimaryDropDownPushButton,
    PrimaryPushButton, PushButton, RoundMenu, SpinBox, setCustomStyleSheet,
)

from ..debug_view import OverlayOptions
from .graphics import WHITE, icon_pixmap
from .video import CONTROL_HEIGHT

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
    resolutionChanged = pyqtSignal()

    def __init__(self, config: Mapping, parent):
        super().__init__(parent=parent)
        panel = QWidget()
        body = QVBoxLayout(panel)
        body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(12)
        row = QHBoxLayout()
        camera_label = BodyLabel("摄像头编号", panel)
        row.addWidget(camera_label)
        self.camera = SpinBox(panel)
        self.camera.setRange(0, 99)
        self.camera.setMinimumWidth(132)
        if isinstance(config.get("source"), int):
            self.camera.setValue(config["source"])
        row.addWidget(self.camera, 1)
        self.connect_button = PrimaryPushButton("打开", panel)
        row.addWidget(self.connect_button)
        body.addLayout(row)

        resolution_row = QHBoxLayout()
        resolution_label = BodyLabel("分辨率", panel)
        resolution_label.setFixedWidth(camera_label.sizeHint().width())
        resolution_row.addWidget(resolution_label)
        self.resolution = ComboBox(panel)
        size = (int(config.get("width", 1280)), int(config.get("height", 720)))
        for width, height in dict.fromkeys((size, (640, 480))):
            self.resolution.addItem(f"{width} × {height}", userData=(width, height))
        self.resolution.setCurrentIndex(0)
        self.resolution.currentIndexChanged.connect(lambda _: self.resolutionChanged.emit())
        resolution_row.addWidget(self.resolution, 1)
        body.addLayout(resolution_row)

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


class VideoTools(QFrame):
    """固定在画面右上角，展开工具时不占用视频布局空间。"""

    _BUTTON_HEIGHT = CONTROL_HEIGHT - 2  # 上下边框各 1 像素

    def __init__(self, config: Mapping, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("videoTools")
        self.setStyleSheet("""
            #videoTools {background:rgba(7,24,43,198);border:1px solid rgba(255,255,255,45);
                         border-radius:7px;}
            #videoTools > QToolButton {background:transparent;border:0;border-radius:6px;}
            #videoTools > QToolButton:hover {background:rgba(255,255,255,34);}
        """)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 0, 3, 0)
        self.row.setSpacing(2)
        self.source_button = PrimaryDropDownPushButton(FluentIcon.CAMERA, "视频源", self)
        self.layers = OverlayMenu(config, self)
        self.annotations = PrimaryDropDownPushButton("画面标注", self)
        self.annotations.setMenu(self.layers)
        style = """
            PrimaryDropDownPushButton {background:transparent;color:white;border:0;
                                       padding-top:0;padding-bottom:0;}
            PrimaryDropDownPushButton:hover {background:rgba(255,255,255,34);}
        """
        for button in (self.source_button, self.annotations):
            setCustomStyleSheet(button, style, style)
            button.setFixedHeight(self._BUTTON_HEIGHT)
        self.expand = self._button(FluentIcon.FULL_SCREEN, "放大画面 (F11)")
        self.more = self._button(FluentIcon.MORE, "视频源、画面标注和放大")
        self.more.setCheckable(True)
        for widget in (self.source_button, self.annotations, self.expand):
            self.row.addWidget(widget, 0, Qt.AlignmentFlag.AlignRight)
            widget.hide()
            self.more.toggled.connect(widget.setVisible)
        self.row.addWidget(self.more, 0, Qt.AlignmentFlag.AlignRight)

    def set_narrow(self, narrow: bool) -> None:
        """竖屏视频向下展开工具，避开左上角的帧率。"""
        self.row.setDirection(QBoxLayout.Direction.BottomToTop if narrow
                              else QBoxLayout.Direction.LeftToRight)

    def _button(self, icon: FluentIcon, title: str) -> QToolButton:
        button = QToolButton(self)
        button.setToolTip(title)
        button.setAccessibleName(title)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setIcon(QIcon(icon_pixmap(icon, WHITE)))
        button.setIconSize(QSize(18, 18))
        button.setFixedSize(34, self._BUTTON_HEIGHT)
        return button

    def set_expanded(self, expanded: bool) -> None:
        self.more.setChecked(False)
        self.more.setVisible(not expanded)
        self.expand.setVisible(expanded)
        icon = FluentIcon.BACK_TO_WINDOW if expanded else FluentIcon.FULL_SCREEN
        title = "返回监测页 (F11)" if expanded else "放大画面 (F11)"
        self.expand.setIcon(QIcon(icon_pixmap(icon, WHITE)))
        self.expand.setToolTip(title)
        self.expand.setAccessibleName(title)
