"""视频浮动工具栏、视频源选择与本地标注偏好。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict

from PyQt6.QtCore import (
    QEasingCurve, QPropertyAnimation, QSettings, QSignalBlocker, QSize, Qt, pyqtSignal,
)
from PyQt6.QtWidgets import (
    QBoxLayout, QFileDialog, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QSizePolicy,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    Action, BodyLabel, CheckableMenu, CheckBox, ComboBox, FluentIcon, Flyout, FlyoutAnimationType,
    FlyoutViewBase, HorizontalSeparator, PrimaryPushButton, PushButton, SpinBox, StrongBodyLabel,
    Theme, ToolTipPosition, TransparentDropDownPushButton, TransparentToolButton, setCustomStyleSheet,
)

from ..debug_view import OverlayOptions
from .theme import attach_tooltip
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


class SourceFlyoutView(FlyoutViewBase):
    """使用采集模块的设备编号，打开菜单时不占用摄像头。"""

    requested = pyqtSignal(object)
    resolutionChanged = pyqtSignal()

    def __init__(self, config: Mapping, parent):
        super().__init__(parent=parent)
        self.target = parent
        self.flyout = None
        self.hide()
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(12)
        body.addWidget(StrongBodyLabel("视频源设置", self))
        row = QHBoxLayout()
        camera_label = BodyLabel("摄像头编号", self)
        row.addWidget(camera_label)
        self.camera = SpinBox(self)
        self.camera.setRange(0, 99)
        self.camera.setMinimumWidth(132)
        if isinstance(config.get("source"), int):
            self.camera.setValue(config["source"])
        row.addWidget(self.camera, 1)
        self.connect_button = PrimaryPushButton("打开", self)
        row.addWidget(self.connect_button)
        body.addLayout(row)

        resolution_row = QHBoxLayout()
        resolution_label = BodyLabel("分辨率", self)
        resolution_label.setFixedWidth(camera_label.sizeHint().width())
        resolution_row.addWidget(resolution_label)
        self.resolution = ComboBox(self)
        size = (int(config.get("width", 1280)), int(config.get("height", 720)))
        for width, height in dict.fromkeys((size, (640, 480))):
            self.resolution.addItem(f"{width} × {height}", userData=(width, height))
        self.resolution.setCurrentIndex(0)
        self.resolution.currentIndexChanged.connect(lambda _: self.resolutionChanged.emit())
        resolution_row.addWidget(self.resolution, 1)
        body.addLayout(resolution_row)

        body.addWidget(HorizontalSeparator(self))
        self.video_button = PushButton(FluentIcon.VIDEO, "选择本地视频…", self)
        body.addWidget(self.video_button)
        self.mirror = CheckBox("水平镜像（下次打开时生效）", self)
        self.mirror.setChecked(config.get("flip", False))
        body.addWidget(self.mirror)
        self.adjustSize()
        self.connect_button.clicked.connect(self._camera)
        self.video_button.clicked.connect(self._browse)

    def open_flyout(self):
        if self.flyout:
            return
        self.flyout = Flyout.make(self, self.target, self.target.window(),
                                  FlyoutAnimationType.DROP_DOWN, isDeleteOnClose=False)
        self.show()
        self.flyout.closed.connect(self._release)

    def _release(self):
        self.hide()
        self.setParent(self.target)
        self.flyout.deleteLater()
        self.flyout = None

    def dismiss(self):
        if self.flyout:
            self.flyout.close()

    def _camera(self):
        self.dismiss()
        self.requested.emit(self.camera.value())

    def _browse(self):
        self.dismiss()
        path, _ = QFileDialog.getOpenFileName(
            self.target.window(), "打开视频", "", "视频 (*.mp4 *.avi *.mkv *.mov *.wmv)"
        )
        if path:
            self.requested.emit(path)


class HUDDropDownButton(TransparentDropDownPushButton):
    """视频工具始终叠在深色底上，箭头保持白色。"""

    def _drawDropDownIcon(self, painter, rect):
        FluentIcon.ARROW_DOWN.render(painter, rect, Theme.DARK)


class VideoTools(QFrame):
    """固定在画面右上角，展开工具时不占用视频布局空间。"""

    def __init__(self, config: Mapping, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("videoTools")
        self.setStyleSheet("""
            #videoTools {background:rgba(16,20,26,192);border:1px solid rgba(255,255,255,32);
                         border-radius:8px;}
        """)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(3, 0, 3, 0)
        self.row.setSpacing(0)
        self.tray = QWidget(self)
        self.tray.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.inner = QHBoxLayout(self.tray)
        self.inner.setContentsMargins(0, 0, 0, 0)
        self.inner.setSpacing(2)
        self.source_button = HUDDropDownButton(
            FluentIcon.CAMERA.icon(Theme.DARK), "视频源", self.tray)
        self.layers = OverlayMenu(config, self)
        self.annotations = HUDDropDownButton("画面标注", self.tray)
        self.annotations.setMenu(self.layers)
        self.expand = TransparentToolButton(self.tray)
        self.more = TransparentToolButton(FluentIcon.MORE.icon(Theme.DARK), self)
        self.more.setCheckable(True)
        style = """
            QPushButton, QToolButton {background:transparent; color:white; border:0;
                                      border-radius:6px; padding-top:0; padding-bottom:0;}
            QPushButton:hover, QToolButton:hover {background:rgba(255,255,255,32);}
        """
        for button in (self.source_button, self.annotations, self.expand, self.more):
            setCustomStyleSheet(button, style, style)
            button.setFixedHeight(CONTROL_HEIGHT - 2)
            if button in (self.expand, self.more):
                button.setFixedWidth(34)
                button.setIconSize(QSize(16, 16))
        # 给双位数摄像头编号和缩放后的中文预留空间。
        self.source_button.setFixedWidth(138)
        self.annotations.setFixedWidth(108)
        self.inner.addWidget(self.source_button)
        self.inner.addWidget(self.annotations)
        self.row.addWidget(self.tray)
        self.row.addWidget(self.more)
        attach_tooltip(self.source_button, "切换视频源", ToolTipPosition.BOTTOM)
        attach_tooltip(self.annotations, "选择画面标注（H）", ToolTipPosition.BOTTOM)
        attach_tooltip(self.more, "视频工具", ToolTipPosition.BOTTOM)
        self.fade = QGraphicsOpacityEffect(self.tray)
        self.tray.setGraphicsEffect(self.fade)
        self.animation = QPropertyAnimation(self.tray, b"maximumWidth", self)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.setDuration(180)
        self.animation.valueChanged.connect(self._reveal)
        self.narrow = False
        self.more.toggled.connect(self._animate)
        self.set_expanded(False)

    def _animate(self, opening):
        self.animation.stop()
        self.animation.setStartValue(self.tray.maximumWidth())
        self.animation.setEndValue(self.inner.sizeHint().width() if opening else 0)
        self.animation.start()

    def _reveal(self, width):
        ratio = min(1., width / max(1, self.inner.sizeHint().width()))
        self.fade.setOpacity(ratio)
        height = self.inner.sizeHint().height() * ratio if self.narrow else CONTROL_HEIGHT - 2
        self.tray.setFixedHeight(round(height))
        self.tray.setMinimumWidth(width)
        self.tray.setEnabled(ratio > .9)
        self.updateGeometry()

    def set_narrow(self, narrow: bool):
        if self.narrow == narrow:
            return
        self.narrow = narrow
        self.row.setDirection(QBoxLayout.Direction.BottomToTop if narrow
                              else QBoxLayout.Direction.LeftToRight)
        self.inner.setDirection(QBoxLayout.Direction.TopToBottom if narrow
                                else QBoxLayout.Direction.LeftToRight)
        self.row.setAlignment(self.more, Qt.AlignmentFlag.AlignRight)
        self.inner.setAlignment(self.expand, Qt.AlignmentFlag.AlignRight)
        self._reset_tray()

    def _reset_tray(self):
        self.animation.stop()
        width = self.inner.sizeHint().width() if self.more.isChecked() else 0
        self.tray.setFixedWidth(width)
        self._reveal(width)

    def set_expanded(self, expanded):
        self.more.setChecked(False)
        self.more.setVisible(not expanded)
        if expanded:
            self.row.insertWidget(1, self.expand)
        else:
            self.inner.addWidget(self.expand, 0, Qt.AlignmentFlag.AlignRight)
        self.expand.show()
        self._reset_tray()
        icon = FluentIcon.BACK_TO_WINDOW if expanded else FluentIcon.FULL_SCREEN
        self.expand.setIcon(icon.icon(Theme.DARK))
        attach_tooltip(self.expand, "返回监测页 (F11)" if expanded else "放大画面 (F11)",
                       ToolTipPosition.BOTTOM)
