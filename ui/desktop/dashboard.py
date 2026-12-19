"""实时监测页。视频与各面板在同一次界面刷新中读取同一帧。"""

from __future__ import annotations

from datetime import datetime

from PyQt6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    DropDownPushButton, FluentIcon as Icon, ProgressBar, SimpleCardWidget, SmoothScrollArea, TransparentPushButton,
    TransparentToolButton,
)

from perception.eye_tracker.inference import GazeZones

from .graphics import CENTER, INK, SLATE, TEAL, Canvas, icon_pixmap
from .options import OverlayMenu
from .session import LABELS, GazeReadout, number
from .video import VideoView


def label(text="", size=14, color=INK, bold=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setStyleSheet(f"color:{color};font-size:{size}px;font-weight:{600 if bold else 400};")
    return widget


def symbol(icon, size=19, color=SLATE):
    widget = QLabel()
    widget.setPixmap(icon_pixmap(icon, color).scaledToWidth(size, Qt.TransformationMode.SmoothTransformation))
    widget.setFixedSize(size, size)
    return widget


def badge(widget, text, tone="normal"):
    if widget.text() == text and widget.property("tone") == tone:
        return
    color, bg = {"normal": ("#00776e", "#d6f7f2"), "idle": (SLATE, "#edf2f8"),
                 "warning": ("#a35809", "#fff0d9")}[tone]
    widget.setText(text)
    widget.setFixedHeight(24)
    widget.setAlignment(CENTER)
    widget.setProperty("tone", tone)
    widget.setStyleSheet(f"color:{color};background:{bg};font-size:13px;"
                         "border-radius:11px;padding:3px 10px;")


def line_layout(*items):
    line = QHBoxLayout()
    line.setSpacing(8)
    for item in items:
        if item is None:
            line.addStretch()
        else:
            line.addWidget(item)
    return line


class Card(SimpleCardWidget):
    def __init__(self, title, icon, parent):
        super().__init__(parent)
        self.setBorderRadius(16)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 14, 18, 14)
        self.body.setSpacing(7)
        self.heading = line_layout(symbol(icon, 20, TEAL), label(title, 17, INK, True), None)
        self.body.addLayout(self.heading)


class Trend(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(21)
        self.setMaximumHeight(38)
        self.points = ()

    def paintEvent(self, event):
        with Canvas(self) as painter:
            painter.trace(3, 4, self.width() - 6, self.height() - 8, self.points)


class EyeCard(Card):
    def __init__(self, parent):
        super().__init__("眼部监测", "eye", parent)
        self.status = label()
        self.heading.addWidget(self.status)
        self.values = {}
        self.trends = {}
        for pair in ((("perclos", "PERCLOS"), ("blink_rate", "眨眼率")),
                     (("ear", "眼睛开合  EAR"), ("mar", "嘴部开合  MAR"))):
            row = QHBoxLayout()
            row.setSpacing(14)
            for key, title in pair:
                column = QVBoxLayout()
                column.setSpacing(2)
                column.addWidget(label(title, 13, SLATE))
                self.values[key] = label("—", 21, INK, True)
                column.addWidget(self.values[key])
                if key in ("ear", "mar"):
                    self.trends[key] = Trend()
                    column.addWidget(self.trends[key])
                row.addLayout(column, 1)
            self.body.addLayout(row, 1)

    def refresh(self, data):
        eye = data.get("state", {}).get("eye_gaze") or {}
        closed = eye.get("eyes_closed")
        if closed is None:
            badge(self.status, "待检测", "idle")
        else:
            badge(self.status, "闭眼" if closed else "睁眼", "warning" if closed else "normal")
        self.values["perclos"].setText(number(eye.get("perclos"), ".0%"))
        self.values["blink_rate"].setText(number(eye.get("blink_rate"), ".0f", " 次/分"))
        for key, field in (("ear", "ear_avg"), ("mar", "mar")):
            self.values[key].setText(number(eye.get(field)))
            self.trends[key].points = data.get(key, ())
            self.trends[key].update()


class Cabin(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(64)
        self.setMaximumHeight(100)
        self.data = {}

    def paintEvent(self, event):
        eye = self.data.get("state", {}).get("eye_gaze") or {}
        gaze = self.data.get("gaze", GazeReadout())
        with Canvas(self) as p:
            scale = min(self.width() / 270, self.height() / 112)
            p.translate(self.width() / 2, self.height() / 2 - 45 * scale)
            p.scale(scale, scale)
            p.cabin(gaze.zone, self.data.get("gaze_zones") or GazeZones(),
                    eye.get("gaze_yaw_rel_deg"), eye.get("gaze_pitch_rel_deg"))


class GazeCard(Card):
    def __init__(self, parent):
        super().__init__("视线与头姿", "head", parent)
        self.caption = label()
        self.heading.addWidget(self.caption)
        self.cabin = Cabin()
        self.body.addWidget(self.cabin, 1)
        self.confidence = label("", 14, TEAL, True)
        self.body.addLayout(line_layout(label("视线置信度", 13, SLATE), None, self.confidence))
        self.bar = ProgressBar(self, useAni=False)
        self.bar.setCustomBarColor("#00b9b9", "#00b9b9")
        self.bar.setCustomBackgroundColor("#dceaf4", "#dceaf4")
        self.bar.setFixedHeight(6)
        self.body.addWidget(self.bar)
        self.angles = {}
        row = QHBoxLayout()
        for key, name in (("yaw", "偏航"), ("pitch", "俯仰"), ("roll", "横滚")):
            self.angles[key] = label("", 14, INK, True)
            self.angles[key].setToolTip(name + " " + key.title())
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(label(name, 13, SLATE))
            column.addWidget(self.angles[key])
            row.addLayout(column, 1)
        self.body.addLayout(row)

    def refresh(self, data):
        gaze = data.get("gaze", GazeReadout())
        badge(self.caption, gaze.caption, "warning" if gaze.zone == "off_road_other"
              else "normal" if gaze.zone else "idle")
        self.confidence.setText(number(gaze.confidence, ".0%"))
        self.bar.setValue(round((gaze.confidence or 0) * 100))
        self.cabin.data = data
        self.cabin.update()
        head = data.get("state", {}).get("head") or {}
        angles = head.get("euler_angles") or {}
        for key, field in self.angles.items():
            field.setText(number(angles.get(key), "+.1f", "°"))


class EventList(QWidget):
    """同一事件只更新时长。首次确认时整列下移，新记录从顶部进入。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumHeight(108)
        self.empty = label("暂无行为事件", 14, SLATE)
        self.empty.setParent(self)
        self.empty.setAlignment(CENTER)
        self.content = QWidget(self)
        self.slide = QPropertyAnimation(self.content, b"pos", self)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.slide.setDuration(240)
        self.slide.setEndValue(QPoint(0, 0))
        self.events = ()
        self.rows = []
        for _ in range(6):
            row = QFrame(self.content)
            if not self.rows:
                row.setObjectName("latest")
            warning = symbol("warning", 16, "#d88918")
            stamp, title, duration = label("", 12, SLATE), label("", 13), label("", 12, SLATE)
            title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            duration.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout = line_layout(warning, stamp, title, duration)
            layout.setStretch(2, 1)
            layout.setContentsMargins(6, 0, 6, 0)
            row.setLayout(layout)
            self.rows.append((row, warning, stamp, title, duration))

    def resizeEvent(self, event):
        self.empty.setGeometry(self.rect())
        self.slide.stop()
        self.content.move(0, 0)
        self._layout_rows()
        super().resizeEvent(event)

    def _layout_rows(self):
        capacity = min(len(self.rows), max(1, self.height() // 36))
        self.step = min(46, self.height() // capacity)
        self.content.resize(self.width(), self.step * capacity)
        for i, (row, *_) in enumerate(self.rows):
            row.setGeometry(0, i * self.step, self.width(), self.step - 4)
            row.setVisible(i < min(capacity, len(self.events)))

    def refresh(self, events):
        events = events[:len(self.rows)]
        if events == self.events:
            return
        # 界面可能跳过若干推理帧，同帧也可能有多条新事件。
        previous = {(item.timestamp, item.label) for item in self.events}
        inserted = sum((item.timestamp, item.label) not in previous for item in events)
        self.empty.setVisible(not events)
        for i, item in enumerate(events):
            old = self.events[i] if i < len(self.events) else None
            if item == old:
                continue
            row, warning, stamp, title, duration = self.rows[i]
            duration.setText(f"{item.duration:.1f} 秒")
            if old and (item.timestamp, item.label, item.severe) == (old.timestamp, old.label, old.severe):
                continue
            color = "#d44450" if item.severe else "#d88918"
            warning.setPixmap(icon_pixmap("warning", color).scaledToWidth(
                16, Qt.TransformationMode.SmoothTransformation))
            stamp.setText(datetime.fromtimestamp(item.timestamp).strftime("%H:%M:%S"))
            name = LABELS.get(item.label, item.label)
            title.setText(name)
            title.setToolTip(name)
            if i == 0:
                fill = "#ffeaed" if item.severe else "#fff3de"
                row.setStyleSheet(f"QFrame#latest {{background:{fill};border-radius:7px;}}")
        self.events = events
        if not events:
            self.slide.stop()
        if inserted or not events:
            self._layout_rows()
        if inserted and self.isVisible():
            self.slide.stop()
            self.slide.setStartValue(QPoint(0, -min(self.content.height(), inserted * self.step)))
            self.slide.start()


class BehaviorCard(Card):
    def __init__(self, parent):
        super().__init__("行为监测", "pulse", parent)
        self.more = TransparentPushButton("查看全部  ›", self)
        self.more.setFixedHeight(28)
        self.heading.addWidget(self.more)
        self.feed = EventList(self)
        self.body.addWidget(self.feed, 1)

    def refresh(self, data):
        self.feed.refresh(data.get("events", ()))


class Dashboard(QWidget):
    expandRequested = pyqtSignal()
    reportRequested = pyqtSignal()

    def __init__(self, overlay_config, parent):
        super().__init__(parent)
        self.layout_main = QHBoxLayout(self)
        self.layout_main.setContentsMargins(0, 0, 0, 0)
        self.layout_main.setSpacing(14)
        self.left = QVBoxLayout()
        self.left.setSpacing(14)
        self.layout_main.addLayout(self.left, 1)
        self.camera = SimpleCardWidget(self)
        self.camera.setBorderRadius(16)
        self.body = QVBoxLayout(self.camera)
        self.body.setContentsMargins(12, 9, 12, 12)
        self.body.setSpacing(8)
        self.toolbar = QWidget(self.camera)
        self.status = QPushButton("准备中", self.toolbar)
        self.status.setFixedSize(86, 28)
        self.status.setCursor(Qt.CursorShape.PointingHandCursor)
        self.status.setStyleSheet("""
            QPushButton {background:#d6f7f2;color:#00776e;border:1px solid transparent;
                         border-radius:14px;font-size:13px;}
            QPushButton:hover {background:#bdf1e9;border-color:#84dcd2;}
            QPushButton:pressed {background:#9ce5db;}
            QPushButton:disabled {background:#edf2f8;color:#536b85;}
        """)
        self.source_button = DropDownPushButton(Icon.CAMERA, "视频源", self.toolbar)
        self.layers = OverlayMenu(overlay_config, self.toolbar)
        self.annotations = DropDownPushButton("画面标注", self.toolbar)
        self.annotations.setMenu(self.layers)
        self.expand = TransparentToolButton(Icon.FULL_SCREEN, self.camera)
        self.expand.setToolTip("放大画面 / 返回 (F11)")
        self.expand.clicked.connect(self.expandRequested)
        self.title = label("实时监测", 18, INK, True)
        self.tools = line_layout(symbol(Icon.CAMERA, 21), self.title, self.status, None,
                                 self.source_button, self.annotations, self.expand)
        self.tools.setContentsMargins(4, 0, 0, 0)
        self.toolbar.setLayout(self.tools)
        self.body.addWidget(self.toolbar)
        self.video = VideoView(self.camera)
        self.body.addWidget(self.video, 1)
        self.left.addWidget(self.camera, 1)
        # 视频下方为后续模块预留，放大画面时收起。
        self.bottom = QWidget(self)
        self.left.addWidget(self.bottom)
        self.scroll = SmoothScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        self.column = QWidget()
        self.stack = QVBoxLayout(self.column)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(12)
        self.scroll.setWidget(self.column)
        self.layout_main.addWidget(self.scroll)
        self.cards = {"eyes": EyeCard(self), "gaze": GazeCard(self), "behavior": BehaviorCard(self)}
        self.cards["behavior"].more.clicked.connect(self.reportRequested)
        self.stack.setAlignment(Qt.AlignmentFlag.AlignTop)
        for key, weight in (("eyes", 22), ("gaze", 26), ("behavior", 29)):
            self.stack.addWidget(self.cards[key], weight)
            self.cards[key].setMaximumHeight(310 if key != "behavior" else 360)

    def set_expanded(self, expanded):
        self.video.expanded = expanded
        self.toolbar.setVisible(not expanded)
        if expanded:
            self.tools.removeWidget(self.expand)
            self.expand.setParent(self.video)
            self.expand.setIcon(Icon.BACK_TO_WINDOW)
            self.expand.setStyleSheet("background:#edf6ff;border-radius:7px;")
            self.body.setContentsMargins(0, 0, 0, 0)
        else:
            self.tools.addWidget(self.expand)
            self.expand.setIcon(Icon.FULL_SCREEN)
            self.expand.setStyleSheet("")
            self.body.setContentsMargins(12, 9, 12, 12)
        self.expand.show()
        self.bottom.setVisible(not expanded)
        self.scroll.setVisible(not expanded)
        self._fit_camera()

    def _fit_camera(self):
        """将视频上、下方的多余空间留给下方预留区。"""
        image = self.video.data.get("image")
        if self.video.expanded or image is None or image.isNull():
            self.camera.setMaximumHeight(self.height())
            return
        margins = self.body.contentsMargins()
        width = self.width() - self.scroll.width() - self.layout_main.spacing()
        width -= margins.left() + margins.right()
        height = round(width * image.height() / image.width())
        controls = margins.top() + self.toolbar.sizeHint().height() + self.body.spacing() + margins.bottom()
        self.camera.setMaximumHeight(height + controls)

    def resizeEvent(self, event):
        self.scroll.setFixedWidth(max(282, min(370, round(self.width() * .235))))
        self.bottom.setMinimumHeight(max(122, min(150, self.height() // 6)))
        self._fit_camera()
        if self.video.expanded:
            self.expand.move(self.width() - 54, 14)
        super().resizeEvent(event)

    def refresh(self, data, message, *, paused=False):
        previous = self.video.data.get("image")
        image = data.get("image")
        self.video.data = data
        if previous is None or image is None or previous.size() != image.size():
            self._fit_camera()
        self.video.message = message
        self.video.paused = paused
        self.video.update()
        if self.video.expanded:
            return
        for card in self.cards.values():
            card.refresh(data)
