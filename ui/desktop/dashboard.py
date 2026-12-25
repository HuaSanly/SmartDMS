"""实时监测页。视频与各面板在同一次界面刷新中读取同一帧。"""

from __future__ import annotations

from datetime import datetime
from math import exp

from PyQt6.QtCore import (
    QEasingCurve, QElapsedTimer, QPoint, QPointF, QPropertyAnimation, Qt, QTimer, pyqtSignal,
)
from PyQt6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    FluentIcon as Icon, SimpleCardWidget, SmoothScrollArea, TransparentPushButton,
)

from perception.eye_tracker.inference import GazeZones

from .graphics import CABIN_BOUNDS, CENTER, INK, SLATE, TEAL, Canvas, cabin_point, icon_pixmap
from .options import VideoTools
from .session import LABELS, GazeReadout, number
from .video import CAMERA_ASPECT, CONTROL_TOP, VideoView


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
                 "warning": ("#a35809", "#fff0d9"), "danger": ("#bb2639", "#ffeaed")}[tone]
    widget.setText(text)
    widget.setFixedHeight(24)
    widget.setAlignment(CENTER)
    widget.setProperty("tone", tone)
    widget.setStyleSheet(f"color:{color};background:{bg};font-size:13px;"
                         "border-radius:11px;padding:0 10px;")


def divider() -> QFrame:
    line = QFrame()
    line.setFixedWidth(1)
    line.setStyleSheet("background:#dbe6f2;")
    return line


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
        self.heading = line_layout(symbol(icon, 20, TEAL), label(title, 17, INK, True), None)
        self.body.addLayout(self.heading)

    def set_compact(self, compact: bool) -> None:
        x, y = (12, 7) if compact else (18, 13)
        self.body.setContentsMargins(x, y, x, y)
        self.body.setSpacing(4 if compact else 8)


class Trend(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(19)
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
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(1)
        grid.addWidget(divider(), 0, 1, 5, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        for row, col, key, title in (
            (0, 0, "perclos", "PERCLOS"), (0, 2, "blink_rate", "眨眼率"),
            (2, 0, "ear", "眼睛开合  EAR"), (2, 2, "mar", "嘴部开合  MAR"),
        ):
            grid.addWidget(label(title, 13, SLATE), row, col)
            self.values[key] = label("—", 21, INK, True)
            if key == "blink_rate":
                self.blink_unit = label("次/分", 13, INK, True)
                rate = line_layout(self.values[key], self.blink_unit, None)
                rate.setSpacing(4)
                grid.addLayout(rate, row + 1, col)
            else:
                grid.addWidget(self.values[key], row + 1, col)
            if key in ("ear", "mar"):
                self.trends[key] = Trend()
                grid.addWidget(self.trends[key], 4, col)
        self.body.addLayout(grid, 1)

    def refresh(self, data):
        eye = data.get("state", {}).get("eye_gaze") or {}
        closed = eye.get("eyes_closed")
        if closed is None:
            badge(self.status, "待检测", "idle")
        else:
            badge(self.status, "闭眼" if closed else "睁眼", "warning" if closed else "normal")
        self.values["perclos"].setText(number(eye.get("perclos"), ".0%"))
        rate = number(eye.get("blink_rate"), ".0f")
        self.values["blink_rate"].setText(rate)
        self.blink_unit.setVisible(rate != "—")
        for key, field in (("ear", "ear_avg"), ("mar", "mar")):
            self.values[key].setText(number(eye.get(field)))
            self.trends[key].points = data.get(key, ())
            self.trends[key].update()


class Cabin(QWidget):
    """仅在座舱示意图上平滑光点，分区和预警始终使用当帧结果。"""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(64)
        self.setMaximumHeight(100)
        self._zones = GazeZones()
        self._gaze = GazeReadout()
        self._point: QPointF | None = None
        self._guide: QPointF | None = None
        self._target: QPointF | None = None
        self._elapsed = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance)

    def set_gaze(self, gaze: GazeReadout, zones: GazeZones, yaw: float | None,
                 pitch: float | None) -> None:
        pos = cabin_point(gaze, zones, yaw, pitch)
        target = QPointF(*pos) if pos is not None else None
        self._gaze, self._zones = gaze, zones
        if target is None or self._point is None or self._target is None or not self.isVisible():
            # 失效时立即清除，恢复后从新的有效位置开始。
            self._timer.stop()
            self._point = self._guide = self._target = target
        elif target != self._target:
            # 保留每帧的细小位移，转向时只更新目标，不重启动画。
            self._target = target
            if not self._timer.isActive():
                self._elapsed.start()
                self._timer.start()
        self.update()

    def _advance(self) -> None:
        if self._point is None or self._guide is None or self._target is None:
            self._timer.stop()
            return
        # 两次指数平滑让加速和转向更柔和，按实际间隔计算，独立于摄像头帧率。
        weight = 1 - exp(-self._elapsed.restart() / 32)
        self._guide = self._guide + (self._target - self._guide) * weight
        self._point = self._point + (self._guide - self._point) * weight
        if (self._point - self._target).manhattanLength() < .1:
            self._point = self._guide = self._target
            self._timer.stop()
        self.update()

    def hideEvent(self, event):
        self._timer.stop()
        self._point = self._guide = self._target
        super().hideEvent(event)

    def paintEvent(self, event):
        with Canvas(self) as p:
            scale = min(self.width() / CABIN_BOUNDS.width(), self.height() / CABIN_BOUNDS.height())
            p.translate(self.width() / 2, self.height() / 2)
            p.scale(scale, scale)
            p.translate(-CABIN_BOUNDS.center())
            p.cabin(self._gaze, self._zones, self._point)


class GazeCard(Card):
    def __init__(self, parent):
        super().__init__("视线与头姿", "head", parent)
        self.caption = label()
        self.heading.addWidget(self.caption)
        self.cabin = Cabin()
        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self.cabin, 3)
        row.addWidget(divider())
        self.angles = {}
        column = QVBoxLayout()
        column.setSpacing(2)
        for key, name in (("yaw", "偏航"), ("pitch", "俯仰"), ("roll", "横滚")):
            self.angles[key] = label("—", 16, INK, True)
            self.angles[key].setToolTip(name + " " + key.title())
            column.addLayout(line_layout(label(name, 13, SLATE), None, self.angles[key]))
        row.addLayout(column, 2)
        self.body.addLayout(row, 1)

    def refresh(self, data):
        gaze = data.get("gaze", GazeReadout())
        badge(self.caption, gaze.caption, "warning" if gaze.warning else "normal" if gaze.zone else "idle")
        eye = data.get("state", {}).get("eye_gaze") or {}
        self.cabin.set_gaze(gaze, data.get("gaze_zones") or GazeZones(),
                            eye.get("gaze_yaw_rel_deg"), eye.get("gaze_pitch_rel_deg"))
        head = data.get("state", {}).get("head") or {}
        angles = head.get("euler_angles") or {}
        for key, field in self.angles.items():
            field.setText(number(angles.get(key), "+.1f", "°"))


class FatigueCard(Card):
    """只显示决策结果和当次闭眼时长，不在界面内换算疲劳等级。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__("疲劳状态", "pulse", parent)
        self.status = label()
        self.heading.addWidget(self.status)
        self.score = label("—", 21, INK, True)
        self.closure = label("—", 21, INK, True)
        self.score_unit = label("/ 100", 12, SLATE)
        self.closure_unit = label("秒", 12, SLATE)
        row = QHBoxLayout()
        row.setSpacing(12)
        for name, field, unit in (("疲劳评分", self.score, self.score_unit),
                                  ("当前闭眼", self.closure, self.closure_unit)):
            if row.count():
                row.addWidget(divider())
            pair = line_layout(label(name, 13, SLATE), None, field, unit, None)
            pair.setSpacing(4)
            row.addLayout(pair, 1)
        self.body.addLayout(row, 1)

    def refresh(self, data: dict) -> None:
        fatigue = data.get("state", {}).get("fatigue") or {}
        quality = fatigue.get("quality") or {}
        level = fatigue.get("fatigue_level")
        score = fatigue.get("fatigue_score")
        if level not in (0, 1, 2, 3) or not quality.get("data_valid", True):
            warming = quality.get("is_warming_up") and quality.get("detection_mode") != "unavailable"
            badge(self.status, "观察中" if warming else "待检测", "idle")
            score = None
        else:
            badge(self.status, ("正常", "轻度", "中度", "重度")[level],
                  ("normal", "warning", "warning", "danger")[level])
        self.score.setText(number(score, ".0f"))
        metrics = fatigue.get("metrics") or {}
        self.closure.setText(number(metrics.get("current_eye_closure_sec"), ".1f"))
        self.score_unit.setVisible(self.score.text() != "—")
        self.closure_unit.setVisible(self.closure.text() != "—")


class EventList(QWidget):
    """同一事件只更新时长。首次确认时整列下移，新记录从顶部进入。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumHeight(90)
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
            layout.setStretch(1, 1)
            layout.setStretch(2, 3)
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
        capacity = min(len(self.rows), max(1, self.height() // 30))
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
        super().__init__("行为监测", Icon.HISTORY, parent)
        self.more = TransparentPushButton("查看全部  ›", self)
        self.more.setFixedHeight(28)
        self.more.setStyleSheet(f"color:{TEAL};border:0;border-radius:6px;")
        self.heading.addWidget(self.more)
        self.feed = EventList(self)
        self.body.addWidget(self.feed, 1)

    def refresh(self, data):
        self.feed.refresh(data.get("events", ()))


class Dashboard(QWidget):
    reportRequested = pyqtSignal()

    def __init__(self, overlay_config, voice_card: QWidget, parent):
        super().__init__(parent)
        self.layout_main = QHBoxLayout(self)
        self.left = QVBoxLayout()
        self.layout_main.addLayout(self.left, 1)
        self.video = VideoView(self)
        self.tools = VideoTools(overlay_config, self.video)
        overlay = QHBoxLayout(self.video)
        overlay.setContentsMargins(12, CONTROL_TOP, 12, 10)
        overlay.addWidget(self.tools, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.left.addWidget(self.video, 1)
        self.bottom = voice_card
        self.left.addWidget(self.bottom)
        self.scroll = SmoothScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        self.column = QWidget()
        self.stack = QVBoxLayout(self.column)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.column)
        self.layout_main.addWidget(self.scroll)
        self.cards = {
            "eyes": EyeCard(self.column), "gaze": GazeCard(self.column),
            "fatigue": FatigueCard(self.column), "behavior": BehaviorCard(self.column),
        }
        self.cards["behavior"].more.clicked.connect(self.reportRequested)
        for key, weight in (("eyes", 22), ("gaze", 16), ("fatigue", 11), ("behavior", 32)):
            self.stack.addWidget(self.cards[key], weight)
        self.aspect = CAMERA_ASPECT

    def set_expanded(self, expanded: bool) -> None:
        self.video.expanded = expanded
        self.tools.set_expanded(expanded)
        self.bottom.setVisible(not expanded)
        self.scroll.setVisible(not expanded)
        self._fit_camera()

    def _fit_camera(self) -> None:
        """按预览比例分配两列，切换摄像头分辨率时保持布局不变。"""
        if self.video.expanded:
            # 放大时让返回按钮仍贴着画面边缘。
            x = max(0, round((self.width() - self.height() * self.aspect) / 2))
            y = max(0, round((self.height() - self.width() / self.aspect) / 2))
            self.layout_main.setContentsMargins(x, y, x, y)
            self.video.setMaximumHeight(self.height())
            return
        area = self.contentsRect()
        compact = area.height() < 750
        gap = 10 if compact else 14
        self.layout_main.setSpacing(gap)
        self.left.setSpacing(self.contentsMargins().top())
        self.stack.setSpacing(6 if self.height() < 530 else 8 if compact else 12)
        for card in self.cards.values():
            card.set_compact(compact)

        # 语音区约占五分之一，最小窗口也能放下标题和三条单行消息。
        voice_height = max(128, round(area.height() / 5))
        frame_height = max(1, area.height() - voice_height - self.left.spacing())
        # 视频和语音区共用同一列宽，视频自身绘制圆角，不再包一层白色卡片。
        target = max(220, round(frame_height * self.aspect))
        available = area.width() - gap
        panel = max(312, round(available * .235))
        # 竖屏视频或超宽窗口限制信息栏宽度，余量放在两列外侧。
        panel = max(panel, min(available - target, round(available * .42)))
        width = min(target, available - panel)
        extra = available - width - panel
        self.layout_main.setContentsMargins(extra // 2, 0, extra - extra // 2, 0)
        self.scroll.setFixedWidth(panel)
        self.video.setMaximumHeight(min(frame_height, round(width / self.aspect)))
        self.tools.set_narrow(width < 430)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_camera()

    def refresh(self, data, message, *, paused=False):
        self.video.data = data
        source = data.get("preview_rect")
        aspect = source.width() / source.height() if source and not source.isEmpty() else CAMERA_ASPECT
        if self.aspect != aspect:
            self.aspect = aspect
            self._fit_camera()
        self.video.message = message
        self.video.paused = paused
        self.video.update()
        if self.video.expanded:
            return
        for card in self.cards.values():
            card.refresh(data)
