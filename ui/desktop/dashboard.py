"""实时监测页。视频与各面板在同一次界面刷新中读取同一帧。"""

from __future__ import annotations

from datetime import datetime

from PyQt6.QtCore import (
    QEasingCurve, QPoint, QPropertyAnimation, Qt, pyqtSignal,
)
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractButton, QFrame, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon as Icon, IconWidget, ProgressBar, SimpleCardWidget,
    SmoothScrollArea, StrongBodyLabel, TransparentPushButton, VerticalSeparator,
)

from .cockpit import Cockpit3DCard
from .graphics import CENTER
from .options import VideoTools
from .session import LABELS, number
from .theme import DMSIcon, StatusPill, palette, tabular_font
from .video import CAMERA_ASPECT, CONTROL_TOP, VideoView


def readout(text="—", size=20, bold=True):
    field = BodyLabel(text)
    ink = palette().ink
    field.setTextColor(ink, ink)
    field.setTextFormat(Qt.TextFormat.PlainText)
    field.setFont(tabular_font(size, bold))
    field.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
    return field


def caption(text):
    field = CaptionLabel(text)
    slate = palette().slate
    field.setTextColor(slate, slate)
    return field


def line_layout(*items):
    line = QHBoxLayout()
    line.setSpacing(8)
    for item in items:
        if item is None:
            line.addStretch()
        else:
            line.addWidget(item)
    return line


class MonitorCard(SimpleCardWidget):
    def __init__(self, title, icon, parent):
        super().__init__(parent)
        self.setBorderRadius(10)
        self.body = QVBoxLayout(self)
        mark = IconWidget(icon, self)
        mark.setFixedSize(17, 17)
        self.heading = line_layout(mark, StrongBodyLabel(title, self), None)
        self.body.addLayout(self.heading)

    def set_compact(self, compact: bool) -> None:
        x, y = (12, 7) if compact else (18, 13)
        self.body.setContentsMargins(x, y, x, y)
        self.body.setSpacing(4 if compact else 8)


class FatigueEyeCard(MonitorCard):
    """合并疲劳与眼部状态（极简无曲线布局），不在界面内换算疲劳等级。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__("疲劳与眼部", DMSIcon.PULSE, parent)
        self.setMinimumWidth(0)
        self.eye_status = StatusPill(self)
        self.status = StatusPill(self)
        self.heading.addWidget(self.eye_status)
        self.heading.addWidget(self.status)

        # 上层：疲劳评分 + 进度条 | 当前闭眼时长
        self.score = readout("—", 19)
        self.closure = readout("—", 19)
        self.score_unit = caption("/ 100")
        self.closure_unit = caption("秒")

        score_col = QVBoxLayout()
        score_col.setSpacing(5)
        score_line = line_layout(caption("疲劳评分"), None, self.score, self.score_unit)
        score_line.setSpacing(3)
        score_col.addLayout(score_line)
        self.bar = ProgressBar(self, useAni=True)
        self.bar.setFixedHeight(4)
        sep = palette().separator
        self.bar.setCustomBackgroundColor(sep, sep)
        self.bar.setRange(0, 100)
        score_col.addWidget(self.bar)

        closure_col = QVBoxLayout()
        closure_col.setSpacing(2)
        closure_line = line_layout(caption("当前闭眼"), None, self.closure, self.closure_unit)
        closure_line.setSpacing(3)
        closure_col.addLayout(closure_line)
        closure_col.addStretch(1)

        self._top_row = QHBoxLayout()
        self._top_row.setSpacing(10)
        self._top_row.addLayout(score_col, 3)
        self._top_row.addWidget(VerticalSeparator())
        self._top_row.addLayout(closure_col, 2)
        self.body.addLayout(self._top_row)

        divider = QFrame(self)
        divider.setFixedHeight(1)
        divider.setStyleSheet(f"background: {palette().separator}; border: none;")
        self.body.addWidget(divider)

        # 下层：单行 4 列极简数值带（PERCLOS / 眨眼率 / EAR / MAR）
        self._metrics_row = QHBoxLayout()
        self._metrics_row.setSpacing(6)
        self.values: dict[str, BodyLabel] = {}
        self.blink_unit = caption("次/分")
        for idx, (key, title) in enumerate((
            ("perclos", "PERCLOS"), ("blink_rate", "眨眼率"), ("ear", "EAR"), ("mar", "MAR"),
        )):
            if idx:
                self._metrics_row.addWidget(VerticalSeparator())
            cell = QVBoxLayout()
            cell.setSpacing(1)
            cell.addWidget(caption(title))
            val = readout("—", 14, True)
            self.values[key] = val
            if key == "blink_rate":
                rate = line_layout(val, self.blink_unit, None)
                rate.setSpacing(2)
                cell.addLayout(rate)
            else:
                cell.addWidget(val)
            self._metrics_row.addLayout(cell, 1)
        self.body.addLayout(self._metrics_row)
        self._tone = None

    def set_compact(self, compact: bool) -> None:
        super().set_compact(compact)
        self._top_row.setSpacing(8 if compact else 10)
        self._metrics_row.setSpacing(4 if compact else 6)
        size = 15 if compact else 19
        self.score.setFont(tabular_font(size, True))
        self.closure.setFont(tabular_font(size, True))
        m_size = 12 if compact else 15
        for field in self.values.values():
            field.setFont(tabular_font(m_size, True))

    def refresh(self, data: dict) -> None:
        state = data.get("state") or {}
        eye = state.get("eye_gaze") or {}
        closed = eye.get("eyes_closed")
        if closed is None:
            self.eye_status.set_status("眼部待测", "idle")
        else:
            self.eye_status.set_status("闭眼" if closed else "睁眼", "warning" if closed else "normal")

        fatigue = state.get("fatigue") or {}
        quality = fatigue.get("quality") or {}
        level = fatigue.get("fatigue_level")
        score = fatigue.get("fatigue_score")
        if level not in (0, 1, 2, 3) or not quality.get("data_valid", True):
            warming = quality.get("is_warming_up") and quality.get("detection_mode") != "unavailable"
            self.status.set_status("观察中" if warming else "待检测", "idle")
            score = None
        else:
            self.status.set_status(("正常", "轻度", "中度", "重度")[level],
                                   ("normal", "warning", "warning", "danger")[level])
        if self.status.tone != self._tone:
            self._tone = self.status.tone
            color = palette().colors(self._tone)[0]
            self.bar.setCustomBarColor(color, color)
        formatted = number(score, ".0f")
        self.score.setText(formatted)
        value = round(score) if formatted != "—" else 0
        if self.bar.value() != value:
            self.bar.setValue(value)
        metrics = fatigue.get("metrics") or {}
        self.closure.setText(number(metrics.get("current_eye_closure_sec"), ".1f"))
        self.score_unit.setVisible(self.score.text() != "—")
        self.closure_unit.setVisible(self.closure.text() != "—")

        self.values["perclos"].setText(number(eye.get("perclos"), ".0%"))
        rate = number(eye.get("blink_rate"), ".0f")
        self.values["blink_rate"].setText(rate)
        self.blink_unit.setVisible(rate != "—")
        self.values["ear"].setText(number(eye.get("ear_avg")))
        self.values["mar"].setText(number(eye.get("mar")))


class EventRow(QAbstractButton):
    def __init__(self, parent, latest):
        super().__init__(parent)
        self.latest = latest
        self.tint = .6
        self.item = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mark = IconWidget(DMSIcon.WARNING_TRIANGLE, self)
        self.mark.setFixedSize(16, 16)
        self.stamp = readout("", 13, False)
        self.title = BodyLabel(self)
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.duration = readout("", 13, False)
        layout = line_layout(self.mark, self.stamp, self.title, self.duration)
        layout.setStretch(2, 1)
        layout.setContentsMargins(8, 0, 8, 0)
        self.setLayout(layout)

    def set_event(self, item):
        old, self.item = self.item, item
        self.duration.setText(f"{item.duration:4.1f} 秒")
        if old and (item.timestamp, item.label, item.severe) == (old.timestamp, old.label, old.severe):
            return
        self.stamp.setText(datetime.fromtimestamp(item.timestamp).strftime("%H:%M:%S"))
        name = LABELS.get(item.label, item.label)
        self.title.setText(name)
        self.setAccessibleName(name + "，查看行程报告")
        self._retint()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def _retint(self):
        if self.item:
            fg, self.fill = palette().danger if self.item.severe else palette().warning
            self.mark.setIcon(DMSIcon.WARNING_TRIANGLE.icon(color=fg))
            self.update()

    def paintEvent(self, event):
        if not self.item:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            if self.latest:
                p.setBrush(QColor(self.fill))
                p.setOpacity(self.tint)
                p.drawRoundedRect(self.rect(), 6, 6)
            if self.underMouse() or self.hasFocus():
                p.setOpacity(1.)
                p.setBrush(QColor(palette().idle[1]))
                p.drawRoundedRect(self.rect(), 6, 6)


class EventList(QWidget):
    eventRequested = pyqtSignal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumHeight(76)
        self.empty = QWidget(self)
        empty = QVBoxLayout(self.empty)
        empty.setAlignment(CENTER)
        check = IconWidget(Icon.COMPLETED, self.empty)
        check.setFixedSize(22, 22)
        empty.addWidget(check, 0, CENTER)
        empty.addWidget(caption("驾驶状态平稳，暂无异常行为"), 0, CENTER)
        self.content = QWidget(self)
        self.slide = QPropertyAnimation(self.content, b"pos", self)
        self.slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.slide.setDuration(240)
        self.step = 30
        self.slide.setEndValue(QPoint(0, 0))
        self.events = ()
        self.rows = []
        for i in range(6):
            row = EventRow(self.content, i == 0)
            row.clicked.connect(lambda _, r=row: self.eventRequested.emit(r.item))
            self.rows.append(row)
        self.slide.valueChanged.connect(self._highlight)

    def _highlight(self, position):
        first = self.rows[0]
        first.tint = min(1., .6 + abs(position.y()) / self.step)
        first.update()

    def resizeEvent(self, event):
        self.empty.setGeometry(self.rect())
        self.slide.stop()
        self._highlight(QPoint())
        self.content.move(0, 0)
        self._layout_rows()
        super().resizeEvent(event)

    def _layout_rows(self):
        capacity = min(len(self.rows), max(1, self.height() // 30))
        self.step = min(46, self.height() // capacity)
        self.content.resize(self.width(), self.step * capacity)
        for i, row in enumerate(self.rows):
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
            self.rows[i].set_event(item)
        self.events = events
        if not events:
            self.slide.stop()
        if inserted or len(events) != len(previous):
            self._layout_rows()
        if inserted and self.isVisible():
            self.slide.stop()
            self.slide.setStartValue(QPoint(0, -min(self.content.height(), inserted * self.step)))
            self.slide.start()

    def hideEvent(self, event):
        self.slide.stop()
        self._highlight(QPoint())
        self.content.move(0, 0)
        super().hideEvent(event)


class BehaviorCard(MonitorCard):
    def __init__(self, parent):
        super().__init__("行为监测", Icon.HISTORY, parent)
        self.more = TransparentPushButton("查看全部  ›", self)
        self.more.setFixedHeight(28)
        self.heading.addWidget(self.more)
        self.feed = EventList(self)
        self.body.addWidget(self.feed, 1)

    def refresh(self, data):
        self.feed.refresh(data.get("events", ()))


class Dashboard(QWidget):
    reportRequested = pyqtSignal()
    eventRequested = pyqtSignal(object)
    cockpitExpandRequested = pyqtSignal()

    def __init__(self, overlay_config, voice_card: QWidget, parent):
        super().__init__(parent)
        self.setContentsMargins(12, 4, 14, 12)
        self.cockpit_expanded = False
        self.layout_main = QHBoxLayout(self)
        self.left_panel = QWidget(self)
        self.left = QVBoxLayout(self.left_panel)
        self.left.setContentsMargins(0, 0, 0, 0)
        self.layout_main.addWidget(self.left_panel, 1)
        self.video = VideoView(self.left_panel)
        self.tools = VideoTools(overlay_config, self.video)
        overlay = QHBoxLayout(self.video)
        overlay.setContentsMargins(12, CONTROL_TOP, 12, 10)
        overlay.addWidget(self.tools, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.left.addWidget(self.video, 1)
        self.bottom = voice_card
        self.bottom.setParent(self.left_panel)
        self.left.addWidget(self.bottom)
        self.scroll = SmoothScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        self.column = QWidget()
        self.column.setMinimumWidth(0)
        self.stack = QVBoxLayout(self.column)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.column)
        self.layout_main.addWidget(self.scroll)
        self.cards = {
            "cockpit": Cockpit3DCard(self.column),
            "fatigue_eye": FatigueEyeCard(self.column),
            "behavior": BehaviorCard(self.column),
        }
        self.cards["cockpit"].expandRequested.connect(self.cockpitExpandRequested)
        self.cards["behavior"].feed.eventRequested.connect(self.eventRequested)
        self.cards["behavior"].more.clicked.connect(self.reportRequested)
        for key, weight in (("cockpit", 52), ("fatigue_eye", 20), ("behavior", 28)):
            self.stack.addWidget(self.cards[key], weight)
        self.aspect = CAMERA_ASPECT

    def set_expanded(self, expanded: bool) -> None:
        self.setContentsMargins(*((0, 0, 0, 0) if expanded else (12, 4, 14, 12)))
        self.video.expanded = expanded
        self.tools.set_expanded(expanded)
        self.left_panel.setVisible(True)
        self.video.setVisible(True)
        self.bottom.setVisible(not expanded)
        self.scroll.setVisible(not expanded)
        self.layout_main.setStretch(0, 1)
        self.layout_main.setStretch(1, 0)
        if expanded:
            self.cards["cockpit"].suspend()
        self._fit_camera()

    def set_cockpit_expanded(self, expanded: bool) -> None:
        self.cockpit_expanded = expanded
        self.setContentsMargins(*((0, 0, 0, 0) if expanded else (12, 4, 14, 12)))
        self.left_panel.setVisible(not expanded)
        self.video.setVisible(not expanded)
        self.bottom.setVisible(not expanded)
        self.scroll.setVisible(True)
        self.cards["fatigue_eye"].setVisible(not expanded)
        self.cards["behavior"].setVisible(not expanded)
        self.layout_main.setStretch(0, 0 if expanded else 1)
        self.layout_main.setStretch(1, 1 if expanded else 0)
        self.cards["cockpit"].set_expanded(expanded)
        self._fit_camera()

    def _fit_camera(self) -> None:
        """按预览比例分配两列，放宽右侧 3D 驾驶舱占比并适配窄窗与全屏。"""
        if self.cockpit_expanded:
            self.layout_main.setContentsMargins(0, 0, 0, 0)
            self.layout_main.setSpacing(0)
            self.stack.setSpacing(0)
            self.scroll.setMinimumWidth(0)
            self.scroll.setMaximumWidth(16777215)
            self.layout_main.activate()
            return
        if self.video.expanded:
            # 放大时让返回按钮仍贴着画面边缘。
            x = max(0, round((self.width() - self.height() * self.aspect) / 2))
            y = max(0, round((self.height() - self.width() / self.aspect) / 2))
            self.layout_main.setContentsMargins(x, y, x, y)
            self.video.setMaximumHeight(self.height())
            self.tools.set_narrow(self.width() - 2 * x < 430)
            return
        area = self.contentsRect()
        compact = area.height() < 750
        gap = 10 if compact else 14
        self.layout_main.setSpacing(gap)
        self.left.setSpacing(gap)
        self.stack.setSpacing(6 if self.height() < 530 else 8 if compact else 12)
        for card in self.cards.values():
            card.set_compact(compact)

        # 语音区约占五分之一，最小窗口也能放下标题和三条单行消息。
        voice_height = max(128, round(area.height() / 5))
        frame_height = max(1, area.height() - voice_height - self.left.spacing())
        target = max(220, round(frame_height * self.aspect))
        available = max(1, area.width() - gap)
        # 右侧栏容纳大型 3D 驾驶舱，默认占 36%~45%，窄窗下限 360px。
        min_panel = min(max(360, round(available * .36)), round(available * .45))
        max_panel = max(min_panel, round(available * .45))
        panel = max(min_panel, min(available - target, max_panel))
        width = max(220, min(target, available - panel))
        extra = max(0, available - width - panel)
        self.layout_main.setContentsMargins(extra // 2, 0, extra - extra // 2, 0)
        self.scroll.setFixedWidth(panel)
        self.video.setMaximumHeight(min(frame_height, round(width / self.aspect)))
        self.tools.set_narrow(width < 430)

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_camera()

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
        self.video.update_loading()
        if not self.cockpit_expanded:
            self.video.update()
        if self.video.expanded or not self.isVisible() or self.window().isMinimized():
            return
        if self.cockpit_expanded:
            self.cards["cockpit"].refresh(data)
            return
        for card in self.cards.values():
            card.refresh(data)
