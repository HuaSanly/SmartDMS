"""视频下方的对话区。麦克风只控制对话，状态标签同时反映本地预警播报。"""

from __future__ import annotations

import re

from PyQt6.QtCore import QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, ComboBox, FluentIcon as Icon, LineEdit, MessageBoxBase,
    HorizontalSeparator, SimpleCardWidget, SmoothScrollArea, StrongBodyLabel, SubtitleLabel,
    TransparentToolButton,
)

from .dashboard import line_layout
from .theme import BusyRing, DMSIcon, StatusPill, attach_tooltip, palette
from .voice import VoiceSession, VoiceView


class MicrophoneButton(QToolButton):
    """开关由对话线程的实际状态驱动，只在识别用户语句时呼吸。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.phase = 0.
        self.listening = False
        self.pulse = QTimer(self)
        self.pulse.setInterval(32)
        self.pulse.timeout.connect(self._advance)

    def fit(self, side: int):
        self.setFixedSize(side + 10, side + 10)

    def _advance(self):
        self.phase = (self.phase + self.pulse.interval() / 1400) % 1
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_pulse()

    def hideEvent(self, event):
        self.pulse.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        c = palette()
        center = QPointF(self.rect().center()) + QPointF(.5, .5)
        radius = self.width() / 2 - 6
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if self.listening:
                for offset in (0, .5):
                    phase = (self.phase + offset) % 1
                    color = QColor(c.accent)
                    color.setAlphaF(.6 * (1 - phase))
                    p.setPen(QPen(color, 1.25))
                    r = radius + phase * 5
                    p.drawEllipse(center, r, r)
            on = self.isChecked()
            color = c.accent if on else c.slate
            hover = self.underMouse() or self.hasFocus()
            p.setPen(QPen(QColor(color if hover else c.border), 1))
            p.setBrush(QColor(c.glow if on or self.isDown() else c.idle[1]))
            p.drawEllipse(center, radius, radius)
            icon = Icon.MICROPHONE if on else DMSIcon.MIC_OFF
            size = 16 if radius < 16 else 19
            icon.render(p, QRectF(center.x() - size / 2, center.y() - size / 2, size, size),
                        fill=color)

    def display(self, view: VoiceView) -> None:
        on = view.listening_enabled
        self.setChecked(on)
        self.setEnabled(view.available and view.state != "STOPPING")
        title = "关闭对话" if on else "开启对话"
        self.setAccessibleName(title)
        attach_tooltip(self, title if self.isEnabled() else view.hint or "语音对话不可用")
        self.listening = view.state in ("LISTENING", "TRANSCRIBING")
        self.sync_pulse()
        self.update()

    def sync_pulse(self):
        if self.listening and self.isVisible() and not self.window().isMinimized():
            if not self.pulse.isActive():
                self.pulse.start()
        else:
            self.pulse.stop()


class VoiceSettings(MessageBoxBase):
    """按需枚举输入设备。更改仅应用到当前语音管理器。"""

    def __init__(self, session: VoiceSession, parent: QWidget) -> None:
        super().__init__(parent)
        self.session = session
        self.widget.setFixedWidth(440)
        self.yesButton.setText("应用")
        self.cancelButton.setText("取消")
        self.device = ComboBox(self)
        self.device.addItem("系统默认麦克风", userData=None)
        self.words = LineEdit(self)
        self.note = CaptionLabel("正在获取麦克风列表…", self)
        self.note.setWordWrap(True)
        for item in (SubtitleLabel("语音设置", self), BodyLabel("输入设备", self), self.device,
                     BodyLabel("唤醒词（用逗号分隔）", self), self.words, self.note):
            self.viewLayout.addWidget(item)
        self.ring = BusyRing(self)
        self.viewLayout.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignHCenter)
        self.ring.show()
        self.yesButton.setEnabled(False)
        self.device.setEnabled(False)
        self.status, self.pending = session.settings()
        self.words.setText("，".join(self.status["wake_words"]))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._devices)
        self.timer.start(60)

    def _devices(self) -> None:
        if not self.pending.done():
            return
        self.timer.stop()
        self.ring.hide()
        try:
            devices = self.pending.result()
        except Exception:
            self.note.setText("无法获取麦克风列表，请检查系统录音权限。")
            return
        selected = self.status["microphone"]
        for device in devices:
            self.device.addItem(f'{device["name"]} · {device["host_api"]}', userData=device["id"])
        if selected is not None:
            index = self.device.findData(selected)
            if index < 0:
                self.device.addItem(f"设备 {selected}（不可用）", userData=selected)
                index = self.device.count() - 1
            self.device.setCurrentIndex(index)
        self.device.setEnabled(True)
        self.yesButton.setEnabled(True)
        self.note.setText("使用 2 至 16 个汉字。更改会结束当前对话，仅本次监测有效。")

    def validate(self) -> bool:
        words = [word for word in re.split(r"[,，、\s]+", self.words.text()) if word]
        try:
            self.session.configure(self.device.currentData(), words)
        except (RuntimeError, ValueError) as error:
            self.note.setText(str(error))
            return False
        return True


class VoiceCard(SimpleCardWidget):
    """空闲留白，实时识别原位更新，回复和预警依次追加。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setBorderRadius(10)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.body = QVBoxLayout(self)
        self.body.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.mic = MicrophoneButton(self)
        self.mic.clicked.connect(self._toggle)
        self.status = StatusPill(self)
        self.ring = BusyRing(self)
        self.settings = TransparentToolButton(Icon.SETTING, self)
        attach_tooltip(self.settings, "语音设置")
        self.settings.clicked.connect(self.open_settings)
        self.mode = CaptionLabel(self)
        self.style_label = ""
        heading = line_layout(self.mic, StrongBodyLabel("语音助手", self), self.status, self.ring,
                              None, self.mode, self.settings)
        self.body.addLayout(heading)
        self.body.addWidget(HorizontalSeparator(self))
        self.hint = CaptionLabel(self)
        self.hint.setTextFormat(Qt.TextFormat.PlainText)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        muted = palette().muted
        self.hint.setTextColor(muted, muted)
        self.body.addWidget(self.hint, 1)
        self.scroll = SmoothScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background:transparent;}")
        self.content = QWidget()
        self.lines = QVBoxLayout(self.content)
        self.lines.setContentsMargins(0, 0, 0, 0)
        self.lines.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.content)
        self.scroll.verticalScrollBar().rangeChanged.connect(self._latest)
        self.body.addWidget(self.scroll, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self._compact = True
        self._view = None
        self.session: VoiceSession | None = None
        self.bind(None)

    def bind(self, session: VoiceSession | None) -> None:
        self.session = session
        self.sync_activity()
        if not self.timer.isActive():
            self.refresh()

    def sync_activity(self):
        active = self.isVisible() and not self.window().isMinimized()
        if self.session is not None and active:
            if not self.timer.isActive():
                self.timer.start(60)
            self.refresh()
        else:
            self.timer.stop()
        self.mic.sync_pulse()
        self.ring.sync_animation()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_activity()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _toggle(self, checked: bool) -> None:
        self.mic.setChecked(self._view.listening_enabled)
        if self.session is None:
            return
        try:
            self.session.toggle(checked)
        except RuntimeError as error:
            self.mic.setToolTip(str(error))
        self.refresh()

    def set_style(self, style):
        if style != self.style_label:
            self.style_label = style
            self._update_mode()

    def _update_mode(self):
        mode = self._view.mode if self._view else ""
        text = " · ".join(filter(None, (mode, self.style_label))) if mode else ""
        if self.width() < 470:
            text = mode
        self.mode.setText(text)
        self.mode.setToolTip(text)
        self.mode.setVisible(bool(text) and self.width() >= 350)

    def open_settings(self) -> bool:
        if self.session is None or not self.session.enabled:
            return False
        try:
            box = VoiceSettings(self.session, self.window())
        except RuntimeError as error:
            self.settings.setToolTip(str(error))
            return False
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()
        return True

    def refresh(self) -> None:
        view = self.session.read() if self.session is not None else VoiceView()
        if self._view == view:
            return
        old, self._view = self._view, view
        self._update_mode()
        self.status.set_status(view.title, view.tone)
        self.ring.setVisible(view.state in (
            "STARTING", "WAITING_LLM", "SYNTHESIZING", "RESETTING",
        ))
        if not view.available:
            self.hint.setText(view.hint or "语音对话暂不可用")
        elif not view.listening_enabled:
            self.hint.setText("点击左侧麦克风开启对话")
        else:
            self.hint.setText("请说出唤醒词开始对话" if view.state == "IDLE" else view.title)
        self.hint.setVisible(not view.messages)
        self.scroll.setVisible(bool(view.messages))
        attach_tooltip(self.status, view.hint)
        self.settings.setEnabled(view.available)
        self.mic.display(view)
        if old is None or old.messages != view.messages:
            self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 先留足提问、回答和预警三行，再随卡片高度增加行距。
        self._update_mode()
        height = self.height()
        self._compact = height < 170
        if self._compact:
            side, x, y, gap, line_gap = 28, 14, 5, 3, 2
        elif height < 195:
            side, x, y, gap, line_gap = 32, 16, 6, 4, 4
        else:
            side, x, y, gap, line_gap = 36, 18, 11, 8, 6
        self.mic.fit(side)
        self.settings.setFixedSize(side, side)
        self.body.setContentsMargins(x, y, x, y)
        self.body.setSpacing(gap)
        self.lines.setSpacing(line_gap)
        self._render()

    def _render(self) -> None:
        small = self._compact
        messages = self._view.messages
        while self.lines.count() > len(messages):
            self.lines.takeAt(self.lines.count() - 1).widget().deleteLater()
        for index, (role, text) in enumerate(messages):
            key = (role, small)
            if index < self.lines.count():
                row = self.lines.itemAt(index).widget()
                if row.key == key:
                    if row.text.text() != text:
                        row.text.setText(text)
                    continue
                self.lines.takeAt(index).widget().deleteLater()
            self.lines.insertWidget(index, MessageRow(role, text, small))
        self._latest()

    def _latest(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())


class MessageRow(QFrame):
    def __init__(self, role, text, small):
        super().__init__()
        self.key = role, small
        self.tone = {"我": "idle", "预警": "danger"}.get(role, "normal")
        name = StrongBodyLabel(role, self)
        name.setFixedWidth(32 if small else 40)
        fg = palette().colors(self.tone)[0]
        name.setTextColor(fg, fg)
        self.text = BodyLabel(self)
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setText(text)
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = line_layout(name, self.text)
        row.setContentsMargins(12, 3, 10, 3)
        row.setStretch(1, 1)
        self.setLayout(row)
        effect = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(effect)
        self.fade = QPropertyAnimation(effect, b"opacity", self)
        self.fade.setDuration(180)
        self.fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.fade.setStartValue(0.)
        self.fade.setEndValue(1.)
        self.fade.finished.connect(self._finish_fade)
        self.fade.start()

    def _finish_fade(self):
        self.setGraphicsEffect(None)
        self.fade.deleteLater()

    def paintEvent(self, event):
        c = palette()
        color, fill = c.colors(self.tone)
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setOpacity(.7)
            p.setBrush(QColor(c.glow if self.tone == "normal" else fill))
            p.drawRoundedRect(self.rect(), 6, 6)
            if self.tone == "danger":
                p.setOpacity(1.)
                p.setBrush(QColor(color))
                p.drawRoundedRect(0, 3, 3, self.height() - 6, 1.5, 1.5)
