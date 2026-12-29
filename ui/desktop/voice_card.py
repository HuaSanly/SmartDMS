"""视频下方的对话区。麦克风只控制对话，状态标签同时反映本地预警播报。"""

from __future__ import annotations

import re

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, ComboBox, FluentIcon as Icon, LineEdit, MessageBoxBase,
    SimpleCardWidget, SmoothScrollArea, SubtitleLabel, TransparentToolButton,
)

from .dashboard import badge, label, line_layout, symbol
from .graphics import CENTER, INK, SLATE, TEAL, icon_pixmap
from .voice import VoiceSession, VoiceView


class MicrophoneButton(QToolButton):
    """开关由对话线程的实际状态驱动，只在识别用户语句时呼吸。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.effect = QGraphicsOpacityEffect(self)
        self.effect.setOpacity(1)
        self.setGraphicsEffect(self.effect)
        self.pulse = QPropertyAnimation(self.effect, b"opacity", self)
        self.pulse.setDuration(1500)
        self.pulse.setStartValue(1.0)
        self.pulse.setKeyValueAt(.5, .55)
        self.pulse.setEndValue(1.0)
        self.pulse.setLoopCount(-1)
        self.pulse.setEasingCurve(QEasingCurve.Type.InOutSine)

    def fit(self, side: int) -> None:
        self.setFixedSize(side, side)
        self.setIconSize(QSize(16, 16) if side < 32 else QSize(19, 19))
        self.setStyleSheet(f"""
            QToolButton {{border:1px solid transparent; border-radius:{side // 2}px; background:#e9eff6;}}
            QToolButton:checked {{background:#d9f6f5;}}
            QToolButton:hover, QToolButton:focus {{border-color:#65c9c7;}}
            QToolButton:pressed {{background:#bcece9;}}
        """)

    def display(self, view: VoiceView) -> None:
        on = view.listening_enabled
        self.setChecked(on)
        self.setEnabled(view.available and view.state != "STOPPING")
        title = "关闭对话" if on else "开启对话"
        self.setAccessibleName(title)
        self.setToolTip(title if self.isEnabled() else view.hint or "语音对话不可用")
        self.setIcon(QIcon(icon_pixmap(Icon.MICROPHONE, TEAL) if on else icon_pixmap("mic_off", SLATE)))
        if view.state == "LISTENING":
            if self.pulse.state() != QPropertyAnimation.State.Running:
                self.pulse.start()
        else:
            self.pulse.stop()
            self.effect.setOpacity(1)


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
        self.setBorderRadius(16)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.body = QVBoxLayout(self)
        self.body.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.mic = MicrophoneButton(self)
        self.mic.clicked.connect(self._toggle)
        self.status = label()
        self.settings = TransparentToolButton(QIcon(icon_pixmap(Icon.SETTING, SLATE)), self)
        self.settings.setAccessibleName("语音设置")
        self.settings.setToolTip("语音设置")
        self.settings.clicked.connect(self._settings)
        self.heading = line_layout(self.mic, label("语音助手", 16, INK, True), self.status,
                                   None, self.settings)
        self.body.addLayout(self.heading)
        line = QFrame(self)
        line.setFixedHeight(1)
        line.setStyleSheet("background:#dbe6f2;")
        self.body.addWidget(line)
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
        if session is None:
            self.timer.stop()
        else:
            self.timer.start(60)
        self.refresh()

    def _toggle(self, checked: bool) -> None:
        self.mic.setChecked(self._view.listening_enabled)
        if self.session is None:
            return
        try:
            self.session.toggle(checked)
        except RuntimeError as error:
            self.mic.setToolTip(str(error))
        self.refresh()

    def _settings(self) -> None:
        if self.session is None:
            return
        try:
            box = VoiceSettings(self.session, self.window())
        except RuntimeError as error:
            self.settings.setToolTip(str(error))
            return
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def refresh(self) -> None:
        view = self.session.read() if self.session is not None else VoiceView()
        if self._view == view:
            return
        old, self._view = self._view, view
        badge(self.status, view.title, view.tone)
        self.status.setToolTip(view.hint)
        self.settings.setEnabled(view.available)
        self.mic.display(view)
        if old is None or old.messages != view.messages:
            self._render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # 先留足提问、回答和预警三行，再随卡片高度增加行距。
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
                    row.text.setText(text)
                    continue
                self.lines.takeAt(index).widget().deleteLater()
            self.lines.insertWidget(index, MessageRow(role, text, small))
        self._latest()

    def _latest(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())


class MessageRow(QFrame):
    def __init__(self, role: str, text: str, small: bool) -> None:
        super().__init__()
        self.key = role, small
        color, fill = {"我": (SLATE, "#e9eff8"), "小安": (TEAL, "#d9f6f5"),
                       "预警": ("#c82e40", "#ffdfe2")}[role]
        if role == "预警":
            self.setObjectName("alert")
            self.setStyleSheet("#alert {background:#ffedef;border-radius:7px;}")
        icon = symbol(Icon.PEOPLE if role == "我" else Icon.VOLUME, 13 if small else 16, color)
        side = 22 if small else 32
        icon.setFixedSize(side, side)
        icon.setAlignment(CENTER)
        icon.setStyleSheet(f"background:{fill};border-radius:{side // 2}px;")
        name = label(role, 13 if small else 14, color, True)
        name.setFixedWidth(34 if small else 38)
        self.text = label(text, 14 if small else 16, color if role == "预警" else INK, role != "我")
        self.text.setWordWrap(True)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row = line_layout(icon, name, self.text)
        row.setContentsMargins(6, 2, 8, 2)
        row.setSpacing(9 if small else 13)
        row.setStretch(2, 1)
        self.setLayout(row)
