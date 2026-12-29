"""会话档案、行程报告和桌面设置。"""

from __future__ import annotations

import csv
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QSizePolicy, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    AvatarWidget, BodyLabel, CaptionLabel, FluentIcon as Icon, InfoBar, InfoBarPosition,
    LineEdit, PrimaryPushButton, PushButton, SegmentedWidget, SettingCard, SettingCardGroup,
    SimpleCardWidget, SmoothScrollArea, StrongBodyLabel, SubtitleLabel, SwitchSettingCard,
    TableWidget, TitleLabel,
)

from identity.enrollment import STYLES
from identity.paths import DriverPaths
from interaction.deepseek import local_api_key
from interaction.library import VoiceLibrary
from utils import get_module_config, is_module_enabled, resolve_path

from .history import HistoryPane, basis_text
from .session import LABELS, Event, number
from .theme import (
    DMSIcon, StatusPill, load_mica_enabled, palette, save_mica_enabled, tabular_font,
)


class Page(SmoothScrollArea):
    def __init__(self, title, subtitle, parent):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        view = QWidget()
        self.setWidget(view)
        outer = QHBoxLayout(view)
        outer.setContentsMargins(36, 20, 36, 32)
        column = QWidget(view)
        column.setMaximumWidth(960)
        outer.addWidget(column, 1)
        outer.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.body = QVBoxLayout(column)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(16)
        self.body.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.body.addWidget(TitleLabel(title, self))
        self.description = CaptionLabel(subtitle, self)
        self.description.setWordWrap(True)
        self.body.addWidget(self.description)

    def group(self, title):
        group = SettingCardGroup(title)
        self.body.addWidget(group)
        return group

    def notify(self, action, title, message=""):
        action(title, message, duration=2600, position=InfoBarPosition.TOP_RIGHT,
               parent=getattr(self.window(), 'stackedWidget', self.window()))


class ProfilePage(Page):
    setupRequested = pyqtSignal(str)
    renamed = pyqtSignal(str)

    def __init__(self, parent, params=None):
        super().__init__("驾驶员", "身份确认后自动加载个人基线、语音与座舱偏好。", parent)
        self.database = DriverPaths.from_config(params or {}).database
        self.nickname = ""
        self._last = None
        self.voice_style = "neutral"
        self._future = None
        card = SimpleCardWidget(self)
        hero = QVBoxLayout(card)
        hero.setContentsMargins(22, 18, 22, 16)
        hero.setSpacing(14)
        row = QHBoxLayout()
        row.setSpacing(18)
        hero.addLayout(row)
        self.avatar = AvatarWidget(card)
        self.avatar.setRadius(34)
        glow = QColor(palette().glow)
        self.avatar.setBackgroundColor(glow, glow)
        row.addWidget(self.avatar)
        details = QVBoxLayout()
        heading = QHBoxLayout()
        self.name = self.display_name = SubtitleLabel(card)
        self.name.setWordWrap(True)
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.status = StatusPill(card)
        heading.addWidget(self.name)
        heading.addWidget(self.status)
        heading.addStretch()
        details.addLayout(heading)
        self.subtitle = CaptionLabel(card)
        details.addWidget(self.subtitle)
        row.addLayout(details, 1)
        self.primary = PrimaryPushButton(card)
        self.manage = PushButton(card)
        self.primary.clicked.connect(lambda: self.setupRequested.emit(self.action))
        self.manage.clicked.connect(lambda: self.setupRequested.emit("manage"))
        row.addWidget(self.primary)
        row.addWidget(self.manage)
        self.hint = CaptionLabel(card)
        self.hint.setWordWrap(True)
        hero.addWidget(self.hint)
        self.body.addWidget(card)

        self.guest_section = QWidget()
        guest = QVBoxLayout(self.guest_section)
        guest.setContentsMargins(0, 0, 0, 0)
        guest.setSpacing(16)
        self.body.addWidget(self.guest_section)
        self.guest_group = SettingCardGroup("访客会话")
        guest.addWidget(self.guest_group)
        self.guest_row = SettingCard(Icon.EDIT, "本次会话昵称", "限 12 个字符，仅本次监测有效。")
        self.nickname_input = LineEdit(self.guest_row)
        self.nickname_input.setMaxLength(12)
        self.nickname_input.setPlaceholderText("访客模式")
        self.nickname_input.setMinimumWidth(130)
        self.nickname_input.setMaximumWidth(210)
        apply = PrimaryPushButton("应用昵称", self.guest_row)
        self.guest_row.hBoxLayout.addWidget(self.nickname_input)
        self.guest_row.hBoxLayout.addSpacing(10)
        self.guest_row.hBoxLayout.addWidget(apply)
        self.guest_row.hBoxLayout.addSpacing(16)
        self.guest_group.addSettingCard(self.guest_row)
        self.nickname_input.returnPressed.connect(self.apply_nickname)
        apply.clicked.connect(self.apply_nickname)

        self.guest_group.setFixedHeight(self.guest_group.height())
        self.library = SimpleCardWidget()
        library = QVBoxLayout(self.library)
        library.setContentsMargins(20, 16, 20, 16)
        library.addWidget(StrongBodyLabel("本机档案库状态"))
        self.library_hint = BodyLabel()
        self.library_hint.setWordWrap(True)
        library.addWidget(self.library_hint)
        guest.addWidget(self.library)
        self.driver_section = QWidget()
        self.body.addWidget(self.driver_section)
        cards = QVBoxLayout(self.driver_section)
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setSpacing(16)
        self.values = {}
        for title, fields in (
            ("个人基线看板", (("ear", "EAR 闭眼基线"), ("pose", "正视头姿基线"),
                            ("blink", "眨眼率基线"), ("source", "基线来源与版本"), ("learn", "稳定驾驶自动学习"))),
            ("交互与座舱偏好", (("style", "播报风格"), ("assist", "风险解除后主动跟进"),
                               ("seat", "座椅位置"), ("temperature", "空调温度"))),
        ):
            panel = SimpleCardWidget()
            grid = QGridLayout(panel)
            grid.setContentsMargins(22, 18, 22, 20)
            grid.setVerticalSpacing(12)
            grid.setHorizontalSpacing(22)
            grid.addWidget(SubtitleLabel(title), 0, 0, 1, 3)
            columns = (len(fields) + 1) // 2
            for i, (key, label) in enumerate(fields):
                cell = QVBoxLayout()
                cell.setSpacing(5)
                cell.addWidget(CaptionLabel(label))
                value = StatusPill() if key == "learn" else StrongBodyLabel()
                self.values[key] = value
                if key == "style":
                    sample = QHBoxLayout()
                    sample.addWidget(value)
                    self.preview = PushButton("试听")
                    self.preview.clicked.connect(self._preview)
                    sample.addWidget(self.preview)
                    sample.addStretch()
                    cell.addLayout(sample)
                else:
                    cell.addWidget(value)
                grid.addLayout(cell, 1 + i // columns, i % columns)
                grid.setColumnStretch(i % columns, 1)
            cards.addWidget(panel)
        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._check_preview)
        self.body.addStretch()
        self.set_available(True, live=False)
        self.show_driver(None)

    def _preview(self):
        try:
            self._future = self.window().voice.session.preview(self.voice_style)
        except (AttributeError, RuntimeError, ValueError, OSError):
            self.notify(InfoBar.warning, "暂时无法试听", "请启用语音提醒并检查播放设备。")
            return
        self.preview.setEnabled(False)
        self.preview_timer.start(100)

    def _check_preview(self):
        if not self._future.done():
            return
        self.preview_timer.stop()
        self.preview.setEnabled(True)
        if self._future.cancelled() or self._future.exception() or not self._future.result():
            self.notify(InfoBar.warning, "试听未完成", "请检查播放设备，安全提醒会优先播放。")

    def refresh_library(self):
        count = 0
        try:
            if self.database.is_file():
                with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
                    count = db.execute("SELECT COUNT(*) FROM identity_profiles").fetchone()[0]
        except (sqlite3.Error, OSError):
            self.library_hint.setText("暂时无法读取档案数量，请稍后重试。")
            return
        self.library_hint.setText(
            f"本机已注册 {count} 位驾驶员。正视摄像头即可自动识别，停车后可注册新驾驶员。"
            if count else "本机尚未注册驾驶员档案。停车后点击右上角“注册驾驶员”创建个人基线。")

    def set_available(self, enabled, *, live):
        self.primary.setEnabled(enabled and live)
        self.manage.setEnabled(enabled and live)
        self.hint.setText("请停车后操作。管理档案会结束当前行程，返回后自动重新开始监测。"
                          if live else "请切换到摄像头并停车后管理档案。")

    def apply_nickname(self):
        if self.guest_group.isHidden():
            return
        self.nickname = self.nickname_input.text().strip()
        self._last = (None, False, self.nickname)
        display = self.nickname or "访客模式"
        self.name.setText(display)
        self.avatar.setText(display[0])
        self.renamed.emit(display)
        self.notify(InfoBar.success, "已更新会话昵称", display)

    def clear_nickname(self):
        self._last = None
        self.nickname = ""
        self.nickname_input.clear()

    def show_driver(self, profile, *, pending=False):
        if self._last == (profile, pending, self.nickname):
            return
        if profile or pending:
            self.clear_nickname()
        self._last = (dict(profile) if profile else None, pending, self.nickname)
        self.guest_section.setVisible(not profile)
        self.guest_group.setVisible(not profile and not pending)
        self.driver_section.setVisible(bool(profile))
        self.action = "calibrate" if profile else "enroll"
        self.primary.setText("重新校准" if profile else "注册驾驶员")
        self.manage.setText("管理档案" if profile else "管理已有档案")
        if not profile:
            display = "身份待确认" if pending else self.nickname or "访客模式"
            self.name.setText(display)
            self.avatar.setText("?" if pending else display[0])
            self.status.set_status("识别中…" if pending else "访客 · 默认参数", "idle")
            self.subtitle.setText("正在确认身份，暂用默认参数。" if pending else "当前使用系统默认基线。")
            self.refresh_library()
            return
        display = profile.get("name") or "已识别驾驶员"
        self.name.setText(display)
        self.avatar.setText(display[0])
        self.subtitle.setText("已加载本机档案与座舱偏好")
        source = profile.get("calibration_source")
        version = profile.get("calibration_version")
        calibrated = profile.get("ear_base") is not None
        self.status.set_status("个人基线生效" if calibrated else "默认参数", "normal" if calibrated else "idle")
        origin = "默认参数"
        if calibrated:
            origin = "5 秒姿态校准" if source == "perception" else "个人校准"
            if version:
                origin = f"稳定驾驶学习 v{str(version).lstrip('v')}"
        self.values["source"].setText(origin)
        self.values["ear"].setText(number(profile.get("ear_base"), ".3f"))
        pitch = number(profile.get("pitch_base"), ".1f", "°")
        yaw = number(profile.get("yaw_base"), ".1f", "°")
        self.values["pose"].setText(f"俯仰 {pitch}   偏航 {yaw}")
        self.values["blink"].setText(number(profile.get("blink_rate_base"), "g", " 次/分"))
        extra = profile.get("extra_params") or {}
        learn = profile.get("learn_baseline", extra.get("learn_baseline", False))
        self.values["learn"].set_status("已开启" if learn else "未开启", "normal" if learn else "idle")
        self.voice_style = profile.get("voice_style") or "neutral"
        if self.voice_style not in STYLES:
            self.voice_style = "neutral"
        self.values["style"].setText(STYLES[self.voice_style][0])
        assist = profile.get("post_alert_assist", extra.get("post_alert_assist", True))
        self.values["assist"].setText("已开启" if assist else "已关闭")
        seat = profile.get("seat_position_pct")
        self.values["seat"].setText(number(seat, "g", "%") if seat is not None else "未设置")
        temperature = profile.get("cabin_temperature_c")
        self.values["temperature"].setText(number(temperature, "g", " °C") if temperature is not None else "未设置")


class ReportPage(Page):
    def __init__(self, parent, params=None):
        super().__init__("行程复盘", "本次行程保留最近 500 条监测事件。换驾或重启监测后重新统计。", parent)
        self.body.setAlignment(Qt.AlignmentFlag(0))
        self.live_hint = self.description.text()
        self.tabs = SegmentedWidget()
        self.tabs.addItem("live", "本次行程")
        self.tabs.addItem("history", "历史与复盘")
        self.tabs.setFixedWidth(280)
        self.tabs.setCurrentItem("live")
        self.body.addWidget(self.tabs)
        self.live = QWidget()
        body = QVBoxLayout(self.live)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        self.body.addWidget(self.live, 1)
        self.history = HistoryPane(DriverPaths.from_config(params or {}), self)
        self.history.hide()
        self.body.addWidget(self.history, 1)
        self.tabs.currentItemChanged.connect(self._tab_changed)
        self.count = -1
        self.items = ()
        self.filtered = ()
        row = QHBoxLayout()
        row.setSpacing(12)
        self.total = StrongBodyLabel(self)
        self.severe = StrongBodyLabel(self)
        danger = palette().danger[0]
        self.severe.setTextColor(danger, danger)
        self.driver = StrongBodyLabel("访客模式")
        self.driver.setTextFormat(Qt.TextFormat.PlainText)
        self.driver.setMaximumWidth(132)
        for field in (self.total, self.severe, self.driver):
            chip = SimpleCardWidget(self)
            inner = QHBoxLayout(chip)
            inner.setContentsMargins(14, 8, 14, 8)
            if field is self.driver:
                inner.addWidget(CaptionLabel("当前驾驶员"))
            inner.addWidget(field)
            row.addWidget(chip)
        row.addStretch()
        self.filter = SegmentedWidget(self)
        self.filter.addItem("all", "全部")
        self.filter.addItem("severe", "仅高危")
        self.filter.setCurrentItem("all")
        self.filter.currentItemChanged.connect(self._populate)
        self.filter.setFixedWidth(174)
        row.addWidget(self.filter)
        self.export = PrimaryPushButton(Icon.SAVE, "导出 CSV", self)
        self.export.clicked.connect(self.save)
        row.addWidget(self.export)
        body.addLayout(row)
        strip = SimpleCardWidget()
        detail = QVBoxLayout(strip)
        detail.setContentsMargins(18, 10, 18, 12)
        detail.setSpacing(4)
        self.detail_title = StrongBodyLabel("触发依据")
        self.detail = BodyLabel("点击任意事件查看触发依据")
        self.detail_title.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        detail.addWidget(self.detail_title)
        detail.addWidget(self.detail)
        body.addWidget(strip)
        self.table = TableWidget(self)
        self.table.setBorderVisible(True)
        self.table.setBorderRadius(8)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["首次确认时间", "监测事件", "持续时间（秒）", "级别"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header = self.table.horizontalHeader()
        for column, width in ((0, 208), (2, 148), (3, 96)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, width)
        self.table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(215)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.table.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(TableWidget.SelectionMode.SingleSelection)
        body.addWidget(self.table, 1)
        self.empty = BodyLabel(self)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setMinimumHeight(180)
        self.empty.setMaximumHeight(280)
        body.addWidget(self.empty, 1)
        self.table.itemSelectionChanged.connect(self._detail)
        self.refresh((), 0)

    def set_driver(self, profile, display):
        name = display if profile else "访客模式"
        self.history.set_owner(profile.get("user_id") if profile else None)
        if name == self.driver.toolTip():
            return
        self.driver.setToolTip(name)
        self.driver.setText(self.driver.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 130))

    def _tab_changed(self, key):
        self.description.setText(self.live_hint if key == "live" else "浏览本机已保存的行程，按事件编号查询风险和提醒原因。")
        self.live.setVisible(key == "live")
        self.history.setVisible(key == "history")
        if key == "history":
            self.history.scan()
        self.verticalScrollBar().setValue(0)

    def _detail(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self.filtered):
            self.detail_title.setText("触发依据")
            self.detail.setText("点击任意事件查看触发依据")
            return
        event = self.filtered[rows[0].row()]
        self.detail_title.setText(f"{LABELS.get(event.label, event.label)} · 触发依据")
        self.detail.setText(basis_text({"level": 2 if event.severe else 1, "decision_basis": event.basis}))


    def refresh(self, items: tuple[Event, ...], count: int):
        if self.items == items and self.count == count:
            return
        self.count = count
        self.items = items
        self.total.setText(f"总事件数    {count}")
        self.severe.setText(f"高危事件    {sum(e.severe for e in items)}")
        self.severe.setToolTip("按当前保留的记录统计")
        self._populate()

    def _populate(self):
        severe_only = self.filter.currentRouteKey() == "severe"
        events = tuple(e for e in self.items if e.severe) if severe_only else self.items
        rows = self.table.selectionModel().selectedRows()
        selected = self.filtered[rows[0].row()] if rows and rows[0].row() < len(self.filtered) else None
        self.export.setEnabled(bool(events))
        self.table.setVisible(bool(events))
        self.empty.setVisible(not events)
        self.empty.setText("暂无高危事件" if severe_only else "暂无监测事件")
        self.table.setRowCount(len(events))
        for index, event in enumerate(events):
            old = self.filtered[index] if index < len(self.filtered) else None
            if event == old:
                continue
            if old and (old.timestamp, old.label, old.severe) == (event.timestamp, event.label, event.severe):
                self.table.item(index, 2).setText(f"{event.duration:.2f}")
                continue
            for column, value in enumerate(self.values(event)):
                item = self.table.item(index, column)
                if item is None:
                    item = QTableWidgetItem()
                    if column in (0, 2):
                        item.setFont(tabular_font(14))
                    self.table.setItem(index, column, item)
                if item.text() != value:
                    item.setText(value)
                if column == 3:
                    item.setForeground(QColor(palette().danger[0] if event.severe else palette().slate))
        self.filtered = events
        if selected:
            if rows[0].row() >= len(events) or (events[rows[0].row()].timestamp, events[rows[0].row()].label) != (
                    selected.timestamp, selected.label):
                self.table.clearSelection()
                self._select_event(selected)
        self._detail()

    def locate(self, event):
        self.tabs.setCurrentItem("live")
        self.filter.setCurrentItem("all")
        self._select_event(event)
        QTimer.singleShot(0, lambda: self.ensureWidgetVisible(self.detail, 0, 24))

    def _select_event(self, event):
        for index, item in enumerate(self.filtered):
            if (item.timestamp, item.label) == (event.timestamp, event.label):
                self.table.selectRow(index)
                self.table.scrollToItem(self.table.item(index, 0))
                break

    @staticmethod
    def values(event):
        stamp = datetime.fromtimestamp(event.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        return (stamp, LABELS.get(event.label, event.label), f"{event.duration:.2f}",
                "高危" if event.severe else "一般")

    def save(self):
        items = self.filtered
        target, _ = QFileDialog.getSaveFileName(self, "导出事件", "Smart-DMS.csv", "CSV (*.csv)")
        if not target:
            return
        try:
            with Path(target).open("w", encoding="utf-8-sig", newline="") as file:
                output = csv.writer(file)
                output.writerow(["首次确认时间", "监测事件", "持续时间（秒）", "级别"])
                output.writerows(self.values(event) for event in items)
            self.notify(InfoBar.success, "导出成功", Path(target).name)
        except (OSError, csv.Error) as error:
            self.notify(InfoBar.error, "导出失败", str(error))


class SettingsPage(Page):
    modulesRequested = pyqtSignal(dict)
    voiceSettingsRequested = pyqtSignal()
    handoverRequested = pyqtSignal()
    micaChanged = pyqtSignal(bool)

    def __init__(self, parent, params):
        super().__init__("系统设置", "模块开关仅本次运行有效。应用更改后将重新打开当前视频源。", parent)
        detection = self.group("监测与核心模块")
        self.modules = {}
        for key, icon, label, detail in (
            ("head_tracker", DMSIcon.HEAD, "人脸与头部姿态", "定位驾驶员，为眼嘴检测提供人脸区域。"),
            ("eye_tracker", Icon.VIEW, "眼嘴状态与眨眼统计", "依赖头部追踪，计算 EAR、MAR 和 PERCLOS。"),
            ("gaze_enabled", Icon.SEARCH, "ONNX 视线估计", "依赖眼嘴检测，估计视线落点与偏离方向。"),
            ("behavior_tracker", Icon.CAR, "异常行为检测", "识别驾驶行为，关闭上游模块会限制部分识别能力。"),
            ("decision", Icon.VIEW, "疲劳与综合风险决策", "综合行为与疲劳状态，判断风险等级。"),
            ("identity", Icon.PEOPLE, "驾驶员身份识别", "识别本机已注册驾驶员并加载个人偏好。"),
            ("storage", Icon.FOLDER, "行程记录与本地报告存储", "结束监测时保存行程报告和驾驶记忆。"),
        ):
            checked = (get_module_config("eye_tracker", params).get(key, True)
                       if key == "gaze_enabled" else is_module_enabled(key, params))
            card = SwitchSettingCard(icon, label, detail, parent=detection)
            card.setChecked(checked)
            self.modules[key] = card
            detection.addSettingCard(card)
        audio = self.group("语音与交互")
        interaction = get_module_config("interaction", params)
        for key, title, detail, checked in (
            ("interaction", "语音提醒与对话总开关", "管理本地风险播报与语音对话。", is_module_enabled("interaction", params)),
            ("post_alert_assist", "风险解除后主动跟进", "安全提醒结束且风险解除后，主动询问一次。",
             interaction.get("post_alert_assist", False)),
        ):
            card = SwitchSettingCard(Icon.MICROPHONE, title, detail)
            card.setChecked(checked)
            self.modules[key] = card
            audio.addSettingCard(card)
        root = resolve_path(interaction.get("library_root") or "interaction/voice_library")
        try:
            library = VoiceLibrary(root).get_current_library() or "未安装"
        except (OSError, ValueError, TypeError, AttributeError):
            library = "索引暂不可用"
        self._directory(audio, "本地语音库", root, "打开目录", library)
        mic = SettingCard(Icon.MICROPHONE, "麦克风与唤醒词", "调整当前监测会话的输入设备和唤醒词。")
        self.voice_settings = self._button(mic, "语音设置")
        self.voice_settings.clicked.connect(self.voiceSettingsRequested)
        audio.addSettingCard(mic)
        actions = QHBoxLayout()
        self.note = CaptionLabel(self)
        self.note.setWordWrap(True)
        self.apply_modules = PrimaryPushButton(Icon.SYNC, "应用并重启监测", self)
        self.apply_modules.clicked.connect(self._apply_modules)
        actions.addWidget(self.note, 1)
        actions.addWidget(self.apply_modules)
        self.body.addLayout(actions)
        self._applied = None
        for card in self.modules.values():
            card.checkedChanged.connect(self._dependencies)
        self._dependencies()

        storage = self.group("存储与隐私")
        paths = DriverPaths.from_config(params)
        self._directory(storage, "身份档案库", paths.database, "打开所在目录", directory=paths.database.parent)
        self._directory(storage, "行程报告目录", paths.reports, "打开所在目录")
        cloud = ("已检测到本地 API Key（默认离线，仅停车手动授权后使用）" if local_api_key()
                 else "未配置 DEEPSEEK_API_KEY（当前完全本地离线运行）")
        storage.addSettingCard(SettingCard(Icon.INFO, "云端问答状态", cloud))
        appearance = self.group("外观与演示工具")
        self.mica = SwitchSettingCard(Icon.TRANSPARENT, "云母效果", "在 Windows 11 上透出桌面背景色。")
        self.mica.setChecked(load_mica_enabled())
        self.mica.checkedChanged.connect(self._change_mica)
        appearance.addSettingCard(self.mica)
        demo = SettingCard(Icon.CAR, "换驾模拟测试（A → B → A）", "停车并连接摄像头后使用，退出测试时清理临时档案。")
        self.handover = self._button(demo, "开始换驾测试")
        self.handover.clicked.connect(self.handoverRequested)
        self.set_handover_available(False, live=False)
        appearance.addSettingCard(demo)
        for group in (detection, audio, storage, appearance):
            group.setFixedHeight(group.height())
        self.body.addStretch()

    def set_handover_available(self, enabled, *, live):
        self.handover.setEnabled(enabled and live)

    @staticmethod
    def _button(card, text):
        button = PushButton(text, card)
        card.hBoxLayout.addWidget(button)
        card.hBoxLayout.addSpacing(16)
        return button

    def _directory(self, group, title, path, text, library="", *, directory=None):
        card = SettingCard(Icon.FOLDER, title, " ", parent=group)
        button = self._button(card, text)
        detail = f"{library} · {path}" if library else str(path)
        card.contentLabel.setTextFormat(Qt.TextFormat.PlainText)
        card.contentLabel.setText(card.contentLabel.fontMetrics().elidedText(detail, Qt.TextElideMode.ElideMiddle, 500))
        card.setToolTip(detail)
        button.clicked.connect(lambda: self._open(directory or path))
        group.addSettingCard(card)

    def _open(self, directory):
        if not directory.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory))):
            self.notify(InfoBar.warning, "目录暂不可用", str(directory))

    def _change_mica(self, enabled):
        save_mica_enabled(enabled)
        self.micaChanged.emit(enabled)

    def _selection(self):
        return {key: card.isEnabled() and card.isChecked() for key, card in self.modules.items()}

    def _dependencies(self):
        head = self.modules["head_tracker"].isChecked()
        eyes = self.modules["eye_tracker"]
        eyes.setEnabled(head)
        self.modules["gaze_enabled"].setEnabled(head and eyes.isChecked())
        self.modules["post_alert_assist"].setEnabled(self.modules["interaction"].isChecked())
        current = self._selection()
        if self._applied is None:
            self._applied = current
        self.apply_modules.setEnabled(current != self._applied)
        prefix = "有未应用的更改。 " if current != self._applied else ""
        self.note.setText(prefix + "重启会清空本次行程列表，请先导出所需记录。设置仅本次运行有效。")

    def _apply_modules(self):
        self._applied = self._selection()
        self._dependencies()
        self.modulesRequested.emit(self._applied)
