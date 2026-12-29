"""会话档案、行程报告和桌面设置。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    AvatarWidget, BodyLabel, CaptionLabel, FluentIcon as Icon, InfoBar, InfoBarPosition,
    LineEdit, PrimaryPushButton, SegmentedWidget, SettingCard, SettingCardGroup, SimpleCardWidget,
    SmoothScrollArea, StrongBodyLabel, SubtitleLabel, SwitchSettingCard, TableWidget,
    TitleLabel,
)

from utils import get_module_config, is_module_enabled

from .session import LABELS, Event
from .theme import (
    DMSIcon, load_mica_enabled, palette, save_mica_enabled, tabular_font,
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
        self.body.addWidget(CaptionLabel(subtitle, self))

    def group(self, title):
        group = SettingCardGroup(title)
        self.body.addWidget(group)
        return group

    def notify(self, action, title, message=""):
        action(title, message, duration=2600, position=InfoBarPosition.TOP_RIGHT,
               parent=self.window().stackedWidget)


class ProfilePage(Page):
    renamed = pyqtSignal(str)

    def __init__(self, parent):
        super().__init__("驾驶员档案", "管理本次监测使用的驾驶员信息。", parent)
        card = SimpleCardWidget(self)
        row = QHBoxLayout(card)
        row.setContentsMargins(24, 24, 24, 24)
        row.setSpacing(22)
        self.avatar = AvatarWidget(card)
        self.avatar.setRadius(48)
        glow = QColor(palette().glow)
        self.avatar.setBackgroundColor(glow, glow)
        self.avatar.setText("访")
        row.addWidget(self.avatar)
        details = QVBoxLayout()
        details.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.display_name = SubtitleLabel("访客模式", card)
        self.display_name.setTextFormat(Qt.TextFormat.PlainText)
        details.addWidget(self.display_name)
        details.addWidget(CaptionLabel("默认头姿与视线基线 · 会话级配置", card))
        row.addLayout(details, 1)
        self.body.addWidget(card)
        group = self.group("会话信息")
        nickname = SettingCard(Icon.EDIT, "驾驶员昵称", "限 12 个字符，关闭客户端后清除。")
        self.name = LineEdit(nickname)
        self.name.setMaxLength(12)
        self.name.setPlaceholderText("访客模式")
        self.name.setMinimumWidth(130)
        self.name.setMaximumWidth(210)
        apply = PrimaryPushButton("应用昵称", nickname)
        nickname.hBoxLayout.addWidget(self.name)
        nickname.hBoxLayout.addSpacing(10)
        nickname.hBoxLayout.addWidget(apply)
        nickname.hBoxLayout.addSpacing(16)
        group.addSettingCard(nickname)
        self.body.addStretch()
        self.name.returnPressed.connect(self.apply)
        apply.clicked.connect(self.apply)

    def apply(self):
        name = self.name.text().strip() or "访客模式"
        self.display_name.setText(name)
        self.avatar.setText(name[0])
        self.renamed.emit(name)
        self.notify(InfoBar.success, "已更新会话昵称", name)


class ReportPage(Page):
    def __init__(self, parent):
        super().__init__("行程报告", "保留当前视频源最近 500 条事件。切换或重启视频源会清空报告。", parent)
        self.count = -1
        self.items = ()
        self.filtered = ()
        row = QHBoxLayout()
        row.setSpacing(12)
        self.total = StrongBodyLabel(self)
        self.severe = StrongBodyLabel(self)
        danger = palette().danger[0]
        self.severe.setTextColor(danger, danger)
        for field in (self.total, self.severe):
            chip = SimpleCardWidget(self)
            inner = QHBoxLayout(chip)
            inner.setContentsMargins(14, 8, 14, 8)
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
        self.body.addLayout(row)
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
        self.table.setMinimumHeight(280)
        self.table.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.body.addWidget(self.table, 1)
        self.empty = BodyLabel(self)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setMinimumHeight(250)
        self.body.addWidget(self.empty, 1)
        self.refresh((), 0)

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

    def locate(self, event):
        self.filter.setCurrentItem("all")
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
    micaChanged = pyqtSignal(bool)

    def __init__(self, parent, params):
        super().__init__("系统设置", "管理本次监测的检测模块和桌面外观。", parent)
        detection = self.group("检测模块")
        self.modules = {}
        for key, icon, label, detail in (
            ("head_tracker", DMSIcon.HEAD, "人脸与头部姿态", "定位驾驶员，为眼嘴检测提供人脸区域。"),
            ("eye_tracker", Icon.VIEW, "眼嘴状态与眨眼统计", "依赖头部追踪，计算 EAR、MAR 和 PERCLOS。"),
            ("gaze_enabled", Icon.SEARCH, "ONNX 视线估计", "依赖眼嘴检测，估计视线落点与偏离方向。"),
            ("behavior_tracker", Icon.CAR, "异常行为检测", "识别驾驶行为，关闭上游模块会限制部分识别能力。"),
        ):
            checked = (get_module_config("eye_tracker", params).get(key, True)
                       if key == "gaze_enabled" else is_module_enabled(key, params))
            card = SwitchSettingCard(icon, label, detail, parent=detection)
            card.setChecked(checked)
            self.modules[key] = card
            detection.addSettingCard(card)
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

        appearance = self.group("外观与体验")
        self.mica = SwitchSettingCard(Icon.TRANSPARENT, "云母效果", "在 Windows 11 上透出桌面背景色。")
        self.mica.setChecked(load_mica_enabled())
        self.mica.checkedChanged.connect(self._change_mica)
        appearance.addSettingCard(self.mica)
        for group in (detection, appearance):
            group.setFixedHeight(group.height())
        self.body.addStretch()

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
        current = self._selection()
        if self._applied is None:
            self._applied = current
        prefix = "有未应用的更改。 " if current != self._applied else ""
        self.note.setText(prefix + "重启会清空行程报告，请先导出所需记录。设置仅本次运行有效。")

    def _apply_modules(self):
        self._applied = self._selection()
        self._dependencies()
        self.modulesRequested.emit(self._applied)
