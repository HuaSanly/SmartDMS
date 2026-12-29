"""本次会话的档案、报告与检测模块设置。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon, LineEdit, PrimaryPushButton, PushButton,
    SubtitleLabel, SwitchButton, TableWidget,
)

from identity.enrollment import STYLES
from utils import get_module_config, is_module_enabled

from .session import LABELS, Event, number


def switch(parent, checked=True):
    control = SwitchButton(parent)
    control.setOffText("")
    control.setOnText("")
    control.setChecked(checked)
    return control


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(14)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch()
    return layout


class Page(QFrame):
    def __init__(self, title, parent):
        super().__init__(parent)
        self.setObjectName("desktopPage")
        self.setStyleSheet("#desktopPage {background:#fcfdff; border:1px solid #dbe5ef; border-radius:16px;}")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(30, 28, 30, 28)
        self.body.setSpacing(18)
        self.body.addWidget(SubtitleLabel(title, self))
        self.hide()


class ProfilePage(Page):
    setupRequested = pyqtSignal(str)
    renamed = pyqtSignal(str)

    def __init__(self, parent):
        super().__init__("驾驶员档案", parent)
        self.name = SubtitleLabel(self)
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.body.addWidget(self.name)
        self.nickname = ""
        self.guest_row = QWidget(self)
        self.nickname_input = LineEdit(self.guest_row)
        self.nickname_input.setMaxLength(12)
        self.nickname_input.setPlaceholderText("访客模式")
        apply = PrimaryPushButton("应用昵称", self.guest_row)
        apply.clicked.connect(self.apply_nickname)
        self.nickname_input.returnPressed.connect(self.apply_nickname)
        self.guest_row.setLayout(row(BodyLabel("本次会话昵称", self.guest_row), self.nickname_input, apply))
        self.body.addWidget(self.guest_row)
        self.values = {}
        for key, title in (("calibration", "姿态校准"), ("style", "播报风格"),
                           ("seat", "座椅位置"), ("temperature", "空调温度")):
            caption = BodyLabel(title, self)
            caption.setFixedWidth(108)
            self.values[key] = BodyLabel(self)
            self.body.addLayout(row(caption, self.values[key]))
        self.body.addStretch()
        self.hint = CaptionLabel(self)
        self.hint.setWordWrap(True)
        self.body.addWidget(self.hint)
        self.register = PrimaryPushButton("注册驾驶员", self)
        self.manage = PushButton("管理我的档案", self)
        self.calibrate = PushButton("重新校准", self)
        self.handover = PushButton("换驾测试", self)
        for button, action in ((self.register, "enroll"), (self.manage, "manage"),
                               (self.calibrate, "calibrate"), (self.handover, "handover")):
            button.clicked.connect(lambda checked, action=action: self.setupRequested.emit(action))
        self.body.addLayout(row(self.register, self.manage, self.calibrate, self.handover))
        self.show_driver(None)

    def set_available(self, enabled, *, live):
        for button in (self.register, self.manage, self.calibrate, self.handover):
            button.setEnabled(enabled and live)
        self.hint.setText("停车后操作。打开设置会结束当前行程并释放摄像头，返回后重新开始监测。"
                          if live else "请切换到摄像头并停车后管理档案。")

    def apply_nickname(self):
        if self.guest_row.isHidden():
            return
        self.nickname = self.nickname_input.text().strip()
        self.name.setText(self.nickname or "访客模式")
        self.renamed.emit(self.name.text())

    def clear_nickname(self):
        self.nickname = ""
        self.nickname_input.clear()

    def show_driver(self, profile, *, pending=False):
        guest = not profile and not pending
        self.guest_row.setVisible(guest)
        if not guest:
            self.clear_nickname()
        if not profile:
            self.name.setText("身份待确认" if pending else self.nickname or "访客模式")
            for value in self.values.values():
                value.setText("—")
            return
        self.name.setText(profile.get("name") or "已识别驾驶员")
        ear = profile.get("ear_base")
        self.values["calibration"].setText(
            f"眼部开合 {number(ear, '.3f')}    俯仰 {number(profile.get('pitch_base'), '.1f', '°')}"
            f"    偏航 {number(profile.get('yaw_base'), '.1f', '°')}" if ear is not None else "使用默认参数")
        self.values["style"].setText(STYLES.get(profile.get("voice_style"), ("默认",))[0])
        self.values["seat"].setText(number(profile.get("seat_position_pct"), "g", "%"))
        self.values["temperature"].setText(number(profile.get("cabin_temperature_c"), "g", " °C"))


class ReportPage(Page):
    def __init__(self, parent):
        super().__init__("行程报告", parent)
        self.items = ()
        self.summary = BodyLabel(self)
        self.export = PushButton(FluentIcon.SAVE, "导出 CSV", self)
        self.export.clicked.connect(self.save)
        self.body.addLayout(row(self.summary, self.export))
        self.table = TableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(["首次确认时间", "监测事件", "持续时间（秒）"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.body.addWidget(self.table)
        self.hint = CaptionLabel("显示当前驾驶员最近 500 条事件。换驾、切换或重启视频源时清空。", self)
        self.body.addWidget(self.hint)
        self.refresh((), 0)

    def refresh(self, items: tuple[Event, ...], count: int):
        self.summary.setText(f"本次监测 · 共 {count} 条事件")
        self.export.setEnabled(bool(items))
        if self.items == items:
            return
        self.items = items
        self.table.setRowCount(len(items))
        for index, event in enumerate(items):
            if index and self.table.item(index, 0) is not None:
                if self.table.item(index, 0).data(Qt.ItemDataRole.UserRole) == event:
                    continue
            for column, value in enumerate(self.values(event)):
                item = QTableWidgetItem(value)
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, event)
                self.table.setItem(index, column, item)

    @staticmethod
    def values(event):
        stamp = datetime.fromtimestamp(event.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        return stamp, LABELS.get(event.label, event.label), f"{event.duration:.2f}"

    def save(self):
        items = self.items
        target, _ = QFileDialog.getSaveFileName(self, "导出事件", "Smart-DMS.csv", "CSV (*.csv)")
        if not target:
            return
        try:
            with Path(target).open("w", encoding="utf-8-sig", newline="") as file:
                output = csv.writer(file)
                output.writerow(["首次确认时间", "监测事件", "持续时间（秒）"])
                output.writerows(self.values(event) for event in items)
            self.hint.setText("已导出 " + Path(target).name)
        except OSError as error:
            self.hint.setText(f"导出失败 · {error}")


class SettingsPage(Page):
    modulesRequested = pyqtSignal(dict)

    def __init__(self, parent, params):
        super().__init__("检测模块", parent)
        self.modules = {}
        for key, label in (("head_tracker", "人脸与头部姿态"), ("eye_tracker", "眼嘴状态与眨眼统计"),
                           ("gaze_enabled", "ONNX 视线估计"), ("behavior_tracker", "异常行为检测")):
            checked = (get_module_config("eye_tracker", params).get(key, True)
                       if key == "gaze_enabled" else is_module_enabled(key, params))
            control = switch(self, checked)
            self.modules[key] = control
            self.body.addLayout(row(control, BodyLabel(label, self)))
        self.modules["head_tracker"].checkedChanged.connect(self._dependencies)
        self.modules["eye_tracker"].checkedChanged.connect(self._dependencies)
        self._dependencies()
        note = QLabel("眼嘴检测依赖人脸，视线估计依赖眼嘴检测。关闭上游模块会限制部分行为识别。\n"
                      "应用后将重新打开当前视频源并清空本次报告，请先导出需要的记录。仅本次运行生效。", self)
        note.setStyleSheet("color:#536b85; font-size:14px;")
        note.setWordWrap(True)
        self.body.addWidget(note)
        self.apply_modules = PrimaryPushButton("应用并重启监测", self)
        self.apply_modules.clicked.connect(self._apply_modules)
        self.body.addLayout(row(self.apply_modules))
        self.body.addStretch()

    def _dependencies(self):
        head = self.modules["head_tracker"].isChecked()
        eye = self.modules["eye_tracker"]
        eye.setEnabled(head)
        self.modules["gaze_enabled"].setEnabled(head and eye.isChecked())

    def _apply_modules(self):
        self.modulesRequested.emit({key: widget.isEnabled() and widget.isChecked()
                                    for key, widget in self.modules.items()})
