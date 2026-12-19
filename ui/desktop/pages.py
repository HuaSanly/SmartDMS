"""本次会话的档案、报告与检测模块设置。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QTableWidgetItem,
    QVBoxLayout,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, FluentIcon, LineEdit, PrimaryPushButton, PushButton,
    SubtitleLabel, SwitchButton, TableWidget,
)

from utils import get_module_config, is_module_enabled

from .session import LABELS, Event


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
    renamed = pyqtSignal(str)

    def __init__(self, parent):
        super().__init__("驾驶员档案", parent)
        self.body.addWidget(BodyLabel("当前使用项目默认的头姿和视线基线。", self))
        self.name = LineEdit(self)
        self.name.setMaxLength(12)
        self.name.setPlaceholderText("访客模式")
        self.name.setMinimumWidth(200)
        apply = PrimaryPushButton("应用昵称", self)
        self.body.addLayout(row(BodyLabel("本次会话昵称", self), self.name, apply))
        self.hint = CaptionLabel("昵称仅用于本次显示，关闭客户端后清除。", self)
        self.body.addWidget(self.hint)
        self.body.addStretch()
        apply.clicked.connect(self.apply)
        self.name.returnPressed.connect(self.apply)

    def apply(self):
        name = self.name.text().strip() or "访客模式"
        self.renamed.emit(name)
        self.hint.setText(f"已应用“{name}”，关闭客户端后清除。")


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
        self.hint = CaptionLabel("仅保留本次视频源最近 500 条事件。切换或重启视频源时清空。", self)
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
