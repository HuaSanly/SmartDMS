"""本机行程卡片与单份报告阅读器。"""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import shutil
from threading import Event, Thread

from PyQt6.QtCore import QIODevice, QSaveFile, QSignalBlocker, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QSizePolicy, QStackedWidget, QTextBrowser, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CardWidget, ComboBox, FluentIcon as Icon, IconWidget, InfoBar,
    LineEdit, MessageBox, PrimaryPushButton, PushButton, SimpleCardWidget, SmoothScrollArea,
    StrongBodyLabel, TitleLabel, TransparentToolButton,
)

from identity.paths import DriverPaths

from .report_ai import generate_summary
from .report_document import document_html, export_pdf, read_trip
from .theme import BusyRing, StatusPill, attach_tooltip, tabular_font


def _pill(text, tone="idle"):
    pill = StatusPill()
    pill.set_status(text, tone)
    return pill


def _line(text, label=BodyLabel):
    widget = label(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return widget


class TripCard(CardWidget):
    def __init__(self, trip, parent):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName("查看行程 " + trip["title"])
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 16, 16, 16)
        row.setSpacing(14)
        body = QVBoxLayout()
        body.setSpacing(8)
        row.addLayout(body, 1)
        head = QHBoxLayout()
        title = StrongBodyLabel(trip["title"])
        title.setFont(tabular_font(17, True))
        head.addWidget(title)
        risk = trip["risk"]
        head.addWidget(_pill(("平稳", "需关注", "高风险")[risk], ("normal", "warning", "danger")[risk]))
        head.addStretch()
        head.addWidget(_pill(trip["status"], "normal" if trip["saved"] else "idle"))
        body.addLayout(head)
        body.addWidget(_line(f"{trip['duration']}　 ·　 {trip['driver']}　 ·　 {trip['source']}"))
        fatigue = f"疲劳峰值等级 {trip['fatigue']}" if trip["fatigue"] != "—" else "疲劳数据 —"
        body.addWidget(_line(f"风险事件 {trip['count']} 次　 ·　 高危 {trip['severe']} 次　 ·　 {fatigue}", CaptionLabel))
        self.remove = TransparentToolButton(Icon.DELETE, self)
        attach_tooltip(self.remove, "删除行程")
        row.addWidget(self.remove)
        arrow = IconWidget(Icon.CHEVRON_RIGHT, self)
        arrow.setFixedSize(14, 14)
        arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(arrow)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
        else:
            super().keyPressEvent(event)


def _generate(trip, cancelled, signal):
    try:
        result = generate_summary(trip, cancelled)
    except Exception:
        result = None
    if not cancelled.is_set():
        try:
            signal.emit(cancelled, result)
        except RuntimeError:
            # 请求返回前窗口可能已销毁。
            pass


class ReportPage(QStackedWidget):
    archiveRequested = pyqtSignal()
    generated = pyqtSignal(object, object)

    def __init__(self, parent=None, params=None):
        super().__init__(parent)
        self.root = DriverPaths.from_config(params or {}).reports
        self.entries = {}
        self.path = self.pending = None
        self.list_view = QWidget()
        self.reader = QWidget()
        self.addWidget(self.list_view)
        self.addWidget(self.reader)
        self.list_view.setObjectName("tripList")
        self.list_view.setStyleSheet("QWidget#tripList {background-color: #f3f3f3;}")
        self.reader.setObjectName("tripReader")
        self.reader.setStyleSheet("QWidget#tripReader {background-color: #f3f3f3;}")
        self._build_list()
        self._build_reader()
        self.generated.connect(self._save_summary)

    def _build_list(self):
        column = QVBoxLayout(self.list_view)
        column.setContentsMargins(24, 16, 24, 12)
        column.setSpacing(14)
        tools = QHBoxLayout()
        heading = QVBoxLayout()
        heading.addWidget(TitleLabel("行程复盘"))
        heading.addWidget(CaptionLabel("查看已保存的本地行程、风险记录和驾驶建议。"))
        tools.addLayout(heading, 1)
        self.archive = PrimaryPushButton("结束并保存当前行程")
        self.archive.setEnabled(False)
        self.archive.setToolTip("监测启动并启用行程存储后可保存")
        self.archive.clicked.connect(self.archiveRequested)
        self.refresh_button = PushButton(Icon.SYNC, "刷新")
        self.refresh_button.clicked.connect(self.scan)
        self.voice = PushButton("语音复盘")
        self.voice.setEnabled(False)
        self.voice.setToolTip("确认驾驶员后，可结束监测并复盘本次行程")
        self.voice_status = CaptionLabel("")
        self.voice_status.setWordWrap(True)
        tools.addWidget(self.voice)
        tools.addWidget(self.archive)
        tools.addWidget(self.refresh_button)
        column.addLayout(tools)
        column.addWidget(self.voice_status)

        filters = QHBoxLayout()
        self.search = LineEdit()
        self.search.setPlaceholderText("搜索行程编号、日期、驾驶员或事件")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.apply_filters)
        filters.addWidget(self.search, 1)
        self.period = ComboBox()
        self.period.addItems(["全部时间", "今天", "近 7 天", "近 30 天"])
        self.driver = ComboBox()
        self.driver.setMaximumWidth(180)
        self.risk = ComboBox()
        self.risk.addItems(["全部风险", "含高危", "含风险", "无风险"])
        for box in (self.period, self.driver, self.risk):
            box.currentIndexChanged.connect(self.apply_filters)
            filters.addWidget(box)
        column.addLayout(filters)
        self.scroll = SmoothScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget {background: transparent;}")
        self.scroll.setWidget(QWidget())
        self.cards = QVBoxLayout(self.scroll.widget())
        self.cards.setContentsMargins(0, 0, 12, 16)
        self.cards.setSpacing(10)
        self.cards.setAlignment(Qt.AlignmentFlag.AlignTop)
        column.addWidget(self.scroll, 1)
        self.empty = StrongBodyLabel()
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reset = PushButton("重置筛选")
        self.reset.clicked.connect(self.reset_filters)
        column.addWidget(self.empty, 1)
        column.addWidget(self.reset, 0, Qt.AlignmentFlag.AlignHCenter)
        self.note = CaptionLabel()
        column.addWidget(self.note)

    def _build_reader(self):
        column = QVBoxLayout(self.reader)
        column.setContentsMargins(20, 12, 20, 12)
        tools = QHBoxLayout()
        self.back = PushButton(Icon.LEFT_ARROW, "返回列表")
        self.back.clicked.connect(self.show_list)
        tools.addWidget(self.back)
        tools.addStretch()
        self.export = PrimaryPushButton(Icon.DOWNLOAD, "导出 PDF")
        self.export.clicked.connect(self.save_pdf)
        self.directory = PushButton(Icon.FOLDER, "打开目录")
        self.directory.clicked.connect(self.open_directory)
        self.remove = PushButton(Icon.DELETE, "删除")
        self.remove.clicked.connect(lambda: self.delete_trip(self.path))
        for button in (self.export, self.directory, self.remove):
            tools.addWidget(button)
        column.addLayout(tools)
        column.addWidget(self.voice_status)
        paper = SimpleCardWidget()
        paper.setMaximumWidth(880)
        paper.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        paper.setObjectName("reportPaper")
        paper.setStyleSheet("#reportPaper {background:white; border-radius:9px;}")
        content = QVBoxLayout(paper)
        content.setContentsMargins(0, 0, 0, 12)
        self.document = QTextBrowser()
        self.document.setOpenLinks(False)
        self.document.setAccessibleName("行程安全复盘报告")
        self.document.setFrameShape(QFrame.Shape.NoFrame)
        self.document.setStyleSheet("QTextBrowser {background:transparent; border:none}")
        self.document.document().setDocumentMargin(26)
        content.addWidget(self.document)
        actions = QHBoxLayout()
        actions.setContentsMargins(24, 0, 24, 0)
        self.ring = BusyRing(paper, 20)
        self.hint = _line("", CaptionLabel)
        self.generate = PrimaryPushButton()
        self.generate.clicked.connect(self.generate_report)
        actions.addWidget(self.ring)
        actions.addWidget(self.hint, 1)
        actions.addWidget(self.generate)
        content.addLayout(actions)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(paper, 20)
        row.addStretch()
        column.addLayout(row, 1)

    def scan(self):
        entries = {}
        skipped = 0
        try:
            for path in self.root.glob("*/trip_report.json"):
                try:
                    if self._safe(path):
                        entries[path] = read_trip(path)
                except (OSError, ValueError, RecursionError, OverflowError):
                    skipped += 1
        except OSError as error:
            InfoBar.error("读取行程目录失败", str(error), parent=self)
            return
        self.entries = dict(sorted(entries.items(), key=lambda pair: pair[1]["start"], reverse=True))
        self.note.setText(f"已跳过 {skipped} 份无效报告" if skipped else "")
        self.note.setVisible(bool(skipped))
        drivers = {}
        for trip in self.entries.values():
            if not trip["drivers"]:
                drivers[""] = "访客/匿名"
            for key, name in trip["drivers"].items():
                if key not in drivers or drivers[key] == key:
                    drivers[key] = name
        selected = self.driver.currentData()
        with QSignalBlocker(self.driver):
            self.driver.clear()
            self.driver.addItem("全部驾驶员")
            for key, name in drivers.items():
                self.driver.addItem(name, userData=key)
            self.driver.setCurrentIndex(max(0, self.driver.findData(selected)))
        self.apply_filters()

    def _safe(self, path):
        return (path.parent.parent == self.root and path.name == "trip_report.json" and not path.is_symlink()
                and not path.parent.is_symlink() and path.parent.resolve().parent == self.root.resolve())

    def reset_filters(self):
        with QSignalBlocker(self.search), QSignalBlocker(self.period), QSignalBlocker(self.driver), QSignalBlocker(self.risk):
            self.search.clear()
            for box in (self.period, self.driver, self.risk):
                box.setCurrentIndex(0)
        self.apply_filters()

    def apply_filters(self):
        while self.cards.count():
            widget = self.cards.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        query = self.search.text().strip().casefold()
        owner = self.driver.currentData()
        days = (0, 1, 7, 30)[max(0, self.period.currentIndex())]
        today = date.today()
        risk = self.risk.currentIndex()
        for path, trip in self.entries.items():
            if query not in trip["search"]:
                continue
            if days and not today - timedelta(days=days - 1) <= trip["start"].date() <= today:
                continue
            if owner == "" and trip["drivers"]:
                continue
            if owner and owner not in trip["drivers"]:
                continue
            if (risk == 1 and not trip["severe"] or risk == 2 and not trip["count"]
                    or risk == 3 and trip["count"]):
                continue
            card = TripCard(trip, self.scroll.widget())
            card.clicked.connect(lambda p=path: self.open_trip(p))
            card.remove.clicked.connect(lambda checked=False, p=path: self.delete_trip(p))
            self.cards.addWidget(card)
        empty = self.cards.count() == 0
        self.scroll.setVisible(not empty)
        self.empty.setVisible(empty)
        self.empty.setText("无匹配筛选结果" if self.entries else "本地暂无行程")
        self.reset.setVisible(empty and bool(self.entries))
        self.scroll.verticalScrollBar().setValue(0)

    def show_list(self):
        self.cancel_summary()
        self.path = None
        self.document.clear()
        self.setCurrentWidget(self.list_view)
        self.scan()

    def open_trip(self, path):
        self.cancel_summary()
        try:
            if path not in self.entries or not self._safe(path):
                raise ValueError("报告已移动或删除")
            trip = read_trip(path)
        except (ValueError, OSError, RecursionError, OverflowError) as error:
            self.show_list()
            InfoBar.warning("无法打开行程", str(error), parent=self)
            return
        self.path = path
        self.entries[path] = trip
        self.setCurrentWidget(self.reader)
        self._render()
        self.document.verticalScrollBar().setValue(0)

    def _render(self):
        trip = self.entries[self.path]
        self.document.setHtml(document_html(trip))
        self.generate.setText("重新生成" if trip["saved"] else "生成 AI 复盘总结")
        self._busy(False)

    def open_directory(self):
        if self.path and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent))):
            InfoBar.warning("无法打开目录", str(self.path.parent), parent=self)

    def delete_trip(self, path):
        if path not in self.entries:
            return
        box = MessageBox("删除这次行程？", f"将永久删除 {self.entries[path]['title']} 的行程目录及其中所有文件。", self.window())
        box.yesButton.setText("删除")
        box.cancelButton.setText("取消")
        if not box.exec():
            return
        self.cancel_summary()
        try:
            if not self._safe(path) or read_trip(path)["id"] != self.entries[path]["id"]:
                raise ValueError("行程已变化，请刷新后重试。")
            shutil.rmtree(path.parent)
        except (OSError, ValueError, RecursionError) as error:
            InfoBar.error("删除失败", str(error), parent=self)
            return
        self.show_list()

    def save_pdf(self):
        trip = self.entries[self.path]
        name = trip["start"].strftime("SmartDMS-行程复盘-%Y%m%d-%H%M.pdf")
        target, _ = QFileDialog.getSaveFileName(self, "导出 PDF", name, "PDF (*.pdf)")
        if not target:
            return
        try:
            export_pdf(trip, target)
        except (OSError, ValueError, RuntimeError) as error:
            InfoBar.error("导出失败", str(error), parent=self)
            return
        InfoBar.success("PDF 已导出", Path(target).name, parent=self)

    def _busy(self, busy):
        self.ring.setVisible(busy)
        self.generate.setEnabled(not busy)
        self.hint.setText("正在生成复盘总结…" if busy else "已配置模型时将发送行程统计与事件摘要，离线时使用本地规则。")

    def generate_report(self):
        if self.pending or not self.path:
            return
        self.pending = Event()
        self._busy(True)
        Thread(target=_generate, args=(self.entries[self.path], self.pending, self.generated), daemon=True).start()

    def cancel_summary(self):
        if self.pending:
            self.pending.set()
            self.pending = None
            self._busy(False)

    def _save_summary(self, token, result):
        if token is not self.pending or token.is_set():
            return
        self.pending = None
        self._busy(False)
        try:
            if not result or not self._safe(self.path):
                raise ValueError("行程不可用，请重新打开。")
            current = read_trip(self.path)
            if current["data"] != self.entries[self.path]["data"]:
                raise ValueError("行程内容已更新，请重新打开。")
            if not current["data"].get("started_at") and not current["data"].get("ended_at"):
                result["original_mtime"] = current["end"].timestamp()
            current["data"]["ai_report"] = result
            payload = (json.dumps(current["data"], ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            output = QSaveFile(str(self.path))
            if (not output.open(QIODevice.OpenModeFlag.WriteOnly) or output.write(payload) != len(payload)
                    or not output.commit()):
                raise OSError(output.errorString())
            self.entries[self.path] = read_trip(self.path)
        except (OSError, ValueError, RecursionError) as error:
            InfoBar.error("总结保存失败", str(error), parent=self)
            return
        self._render()
        bar = self.document.verticalScrollBar()
        bar.setValue(bar.maximum())

    def showEvent(self, event):
        super().showEvent(event)
        self.show_list()

    def hideEvent(self, event):
        self.cancel_summary()
        super().hideEvent(event)
