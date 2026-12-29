"""本地行程索引、报告详情与停车授权问答。"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from threading import Event, Thread

from PyQt6.QtCore import QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QHeaderView, QListWidgetItem, QSizePolicy, QTableWidgetItem,
    QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    BodyLabel, CaptionLabel, CheckBox, LineEdit, ListWidget, MessageBox, PillPushButton,
    PrimaryPushButton, PushButton, SimpleCardWidget, StrongBodyLabel, TableWidget,
)

from interaction.deepseek import DeepSeekClient, local_api_key
from interaction.driver_questions import OBSERVATIONS, explain_basis, explain_review
from personalization.yf_session import SavedReport

from .session import LABELS


def basis_text(event):
    try:
        return explain_basis(event)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return "这条记录的触发依据不完整。"


def _count(value, default=0):
    return value if type(value) is int and value >= 0 else default


def read_trip(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ValueError("报告缺少事件列表")
    frames = data.get("profile_frames")
    owners = set(frames) if isinstance(frames, dict) else set()
    events = []
    for i, row in enumerate(data["episodes"], 1):
        if not isinstance(row, dict) or not isinstance(row.get("type"), str):
            raise ValueError("事件格式无效")
        owner = row.get("user_id")
        if isinstance(owner, str) and owner:
            owners.add(owner)
        basis = row.get("decision_basis")
        events.append(dict(row, level=_count(row.get("peak_level", row.get("level"))),
                           report_number=_count(row.get("report_number"), i),
                           decision_basis=basis if isinstance(basis, dict) else None))
    delivery = data.get("delivery")
    delivery = delivery if isinstance(delivery, dict) else {}
    return {
        "id": str(data.get("trip_id") or path.parent.name),
        "owners": sorted(owners), "events": events,
        "count": _count(data.get("unique_detected_events"), len(events)),
        "played": _count(delivery.get("handoff_count")), "failed": _count(delivery.get("failed_count")),
    }


def _label(event):
    key = event["type"]
    return OBSERVATIONS.get(key, LABELS.get(key, key))


def _peak(events):
    return max((e["level"] for e in events), default=0)


def _answer_cloud(key, question, context, cancelled, signal):
    try:
        reply = DeepSeekClient(key).assistant_reply(question, report=context, permitted=lambda: not cancelled.is_set())
    except Exception:
        reply = None
    if not cancelled.is_set():
        try:
            signal.emit(cancelled, reply)
        except RuntimeError:
            # The window was destroyed while the network request was in flight.
            pass


class HistoryPane(QWidget):
    answered = pyqtSignal(object, object)

    def __init__(self, paths, page):
        super().__init__(page)
        self.page = page
        self.paths = paths
        self.owner = self.path = self.saved = self.pending = None
        self.entries = {}
        split = QHBoxLayout(self)
        split.setContentsMargins(0, 0, 0, 0)
        split.setSpacing(16)
        side = QVBoxLayout()
        controls = QHBoxLayout()
        refresh = PushButton("刷新")
        refresh.clicked.connect(self.scan)
        browse = PushButton("打开报告…")
        browse.clicked.connect(self.browse)
        controls.addWidget(refresh)
        controls.addWidget(browse)
        side.addLayout(controls)
        self.trips = ListWidget()
        self.trips.setMinimumWidth(210)
        self.trips.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.trips.setMinimumHeight(300)
        self.trips.currentRowChanged.connect(self._select)
        side.addWidget(self.trips, 1)
        self.note = CaptionLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        side.addWidget(self.note)
        split.addLayout(side, 3)
        right = QVBoxLayout()
        right.setSpacing(12)
        split.addLayout(right, 7)
        summary = SimpleCardWidget()
        summary.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(16, 12, 16, 12)
        summary_layout.setSpacing(6)
        top_line = QHBoxLayout()
        top_line.setSpacing(12)
        self.trip = StrongBodyLabel()
        self.trip.setWordWrap(True)
        self.trip.setTextFormat(Qt.TextFormat.PlainText)
        top_line.addWidget(self.trip, 1)
        self.directory = PushButton("打开目录")
        self.directory.clicked.connect(self._directory)
        top_line.addWidget(self.directory, 0, Qt.AlignmentFlag.AlignVCenter)
        summary_layout.addLayout(top_line)
        self.summary = CaptionLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        summary_layout.addWidget(self.summary)
        right.addWidget(summary)
        self.table = TableWidget()
        self.table.setBorderVisible(True)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["编号", "风险事件", "峰值", "触发依据"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(TableWidget.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(180)
        self.table.setWordWrap(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(3, 280)
        header.sectionResized.connect(self._resize_rows)
        right.addWidget(self.table, 1)
        qa = SimpleCardWidget()
        chat = QVBoxLayout(qa)
        chat.setContentsMargins(16, 14, 16, 16)
        chat.setSpacing(10)
        heading = QHBoxLayout()
        heading.addWidget(StrongBodyLabel("行程问答"))
        heading.addStretch()
        self.cloud = CheckBox("云端辅助问答 (DeepSeek)")
        self.cloud.clicked.connect(self._consent)
        heading.addWidget(self.cloud)
        chat.addLayout(heading)
        self.caption = CaptionLabel()
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        self.caption.setWordWrap(True)
        chat.addWidget(self.caption)
        quick = QHBoxLayout()
        self.questions = []
        for title in ("本次最危险的是哪条？", "第 1 条为什么提醒？", "总结一下本次提醒"):
            button = PillPushButton(title)
            button.setCheckable(False)
            button.clicked.connect(lambda _, text=title: self.ask(text))
            quick.addWidget(button)
            self.questions.append(button)
        quick.addStretch()
        chat.addLayout(quick)
        form = QHBoxLayout()
        self.input = LineEdit()
        self.input.setPlaceholderText("输入事件编号或复盘问题")
        self.input.setMaxLength(200)
        self.input.returnPressed.connect(self.ask)
        form.addWidget(self.input, 1)
        self.submit = PrimaryPushButton("提问")
        self.submit.clicked.connect(lambda: self.ask())
        form.addWidget(self.submit)
        chat.addLayout(form)
        self.answer = BodyLabel()
        self.answer.setTextFormat(Qt.TextFormat.PlainText)
        self.answer.setWordWrap(True)
        self.answer.setMinimumHeight(42)
        self.answer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        chat.addWidget(self.answer)
        right.addWidget(qa)
        self.answered.connect(self._finished)
        self._clear()

    def _resize_rows(self, column, old, width):
        if column == 3 and width > 0:
            self.table.resizeRowsToContents()

    def set_owner(self, owner):
        if owner != self.owner:
            self.owner = owner
            self._clear()
            if self.isVisible():
                self.scan()

    def _clear(self):
        self.revoke()
        self.saved = self.path = None
        self.events = []
        self.input.clear()
        self.answer.clear()
        self.table.setRowCount(0)
        self.trip.setText("请选择行程")
        self.summary.setText("可从本机目录打开已保存的行程报告。")
        self.caption.setText("选择报告后即可在本机提问。")
        self.directory.setEnabled(False)
        self.cloud.setEnabled(False)
        self._enable_questions(False)

    def scan(self):
        previous = self.path
        self._clear()
        self.trips.clear()
        self.entries.clear()
        skipped = 0
        try:
            paths = sorted(self.paths.reports.glob("*/trip_report.json"), reverse=True)
        except OSError:
            paths = []
        for path in paths:
            try:
                self.entries[path] = read_trip(path)
            except (OSError, ValueError, RecursionError):
                skipped += 1
        if self.owner:
            self.entries = dict(sorted(self.entries.items(), key=lambda pair: self.owner not in pair[1]["owners"]))
        for path, trip in self.entries.items():
            self._append(path, trip)
        hint = "本人的行程优先显示" if self.owner else "按驾驶员 ID 标注本机行程"
        if not self.entries:
            hint = "暂无本地行程，可手动打开报告。"
        self.note.setText(hint + (f" · 已跳过 {skipped} 份无效报告" if skipped else ""))
        if self.entries:
            self.trips.setCurrentRow(list(self.entries).index(previous) if previous in self.entries else 0)

    def _append(self, path, trip):
        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setSizeHint(QSize(0, max(58, self.trips.fontMetrics().height() * 2 + 16)))
        self._describe(item, path, trip)
        self.trips.addItem(item)

    def _describe(self, item, path, trip):
        owner = "、".join(trip["owners"]) or "匿名"
        if self.owner in trip["owners"]:
            owner = "本人 · " + owner
        item.setText(f"{path.parent.name}\n{owner} · {trip['count']} 条 · 峰值 {_peak(trip['events'])} 级")
        item.setToolTip(f"{owner}\n{path}")

    def browse(self):
        name, _ = QFileDialog.getOpenFileName(self, "打开行程报告", str(self.paths.reports), "JSON (*.json)")
        if name:
            self.load_report(Path(name))

    def load_report(self, path):
        path = Path(path)
        try:
            trip = read_trip(path)
        except (OSError, ValueError, RecursionError):
            self.note.setText("无法读取报告，请选择完整的 trip_report.json。")
            return False
        if path in self.entries:
            index = list(self.entries).index(path)
            self._describe(self.trips.item(index), path, trip)
        else:
            index = self.trips.count()
            self._append(path, trip)
        self.entries[path] = trip
        self.note.setText("已打开所选行程报告。")
        if index == self.trips.currentRow():
            self._select(index)
        else:
            self.trips.setCurrentRow(index)
        return True

    def _select(self, index):
        self._clear()
        if index < 0:
            return
        self.path = self.trips.item(index).data(Qt.ItemDataRole.UserRole)
        trip = self.entries[self.path]
        owners = trip["owners"]
        self.trip.setText(f"{trip['id']}  ·  {'、'.join(owners) or '匿名行程'}")
        self.directory.setEnabled(True)
        self.events = trip["events"]
        counts = Counter(e["level"] for e in self.events)
        levels = "  ".join(f"{k} 级 {v} 条" for k, v in sorted(counts.items())) or "无风险事件"
        self.summary.setText(f"共 {trip['count']} 条（{levels}）  ·  语音播报完成 {trip['played']} 次 · 失败 {trip['failed']} 次")
        self.table.setRowCount(len(self.events))
        for row, event in enumerate(self.events):
            for col, value in enumerate((event["report_number"], _label(event), f"{event['level']} 级", basis_text(event))):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                self.table.setItem(row, col, item)
        self.table.resizeRowsToContents()
        self.table.scrollToTop()
        self._enable_questions(True)
        driver = self.owner if self.owner in owners else None
        if driver is None and len(owners) == 1:
            driver = owners[0]
        if driver:
            try:
                self.saved = SavedReport(self.path, self.paths.database, driver, memory_db=self.paths.memory)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError, sqlite3.Error):
                pass
        verified = self.saved is not None and driver == self.owner
        if self.saved:
            self.events = [e for e in self.events if e.get("user_id") == driver]
            self.caption.setText(f"已核对驾驶员 {driver} 的驾驶记忆 · 问答仅涉及该驾驶员的记录")
        else:
            self.caption.setText("本地问答 · 匿名行程或驾驶记忆未匹配，依据当前文件复盘。")
        self.cloud.setEnabled(bool(verified and local_api_key()))
        self.cloud.setToolTip("需本机密钥及本人已核对的驾驶记忆，默认离线。")

    def _directory(self):
        if self.path and self.path.parent.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))

    def _enable_questions(self, enabled):
        for field in (*self.questions, self.input, self.submit):
            field.setEnabled(enabled)

    def _consent(self, checked):
        if not checked:
            self.revoke()
            return
        self.cloud.setChecked(False)
        target = self.saved
        box = MessageBox("请确认已安全停车", "本次授权会向 DeepSeek 发送你的问题和本人本次行程的风险等级、"
                         "类型、观测与判定依据。请勿输入个人信息。切换报告或离开复盘页后需重新授权。", self.window())
        box.yesButton.setText("已停车，允许发送")
        if box.exec() and target is self.saved and self.isVisible():
            self.cloud.setChecked(True)

    def revoke(self):
        self.cloud.setChecked(False)
        if self.pending:
            self.pending.set()
            self.pending = None
            self._enable_questions(True)
            self.answer.setText("已结束云端问答。")

    def hideEvent(self, event):
        self.revoke()
        super().hideEvent(event)

    def _local(self, question):
        events = list(reversed(self.events))
        if events and "最危险" in question:
            peak = max(self.events, key=lambda e: e["level"])
            question = f"第{peak['report_number']}条为什么这么判？"
        elif "总结" in question:
            labels = "、".join(dict.fromkeys(map(_label, self.events)))
            return f"本次共记录 {len(events)} 条提醒，最高 {_peak(events)} 级，涉及{labels}。" if events else "本次没有风险提醒。"
        if self.saved:
            try:
                response = self.saved.answer(question)
                if response.get("continue_listening") is not False:
                    return response["text"]
            except (ValueError, TypeError, KeyError, AttributeError, sqlite3.Error, OSError):
                pass
        try:
            return explain_review(question, events, brief=True)
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
            return "记录中的判断依据不完整，请查看事件列表。"

    def ask(self, text=None):
        if not self.path or self.pending:
            return
        if text:
            self.input.setText(text)
        question = self.input.text().strip()
        if not question:
            self.input.setFocus()
            return
        if self.cloud.isChecked() and self.cloud.isEnabled() and self.saved:
            try:
                scope = self.saved.capture_report_question(self.owner)
                context = self.saved.report_for_chat(scope)
                key = local_api_key()
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError, OSError, sqlite3.Error):
                context = None
            if context is not None and key:
                self.pending = Event()
                self._enable_questions(False)
                self._show_answer("正在向 DeepSeek 提问…")
                Thread(target=_answer_cloud, args=(key, question, context, self.pending, self.answered),
                       daemon=True).start()
                return
        self.cloud.setChecked(False)
        self._show_answer(self._local(question))

    def _show_answer(self, text):
        self.answer.setText(text)
        QTimer.singleShot(0, self._reveal_answer)

    def _reveal_answer(self):
        if not self.isVisible():
            return
        self.page.ensureWidgetVisible(self.answer, 0, 24)

    def _finished(self, pending, answer):
        if pending is not self.pending:
            return
        self.pending = None
        self._enable_questions(True)
        if not answer:
            self.cloud.setChecked(False)
        self._show_answer(answer or "云端暂时不可用，已切回本地复盘。" + self._local(self.input.text()))
