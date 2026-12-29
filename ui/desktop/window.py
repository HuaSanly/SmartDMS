"""Smart-DMS 桌面主窗体，复用 Fluent 控件与单个监测线程。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QEvent, QPointF, QSize, QTimer, Qt
from PyQt6.QtGui import QIcon, QImage, QPainter, QPainterPath
from PyQt6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QStackedWidget, QStyle, QStyleOption, QToolButton, QVBoxLayout, QWidget,
)
from qfluentwidgets import FluentIcon as Icon, MessageBox, TransparentToolButton

from utils import get_module_config

from ..debug_view import DebugView
from ..enrollment import run_enrollment
from ..handover import run_handover
from .dashboard import Dashboard, label
from .graphics import INK, SLATE, icon_pixmap, pen
from .options import SourceMenu
from .pages import ProfilePage, ReportPage, SettingsPage
from .worker import MonitorThread

NAV = (("实时监测", Icon.HOME), ("驾驶员档案", Icon.PEOPLE),
       ("行程报告", Icon.DOCUMENT), ("系统设置", Icon.SETTING))


class NavigationRail(QFrame):
    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(0, self.height() - 185)
            painter.scale(self.width() / 158, 1)
            painter.setPen(pen("#dcffffff", 1.5))
            for offset in (0, 64, 128):
                path = QPainterPath(QPointF(-5, 110 + offset / 3))
                path.cubicTo(71, 92 + offset / 3, 81 + offset / 2, 5, 170, -14 + offset / 6)
                painter.drawPath(path)


class MonitorWindow(QWidget):
    """所有 QWidget 操作均在主线程运行。"""

    def __init__(self, params: Mapping[str, Any], vehicle=None):
        super().__init__()
        self.vehicle = vehicle
        self.params = dict(params)
        self.params["camera"] = dict(params.get("camera") or {})
        self.config = self.params["camera"]
        self.source = self.config.get("source", 0)
        self.worker: MonitorThread | None = None
        self.data = {}
        self.page = 0
        self.expanded = False
        self.closing = False
        self.restarting = False
        self.pending_setup = None
        self.guest = False
        self.paused = False
        self.message = "正在初始化监测模块…"
        self.name = "访客模式"
        self.setWindowTitle("Smart-DMS · 智能驾驶员监测系统")
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMouseTracking(True)
        self.setMinimumSize(960, 540)
        area = QApplication.primaryScreen().availableGeometry()
        factor = min(1, area.width() * .94 / 1672, area.height() * .94 / 941)
        self.resize(round(1672 * factor), round(941 * factor))
        self.move(area.center() - self.rect().center())
        self.setObjectName("monitor")
        self.setStyleSheet("""
            #monitor {border-radius:10px;background:qlineargradient(x1:0,y1:0,x2:1,y2:0.8,
                      stop:0 #f5f9ff,stop:0.38 #e3f0fa,stop:1 #e9edf9);}
            #header {background:rgba(255,255,255,186);border-bottom:1px solid white;
                     border-top-left-radius:10px;border-top-right-radius:10px;}
            #rail {border-bottom-left-radius:10px;background:qlineargradient(x1:0,y1:0,x2:0.3,y2:1,
                   stop:0 #f7faff,stop:0.7 #f0f6fe,stop:1 #d9eef8);border-right:1px solid white;}
            #monitor[square="true"], #header[square="true"], #rail[square="true"] {border-radius:0;}
            #rail QToolButton {border:1px solid transparent;border-radius:12px;
                              color:#344763;font-size:15px;padding:5px;}
            #rail QToolButton:hover {background:#e3eef9;}
            #rail QToolButton:checked {color:#006b71;font-weight:600;border:1px solid #bcefed;
                background:qlineargradient(x1:0,y1:0,x2:1,y2:0.5,stop:0 #e7fafa,stop:1 #aaf4f1);}
        """)
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(0, 0, 0, 0)
        self.root.setSpacing(0)
        self._header()
        content = QHBoxLayout()
        content.setSpacing(0)
        self.root.addLayout(content, 1)
        self.rail = NavigationRail(self)
        self.rail.setObjectName("rail")
        content.addWidget(self.rail)
        column = QVBoxLayout(self.rail)
        column.setContentsMargins(9, 20, 9, 18)
        column.setSpacing(8)
        self.nav = []
        for index, (title, icon) in enumerate(NAV):
            button = QToolButton(self.rail)
            button.setCheckable(True)
            button.setText("  " + title)
            button.setToolTip(title)
            button.setIcon(QIcon(icon_pixmap(icon)))
            button.setIconSize(QSize(21, 21))
            button.clicked.connect(lambda _, i=index: self.navigate(i))
            column.addWidget(button)
            self.nav.append(button)
        column.addStretch()
        self.account = label(self.name, 13, SLATE)
        self.account.setTextFormat(Qt.TextFormat.PlainText)
        self.account.setAlignment(Qt.AlignmentFlag.AlignCenter)
        column.addWidget(self.account)

        self.stack = QStackedWidget(self)
        content.addWidget(self.stack, 1)
        self.profile = ProfilePage(self)
        self.profile.setupRequested.connect(self._request_setup)
        self.profile.renamed.connect(self._rename)
        self.report = ReportPage(self)
        self.settings = SettingsPage(self, self.params)
        self.settings.modulesRequested.connect(self._apply_modules)
        ui_config = get_module_config("ui", self.params)
        self.dashboard = Dashboard(get_module_config("overlays", ui_config), self)
        self.source_button = self.dashboard.source_button
        self.source_menu = SourceMenu(self.config, self.source_button)
        self.source_menu.requested.connect(self.restart)
        self.source_button.setMenu(self.source_menu)
        self.pause = self.dashboard.status
        self.pause.clicked.connect(self.toggle_pause)
        self.dashboard.reportRequested.connect(lambda: self.navigate(2))
        self.dashboard.expandRequested.connect(self.toggle_video)
        self.expand = self.dashboard.expand
        self.overlay = self.dashboard.layers.master
        for page in (self.dashboard, self.profile, self.report, self.settings):
            self.stack.addWidget(page)
        self.dashboard.layers.changed.connect(self._layers_changed)
        self.options = self.dashboard.layers.options()
        self.renderer = DebugView()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(25)
        self.navigate(0)
        self._start()

    def _tool(self, icon, label, action):
        tool = TransparentToolButton(icon, self)
        tool.setToolTip(label)
        tool.setAccessibleName(label)
        tool.clicked.connect(action)
        return tool

    def _display_driver(self, state):
        profile = state.get("profile")
        pending = state.get("phase") == "identifying" and not profile
        self.profile.show_driver(profile, pending=pending)
        self._rename(self.profile.name.text())

    def _rename(self, name):
        self.name = name
        if self.account.toolTip() != self.name:
            self.account.setText(self.name[:8])
            self.account.setToolTip(self.name)

    def _request_setup(self, action):
        if self.closing or self.restarting or self.pending_setup or not isinstance(self.source, int):
            return
        if self.worker is not None:
            box = MessageBox("结束本次监测？", "将关闭当前行程并释放摄像头。返回后会重新开始监测。", self)
            box.yesButton.setText("继续")
            box.cancelButton.setText("取消")
            if not box.exec():
                return
        self.pending_setup = action
        self.source_button.setEnabled(False)
        self.profile.set_available(False, live=True)
        self.message = "正在释放摄像头…"
        self._present()
        if self.worker is None:
            self._open_setup()
        else:
            self.worker.requestInterruption()

    def _open_setup(self):
        # The previous worker has finished its pipeline, trip and camera context managers.
        action = self.pending_setup
        self.data = {}
        self._display_driver({})
        self.report.refresh((), 0)
        self.dashboard.refresh({}, "", paused=False)
        self.renderer.close()
        error = ""
        try:
            if action == "handover":
                if run_handover(self.params, self.vehicle, parent=self):
                    error = "换驾测试中断，请检查摄像头和本地模型。"
            else:
                result = run_enrollment(self.params, self.vehicle, parent=self,
                                        manage_only=action == "manage", calibrate_only=action == "calibrate")
                if result in ("guest", "monitor", "saved"):
                    self.guest = result == "guest"
        except (OSError, RuntimeError, ValueError) as exc:
            error = f"驾驶员设置未完成。{exc}"
        finally:
            self.pending_setup = None
        if not self.closing:
            self._start()
            if error:
                self.profile.hint.setText(error)

    def _start(self):
        self.renderer.close()
        self.restarting = self.paused = False
        self.data = {}
        self.profile.clear_nickname()
        self._display_driver({})
        self.report.refresh((), 0)
        self.message = "正在初始化监测模块…"
        self.source_button.setEnabled(True)
        self.source_button.setText(self.source_name() if isinstance(self.source, int) else "本地视频")
        self.source_button.setToolTip("切换视频源 · " + self.source_name())
        self.profile.set_available(True, live=isinstance(self.source, int))
        params = self.params
        if self.guest:
            params = {**params, "identity": {"enabled": False}, "storage": {"enabled": False}}
        self.worker = MonitorThread(params, self.vehicle)
        self.worker.status.connect(self._status)
        self.worker.finished.connect(self._finished)
        self.worker.start()
        self._present()

    def source_name(self):
        return (f"摄像头 {self.source}" if isinstance(self.source, int)
                else Path(self.source).name[:24])

    def _status(self, text):
        self.message = text
        self._present()

    def _apply_modules(self, selected):
        # 不修改工作线程仍在使用的配置，旧管线退出后才创建新实例。
        updated = dict(self.params)
        for name in ("head_tracker", "eye_tracker", "behavior_tracker"):
            updated[name] = dict(updated.get(name) or {}, enabled=selected[name])
        updated["eye_tracker"]["gaze_enabled"] = selected["gaze_enabled"]
        self.params = updated
        self.restart(self.source)

    def _layers_changed(self):
        self.options = self.dashboard.layers.options()
        self.renderer.close()
        self._prepare_image()
        self._present()

    def _prepare_image(self):
        """仅对取出的最新帧绘制一次，普通重绘和缩放复用渲染结果。"""
        frame = self.data.get("frame")
        if frame is None:
            return
        captions = []
        if self.options is not None:
            self.renderer.intrinsics = self.data["intrinsics"]
            frame, captions = self.renderer.draw_layers(
                frame, self.data["state"], options=replace(self.options, face=False),
                fps=self.data.get("fps") or 0.0,
            )
        height, width = frame.shape[:2]
        # 保持绘制缓冲区与 QImage 同寿命，避免在主线程再次拷贝整帧。
        self.data["display_frame"] = frame
        self.data["image"] = QImage(frame.data, width, height, frame.strides[0],
                                    QImage.Format.Format_BGR888)
        self.data["captions"] = captions
        self.data["options"] = self.options

    def restart(self, source):
        if self.restarting or self.closing or self.pending_setup:
            return
        self.source = source
        if self.expanded:
            self.toggle_video()
        self.navigate(0)
        self.restarting = True
        self.profile.set_available(False, live=isinstance(self.source, int))
        self.source_button.setEnabled(False)
        self.message = "正在切换视频源…"
        self._present()
        if self.worker is not None:
            self.worker.requestInterruption()
        else:
            self._open_source()

    def _open_source(self):
        self.config.update(source=self.source, flip=self.source_menu.mirror.isChecked())
        self._start()

    def _finished(self):
        self.refresh()
        self.worker.deleteLater()
        self.worker = None
        if self.closing:
            self.close()
        elif self.pending_setup:
            self._open_setup()
        elif self.restarting:
            self._open_source()
        else:
            self.paused = False
            self._present()

    def refresh(self):
        if not self.worker or self.paused or self.restarting or self.closing or self.pending_setup:
            return
        snapshot = self.worker.take()
        if snapshot is None:
            return
        self.data = snapshot
        self._display_driver(snapshot["state"])
        self._prepare_image()
        if self.message == "正在初始化监测模块…":
            self.message = ""
        if self.page == 2:
            self.report.refresh(snapshot["events"], snapshot["count"])
        self._present()

    def toggle_pause(self):
        if not self.worker:
            self.restart(self.source)
        elif self.pause.isEnabled():
            self.paused = not self.paused
            if self.paused:
                self.worker.paused.set()
            else:
                self.worker.paused.clear()
            self._present()

    def _header(self):
        self.header = QFrame(self)
        self.header.setObjectName("header")
        self.root.addWidget(self.header)
        bar = QHBoxLayout(self.header)
        bar.setContentsMargins(20, 0, 8, 0)
        bar.setSpacing(10)
        bar.addWidget(label("SmartDMS", 22, INK, True))
        bar.addWidget(label("  智能驾驶员监测系统", 14, SLATE))
        bar.addStretch()
        for icon, title, action in (
            (QIcon(icon_pixmap("minimize")), "最小化", self.showMinimized),
            (QIcon(icon_pixmap("maximize")), "最大化 / 还原", self.toggle_max),
            (Icon.CLOSE, "关闭", self.close),
        ):
            bar.addWidget(self._tool(icon, title, action))

    def navigate(self, index):
        self.page = index
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav):
            button.setChecked(index == i)
        if index == 2:
            self.report.refresh(self.data.get("events", ()), self.data.get("count", 0))
        self._present()

    def toggle_video(self):
        if self.page != 0:
            return
        self.expanded = not self.expanded
        self.header.setVisible(not self.expanded)
        self.rail.setVisible(not self.expanded)
        self.dashboard.set_expanded(self.expanded)
        self._layout()
        self._present()

    def toggle_max(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def paintEvent(self, event):
        # 透明无边框窗口需主动绘制样式表背景，只让圆角外侧透明。
        option = QStyleOption()
        option.initFrom(self)
        with QPainter(self) as painter:
            self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, option, painter, self)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            square = self.isMaximized() or self.isFullScreen()
            for widget in (self, self.header, self.rail):
                widget.setProperty("square", square)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                widget.update()

    def _layout(self):
        compact = self.width() < 1240
        self.rail.setFixedWidth(70 if compact else 158)
        self.header.setFixedHeight(42 if self.height() < 730 else 48)
        self.account.setVisible(not compact)
        for button in self.nav:
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                      else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setFixedSize(self.rail.width() - 19, 48)
        pad = 0 if self.expanded else 10 if compact else 16
        self.stack.setContentsMargins(pad, pad, pad, pad)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout()

    def _present(self):
        busy = self.restarting or self.closing or self.pending_setup or (self.worker is not None and not self.data)
        if busy:
            title, hint = "准备中", ""
        elif self.worker is None:
            title, hint = "重新启动", "重新打开视频源"
        elif self.paused:
            title, hint = "继续监测", "继续监测（空格）"
        else:
            title, hint = "●  监测中", "暂停监测（空格）"
        if self.pause.text() != title:
            self.pause.setText(title)
            self.pause.setToolTip(hint)
            self.pause.setEnabled(not busy)
        if self.page == 0:
            self.dashboard.refresh(self.data, self.message, paused=self.paused)

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        edges = Qt.Edge(0)
        if pos.x() < 6:
            edges |= Qt.Edge.LeftEdge
        if pos.x() >= self.width() - 6:
            edges |= Qt.Edge.RightEdge
        if pos.y() < 6:
            edges |= Qt.Edge.TopEdge
        if pos.y() >= self.height() - 6:
            edges |= Qt.Edge.BottomEdge
        if edges and not self.isMaximized():
            self.windowHandle().startSystemResize(edges)
        elif pos.y() < self.header.height():
            self.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, event):
        if event.position().y() < self.header.height():
            self.toggle_max()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F11 or (self.expanded and event.key() == Qt.Key.Key_Escape):
            self.toggle_video()
        elif event.key() == Qt.Key.Key_H and not self.page:
            self.overlay.trigger()
        elif event.key() == Qt.Key.Key_Space and not self.page:
            self.toggle_pause()
        elif event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.worker is None:
            self.renderer.close()
            event.accept()
            return
        event.ignore()
        self.closing = True
        self.setEnabled(False)
        self._status("正在释放视频源…")
        self.worker.requestInterruption()
