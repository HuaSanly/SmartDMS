"""Smart-DMS 桌面主窗体，复用 Fluent 控件与单个监测线程。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QEvent, QTimer, Qt
from PyQt6.QtGui import QImage, QShortcut
from PyQt6.QtWidgets import QApplication
from qfluentwidgets import (
    FluentIcon as Icon, FluentTitleBar, FluentWindow, InfoBar, InfoBarPosition, MessageBox,
    NavigationAvatarWidget, NavigationDisplayMode, NavigationItemPosition, PillPushButton,
    Theme, ToolTipPosition, setTheme,
)

from identity import SQLiteIdentityRepository
from identity.enrollment import STYLES
from identity.paths import DriverPaths
from personalization.driver_data import DriverData
from utils import get_module_config, is_module_enabled

from ..debug_view import DebugView
from ..enrollment import run_enrollment_session
from ..handover import run_handover
from .dashboard import Dashboard
from .options import SourceFlyoutView
from .pages import ProfilePage, ReportPage, SettingsPage, apply_avatar
from .report_document import basis_text
from .session import LABELS, risk_badge
from .theme import StatusPill, attach_tooltip, load_mica_enabled, palette
from .video import preview_rect
from .voice_card import VoiceCard
from .worker import MonitorThread, ReviewThread

if TYPE_CHECKING:
    from interaction import LLMBridge


class MonitorTitleBar(FluentTitleBar):
    def __init__(self, parent):
        super().__init__(parent)
        self.pause = PillPushButton(Icon.SYNC, "准备中", self)
        self.pause.setCheckable(False)
        self.pause.setFixedSize(124, 32)
        self.risk = StatusPill(self, pulse_on_danger=True)
        self.hBoxLayout.insertSpacing(2, 32)
        self.hBoxLayout.insertWidget(3, self.pause)
        self.hBoxLayout.insertSpacing(4, 10)
        self.hBoxLayout.insertWidget(5, self.risk)
        self.archive = PillPushButton("结束行程", self)
        self.archive.setCheckable(False)
        self.archive.setFixedSize(94, 32)
        self.archive.setEnabled(False)
        self.hBoxLayout.insertSpacing(6, 10)
        self.hBoxLayout.insertWidget(7, self.archive)
        self.window().setWindowIcon(Icon.CAR.icon(color=palette().accent))


class MonitorWindow(FluentWindow):
    """所有 QWidget 操作均在主线程运行。"""

    def __init__(self, params: Mapping[str, Any], vehicle=None, *, llm_bridge: LLMBridge | None = None):
        super().__init__()
        self.vehicle = vehicle
        self.llm_bridge = llm_bridge
        self.params = dict(params)
        self.params["camera"] = dict(params.get("camera") or {})
        self.config = self.params["camera"]
        self.risk_enabled = (is_module_enabled("decision", self.params)
                             and is_module_enabled("risk", self.params["decision"]))
        self.source = self.config.get("source", 0)
        self.worker: MonitorThread | None = None
        self.review_worker: ReviewThread | None = None
        self.pending_review = None
        self.data = {}
        self.page = 0
        self.expanded = False
        self.cockpit_expanded = False
        self.archiving = False
        self.closing = False
        self.restarting = False
        self.pending_setup = None
        self._pending_target_user_id: str | None = None
        self._pending_delete_user_id: str | None = None
        self.guest = False
        self.stopping = self.paused = False
        self.message = "正在初始化监测模块…"
        self.name = "访客模式"
        self._account_avatar_key: tuple[str, str | None, float | None] | None = None
        dialogue_cfg = get_module_config("dialogue", get_module_config("interaction", self.params))
        self._default_wake_words = tuple(dialogue_cfg.get("wake_words") or ("你好小安", "小安小安"))
        self._active_wake_words: tuple[str, ...] | None = None
        setTheme(Theme.LIGHT, save=False)
        self.setTitleBar(MonitorTitleBar(self))
        self.navigationInterface.displayModeChanged.connect(self.titleBar.raise_)
        self.setWindowTitle("Smart-DMS · 智能驾驶员监测系统")
        self.setCustomBackgroundColor("#f3f3f3", "#f3f3f3")
        self.setMicaEffectEnabled(load_mica_enabled())
        self.pause = self.titleBar.pause
        self.risk = self.titleBar.risk
        self.setMinimumSize(960, 540)
        area = QApplication.primaryScreen().availableGeometry()
        factor = min(1, area.width() * .94 / 1672, area.height() * .94 / 941)
        self.resize(round(1672 * factor), round(941 * factor))
        self.move(area.center() - self.rect().center())
        self.navigationInterface.setReturnButtonVisible(False)
        self.navigationInterface.setExpandWidth(200)
        self.navigationInterface.setMinimumExpandWidth(1120)
        self.profile = ProfilePage(self, self.params)
        self.profile.setupRequested.connect(self._request_setup)
        self.profile.recalibrateRequested.connect(
            lambda user_id: self._request_setup("calibrate", target_user_id=user_id)
        )
        self.profile.profileUpdated.connect(self._on_profile_updated)
        self.profile.profileDeleteRequested.connect(self._request_delete_profile)
        self.profile.renamed.connect(self._rename)
        self.report = ReportPage(self, self.params)
        self.titleBar.archive.clicked.connect(self.archive_trip)
        self.report.archiveRequested.connect(self.archive_trip)
        self.report.voice.clicked.connect(self._toggle_review)
        self.settings = SettingsPage(self, self.params)
        self.settings.modulesRequested.connect(self._apply_modules)
        self.settings.micaChanged.connect(self.setMicaEffectEnabled)
        ui_config = get_module_config("ui", self.params)
        self.voice = VoiceCard(self)
        self.settings.voiceSettingsRequested.connect(self._voice_settings)
        self.settings.handoverRequested.connect(lambda: self._request_setup("handover"))
        self.dashboard = Dashboard(get_module_config("overlays", ui_config), self.voice, self)
        self.tools = self.dashboard.tools
        self.source_button = self.tools.source_button
        self.source_menu = SourceFlyoutView(self.config, self.source_button)
        self.source_menu.requested.connect(self.restart)
        self.source_menu.resolutionChanged.connect(self._change_resolution)
        self.source_button.clicked.connect(self.source_menu.open_flyout)
        self.pause.clicked.connect(self.toggle_pause)
        self.pause.setEnabled(False)
        attach_tooltip(self.pause, "正在准备监测模块", ToolTipPosition.BOTTOM)
        self.dashboard.reportRequested.connect(self._show_trip)
        self.dashboard.cockpitExpandRequested.connect(self.toggle_cockpit)
        self.tools.expand.clicked.connect(self.toggle_video)
        self.overlay = self.tools.layers.master
        # 保留原 navigate 顺序。侧栏按使用频率排列，档案使用独立的头像路由。
        self.pages = (self.dashboard, self.profile, self.report, self.settings)
        for page, key in zip(self.pages, ("dashboard", "profile", "report", "settings")):
            page.setObjectName(key + "Interface")
        self.addSubInterface(self.dashboard, Icon.HOME, "实时监测", isTransparent=True)
        self.addSubInterface(self.report, Icon.DOCUMENT, "行程复盘", isTransparent=True)
        self.stackedWidget.addWidget(self.profile)
        self.profile.setProperty("isStackedTransparent", True)
        self.account = NavigationAvatarWidget(self.name, parent=self)
        self.account.isSelectable = True
        self.account.avatar.setText(self.name[0])
        self.navigationInterface.addWidget(
            self.profile.objectName(), self.account, lambda: self.switchTo(self.profile),
            NavigationItemPosition.BOTTOM, "驾驶员",
        )
        self.addSubInterface(self.settings, Icon.SETTING, "系统设置",
                             NavigationItemPosition.BOTTOM, isTransparent=True)
        self.stackedWidget.currentChanged.connect(self._page_changed)
        self.dashboard.eventRequested.connect(self._show_event)
        self.risk.pulse.valueChanged.connect(self.dashboard.video.set_alert)
        self.risk.pulse.stateChanged.connect(self._pulse_changed)
        self.tools.layers.changed.connect(self._layers_changed)
        self.options = self.tools.layers.options()
        self.renderer = DebugView()
        # Fluent 按钮获得焦点后仍允许空格切换会话，子页面的输入框保留正常编辑行为。
        self.pause_shortcut = QShortcut(Qt.Key.Key_Space, self)
        self.pause_shortcut.setAutoRepeat(False)
        self.pause_shortcut.activated.connect(self.toggle_pause)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(25)
        self._start()

    def _display_driver(self, state):
        profile = state.get("profile")
        pending = state.get("phase") == "identifying" and not profile
        self.profile.show_driver(profile, pending=pending)
        display_name = (profile.get("name") or "已识别驾驶员") if profile else ("身份识别中" if pending else "访客模式")
        avatar_path = self.profile.paths.resolve_avatar(profile) if profile else None
        self._rename(display_name, avatar_path=avatar_path)
        style = (profile or {}).get("voice_style")
        self.voice.set_style(STYLES.get(style, ("",))[0])
        self._sync_driver_wake_words(profile)

    def _sync_driver_wake_words(self, profile) -> None:
        extra = (profile or {}).get("extra_params") or {}
        custom = extra.get("wake_words") or ()
        target = tuple(custom) if custom else self._default_wake_words
        if target == self._active_wake_words:
            return
        try:
            if self.voice.session is not None and self.voice.session.set_wake_words(target):
                self._active_wake_words = target
        except (ValueError, RuntimeError):
            pass

    def _rename(self, name, *, avatar_path: Path | None = None):
        if not name:
            return
        mtime = avatar_path.stat().st_mtime if (avatar_path and avatar_path.is_file()) else None
        key = (name, str(avatar_path) if avatar_path else None, mtime)
        if key == self._account_avatar_key:
            return
        self._account_avatar_key = key
        self.name = name
        self.account.setName(name)
        apply_avatar(self.account.avatar, name, avatar_path, 12)
        self.account.setToolTip(name)
        self.account.update()

    def _on_profile_updated(self, updated_profile) -> None:
        if self.worker is not None:
            self.worker.apply_profile_update(updated_profile)
        active = (self.data.get("state") or {}).get("profile")
        if active and active.get("user_id") == updated_profile.user_id:
            merged = dict(active)
            fresh = updated_profile.as_pipeline_mapping()
            merged.update(
                name=fresh.get("name"),
                voice_style=fresh.get("voice_style"),
                seat_position_pct=fresh.get("seat_position_pct"),
                cabin_temperature_c=fresh.get("cabin_temperature_c"),
                extra_params=fresh.get("extra_params") or {},
            )
            self.data["state"] = {**self.data["state"], "profile": merged}
            self._display_driver(self.data["state"])

    def _request_delete_profile(self, user_id: str) -> None:
        if self.review_worker or self.closing or self.stopping or self.restarting or self.pending_setup:
            return
        if self.worker is None:
            self._perform_delete(user_id)
            return
        self.resume_after_setup = True
        self._pending_delete_user_id = user_id
        self.pending_setup = "delete"
        self.voice.bind(None)
        self.source_button.setEnabled(False)
        self._setup_available(False, live=isinstance(self.source, int))
        self.message = "正在结束当前会话以删除档案…"
        self._present()
        self.worker.requestInterruption()

    def _perform_delete(self, user_id: str) -> None:
        paths = DriverPaths.from_config(self.params)
        try:
            repo = SQLiteIdentityRepository(paths.database)
            DriverData(repo, paths.memory, paths.reports).delete(user_id)
        except Exception as exc:
            InfoBar.error("删除档案失败", str(exc), parent=self.stackedWidget,
                          position=InfoBarPosition.TOP_RIGHT)
            return
        self.profile.show_list()
        self.report.show_list()
        InfoBar.success("已删除驾驶员档案", "相关人脸特征、照片、头像与记录已清除。",
                        parent=self.stackedWidget, position=InfoBarPosition.TOP_RIGHT)

    def _setup_available(self, enabled, *, live):
        self.profile.set_available(enabled, live=live)
        self.settings.set_handover_available(enabled, live=live)

    def _voice_settings(self):
        if not self.voice.open_settings():
            InfoBar.info("语音对话暂不可用", "请启用语音提醒与对话，并等待监测启动完成。",
                         parent=self.stackedWidget, position=InfoBarPosition.TOP_RIGHT)

    def _request_setup(self, action, *, target_user_id: str | None = None):
        if (self.review_worker or self.closing or self.stopping or self.restarting
                or self.pending_setup or not isinstance(self.source, int)):
            return
        self.resume_after_setup = self.worker is not None
        self.pending_setup = action
        self._pending_target_user_id = target_user_id
        self.voice.bind(None)
        self.source_button.setEnabled(False)
        self._setup_available(False, live=True)
        self.message = "正在释放主摄像头…"
        self._present()
        if self.worker is None:
            self._open_setup()
        else:
            self.worker.requestInterruption()

    def _open_setup(self):
        # The previous worker has finished its pipeline, trip and camera context managers.
        action = self.pending_setup
        target_user_id = self._pending_target_user_id
        delete_user_id = self._pending_delete_user_id
        resume = self.resume_after_setup
        self.data = {}
        self._source_size = None
        self._display_driver({})
        self.dashboard.refresh({}, "", paused=False)
        self.renderer.close()
        error = ""
        saved_profile = None
        existing_id = None
        result = None
        try:
            if action == "delete" and delete_user_id:
                self._perform_delete(delete_user_id)
            elif action == "handover":
                if run_handover(self.params, self.vehicle, parent=self):
                    error = "换驾测试中断，请检查摄像头和本地模型。"
            else:
                result, saved_profile, existing_id = run_enrollment_session(
                    self.params, self.vehicle, parent=self,
                    manage_only=action == "manage",
                    calibrate_only=action == "calibrate",
                    target_user_id=target_user_id,
                )
                if result in ("guest", "monitor", "saved"):
                    self.guest = result == "guest"
                    resume = resume or result in ("guest", "monitor")
        except (OSError, RuntimeError, ValueError) as exc:
            error = f"驾驶员设置未完成：{exc}"
        finally:
            self.pending_setup = None
            self._pending_target_user_id = None
            self._pending_delete_user_id = None
        if not self.closing:
            if action != "delete":
                self.profile.refresh_library()
            if result == "existing" and existing_id:
                self.navigate(1)
                self.profile.open_profile(existing_id)
                InfoBar.info("已定位到已有档案", "该驾驶员已注册，可直接查看或编辑个人档案。",
                             parent=self.stackedWidget, position=InfoBarPosition.TOP_RIGHT)
            elif result in ("saved", "monitor") and saved_profile is not None:
                self.navigate(1)
                self.profile.open_profile(saved_profile.user_id)
                title = "姿态校准已更新" if action == "calibrate" else "驾驶员档案已创建"
                InfoBar.success(title, saved_profile.name or "已完成个人档案保存",
                                parent=self.stackedWidget, position=InfoBarPosition.TOP_RIGHT)
            if resume:
                self._start()
            else:
                self._stopped()
            if error:
                self.profile.hint.setText(error)

    def _start(self):
        self.report.voice_status.clear()
        self.renderer.close()
        self.restarting = self.stopping = self.paused = False
        self.data = {}
        self._source_size = None
        self._active_wake_words = None
        self._display_driver({})
        self.message = "正在初始化监测模块…"
        self.dashboard.refresh({}, self.message, paused=False)
        self.source_button.setEnabled(True)
        self.source_button.setText(self.source_name() if isinstance(self.source, int) else "本地视频")
        attach_tooltip(self.source_button, "切换视频源 · " + self.source_name(), ToolTipPosition.BOTTOM)
        self._setup_available(True, live=isinstance(self.source, int))
        params = self.params
        if self.guest:
            params = {**params, "identity": {"enabled": False}, "storage": {"enabled": False}}
        self.worker = MonitorThread(params, self.vehicle, llm_bridge=self.llm_bridge)
        self.voice.bind(self.worker.voice)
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
        if self.review_worker or self.restarting or self.stopping or self.closing or self.pending_setup:
            return
        # 不修改工作线程仍在使用的配置，旧管线退出后才创建新实例。
        updated = dict(self.params)
        for name in ("head_tracker", "eye_tracker", "behavior_tracker", "decision", "identity", "storage", "interaction"):
            updated[name] = dict(updated.get(name) or {}, enabled=selected[name])
        updated["eye_tracker"]["gaze_enabled"] = selected["gaze_enabled"]
        updated["interaction"]["post_alert_assist"] = selected["post_alert_assist"]
        self.risk_enabled = selected["decision"] and is_module_enabled("risk", updated["decision"])
        if self.guest and any(selected[key] != is_module_enabled(key, self.params) for key in ("identity", "storage")):
            self.guest = False
        self.params = updated
        self.restart(self.source)
        InfoBar.info("正在重启监测", "已应用检测模块设置", parent=self.stackedWidget,
                     position=InfoBarPosition.TOP_RIGHT)

    def _layers_changed(self):
        self.options = self.tools.layers.options()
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
        self.data["preview_rect"] = preview_rect(self.data["image"], camera=isinstance(self.source, int))
        self.data["captions"] = captions
        self.data["options"] = self.options
        image = self.data.get("image")
        if self._source_size != image.size():
            self._source_size = image.size()
            self.source_button.setToolTip(
                f"切换视频源 · {self.source_name()} · {image.width()} × {image.height()}"
            )

    def restart(self, source):
        if self.review_worker or self.restarting or self.stopping or self.closing or self.pending_setup:
            return
        self.source = source
        if self.expanded:
            self.toggle_video()
        if self.cockpit_expanded:
            self.toggle_cockpit()
        self.navigate(0)
        self.restarting = True
        self.voice.bind(None)
        self._setup_available(False, live=isinstance(self.source, int))
        self.source_button.setEnabled(False)
        self.data = {}
        self.message = "正在切换视频源…"
        self._present()
        if self.worker is not None:
            self.worker.requestInterruption()
        else:
            self._open_source()

    def _change_resolution(self):
        if isinstance(self.source, int):
            self.source_menu.dismiss()
            self.restart(self.source)

    def _open_source(self):
        self.config.update(source=self.source, flip=self.source_menu.mirror.isChecked())
        if isinstance(self.source, int):
            self.config["width"], self.config["height"] = self.source_menu.resolution.currentData()
        self._start()

    def _finished(self):
        self.refresh()
        self.voice.bind(None)
        self.worker.wait()
        archived = self.worker.archived
        session = self.worker.review_session
        self.worker.deleteLater()
        self.worker = None
        if self.closing:
            self.close()
        elif self.archiving:
            self.archiving = False
            self._start()
            if self.page == 2:
                self.report.show_list()
                self.report.reset_filters()
            action = InfoBar.success if archived else InfoBar.error
            action("当前行程已保存" if archived else "行程保存失败", "已重新启动监测",
                   parent=self.stackedWidget, position=InfoBarPosition.TOP_RIGHT)
        elif self.pending_review:
            self._stopped()
            self._start_review(session)
        elif self.stopping:
            self._stopped()
        elif self.pending_setup:
            self._open_setup()
        elif self.restarting:
            self._open_source()
        else:
            self._present()

    def refresh(self):
        if not self.worker or self.restarting or self.stopping or self.closing or self.pending_setup:
            return
        snapshot = self.worker.take()
        if snapshot is None:
            return
        self.data = snapshot
        self._display_driver(snapshot["state"])
        if self.message == "正在初始化监测模块…":
            self.message = ""
        self._present()

    def _stopped(self):
        self.stopping = self.paused = False
        self.data = {}
        self._source_size = None
        self.report.show_list()
        self.message = "会话已结束，点击“开始监测”开启新一轮会话"
        self.renderer.close()
        self._active_wake_words = None
        self._display_driver({})
        self.dashboard.refresh({}, self.message, paused=False)
        self.source_button.setEnabled(True)
        self._setup_available(True, live=isinstance(self.source, int))
        self._present()

    def _toggle_review(self):
        from personalization.driver_dialogue import REVIEW_KEY_REQUIRED, configured_review_assistant, review_mode_message

        if self.review_worker:
            self.review_worker.requestInterruption()
            self.report.voice.setEnabled(False)
            return
        if not self.report.voice.isEnabled():
            return
        config = get_module_config("interaction", self.params)
        assistant = configured_review_assistant(config)
        if assistant is None and config.get("review_assistant_enabled", True):
            self.report.voice_status.setText(REVIEW_KEY_REQUIRED)
            return
        worker = self.worker
        user_id = self.data["state"]["profile"]["user_id"]
        notice = "请停车后使用。开始后会结束当前监测、保存报告并打开麦克风。\n" + review_mode_message(assistant)
        box = MessageBox("语音复盘", notice, self)
        box.yesButton.setText("开始复盘")
        box.cancelButton.setText("取消")
        if not box.exec() or self.worker is not worker or not self.report.voice.isEnabled():
            return
        if (self.data.get("state", {}).get("profile") or {}).get("user_id") != user_id:
            self.report.voice_status.setText("驾驶员已切换，请重新确认。")
            return
        self.pending_review = (user_id, assistant)
        self.report.voice_status.setText("正在保存报告并释放监测设备…")
        self.toggle_pause()

    def _start_review(self, session):
        user_id, assistant = self.pending_review
        self.pending_review = None
        if session is None:
            self.report.voice_status.setText("报告保存失败或驾驶员身份未确认，请重新监测。")
            self._present()
            return
        self.source_button.setEnabled(False)
        self._setup_available(False, live=isinstance(self.source, int))
        self.review_worker = ReviewThread(session, get_module_config("interaction", self.params), assistant, user_id)
        self.review_worker.status.connect(self.report.voice_status.setText)
        self.review_worker.finished.connect(self._review_finished)
        self.review_worker.start()
        self._present()

    def _review_finished(self):
        self.review_worker.wait()
        self.review_worker.deleteLater()
        self.review_worker = None
        if self.closing:
            self.close()
            return
        self.source_button.setEnabled(True)
        self._setup_available(True, live=isinstance(self.source, int))
        self._present()

    def archive_trip(self):
        if self.worker is None or not self.titleBar.archive.isEnabled():
            return
        self.archiving = True
        self.toggle_pause()

    def toggle_pause(self):
        if not self.pause.isEnabled():
            return
        if self.worker is None:
            self._start()
            return
        self.stopping = True
        self.message = "正在结束会话…"
        self.voice.bind(None)
        self.source_button.setEnabled(False)
        self._setup_available(False, live=isinstance(self.source, int))
        self.worker.requestInterruption()
        self._present()

    def navigate(self, index):
        self.switchTo(self.pages[index])

    def _page_changed(self, index):
        if self.expanded and self.stackedWidget.widget(index) != self.dashboard:
            self.toggle_video()
        if self.cockpit_expanded and self.stackedWidget.widget(index) != self.dashboard:
            self.toggle_cockpit()
        self.tools.more.setChecked(False)
        self.page = self.pages.index(self.stackedWidget.widget(index))
        if self.page == 1:
            self.profile.refresh_library()
        if self.page != 2:
            self.report.cancel_summary()
        self._sync_activity()
        self._present()

    def _show_trip(self):
        if self.page == 2:
            self.report.show_list()
        else:
            self.navigate(2)

    def _show_event(self, item):
        if item is None:
            return
        explanation = basis_text({"level": 2 if item.severe else 1, "decision_basis": item.basis})
        InfoBar.info(LABELS.get(item.label, item.label), explanation, parent=self.stackedWidget,
                     duration=5500, position=InfoBarPosition.TOP_RIGHT)

    def toggle_video(self):
        if self.page != 0:
            return
        if self.cockpit_expanded:
            self.toggle_cockpit()
        self.expanded = not self.expanded
        self.titleBar.setVisible(not self.expanded)
        self.navigationInterface.setVisible(not self.expanded)
        self.widgetLayout.setContentsMargins(0, 0 if self.expanded else 48, 0, 0)
        self.dashboard.set_expanded(self.expanded)
        if self.expanded:
            self.dashboard.setFocus()
        self._sync_activity()
        self._present()

    def toggle_cockpit(self):
        if self.page != 0:
            return
        if self.expanded:
            self.toggle_video()
        self.cockpit_expanded = not self.cockpit_expanded
        self.titleBar.setVisible(not self.cockpit_expanded)
        self.navigationInterface.setVisible(not self.cockpit_expanded)
        self.widgetLayout.setContentsMargins(0, 0 if self.cockpit_expanded else 48, 0, 0)
        self.dashboard.set_cockpit_expanded(self.cockpit_expanded)
        if self.cockpit_expanded:
            self.dashboard.setFocus()
        self._sync_activity()
        self._present()

    def showEvent(self, event):
        super().showEvent(event)
        self._present()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not getattr(self, "navigationInterface", None):
            return
        panel = self.navigationInterface.panel
        if (self.width() >= 1120 and event.oldSize().width() < 1120
                and panel.displayMode == NavigationDisplayMode.COMPACT):
            panel.expand(useAni=event.oldSize().isValid())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "dashboard"):
            self._sync_activity()
            if not self.isMinimized():
                self._present()

    def _pulse_changed(self, state):
        if state == self.risk.pulse.State.Stopped:
            self.dashboard.video.set_alert(0.)

    def _sync_activity(self):
        self.risk.set_active(self.page == 0 and not self.isMinimized())
        self.voice.sync_activity()
        self.dashboard.video.ring.sync_animation()
        cockpit = self.dashboard.cards["cockpit"]
        if self.isMinimized() or self.page != 0 or self.expanded:
            cockpit.suspend()
        else:
            cockpit.viewport.resume()

    def _present(self):
        busy = (self.review_worker is not None or self.pending_review is not None
                or self.restarting or self.stopping or self.closing or self.pending_setup is not None
                or (self.worker is not None and not self.data))
        if self.review_worker:
            title, hint, icon = "语音复盘中", "结束复盘后可重新开始监测", Icon.SYNC
        elif self.archiving:
            title, hint, icon = "正在保存…", "保存后自动开始下一段行程", Icon.SYNC
        elif self.stopping:
            title, hint, icon = "正在结束…", "正在保存行程并释放视频源", Icon.SYNC
        elif busy:
            title, hint, icon = "准备中", "正在准备监测模块", Icon.SYNC
        elif self.worker is None:
            title, hint, icon = "开始监测", "开启新一轮监测会话（空格）", Icon.PLAY
        else:
            title, hint, icon = "监测中", "结束当前监测会话（空格）", Icon.PAUSE
        storage = not self.guest and is_module_enabled("storage", self.params)
        available = (storage and not busy and self.worker is not None and self.worker.isRunning()
                     and self.worker.report_path is not None)
        if not storage:
            reason = "当前未启用行程存储"
        elif busy or self.worker is None:
            reason = "监测就绪后可结束并保存行程"
        else:
            reason = "结束并保存当前行程报告" if available else "当前行程存储不可用"
        for button in (self.titleBar.archive, self.report.archive):
            button.setEnabled(available)
            if button.toolTip() != reason:
                attach_tooltip(button, reason, ToolTipPosition.BOTTOM)
        profile = self.data.get("state", {}).get("profile") or {}
        can_review = available and profile.get("user_id") and is_module_enabled("interaction", self.params)
        self.report.voice.setText("结束复盘" if self.review_worker else "语音复盘")
        can_stop = self.review_worker and not self.review_worker.isInterruptionRequested()
        self.report.voice.setEnabled(bool(can_review or can_stop))
        self.pause.setEnabled(not busy)
        self.pause_shortcut.setEnabled(self.page == 0 and not busy)
        if self.pause.text() != title:
            self.pause.setText(title)
            self.pause.setIcon(icon)
            attach_tooltip(self.pause, hint, ToolTipPosition.BOTTOM)
        if self.worker is None or busy:
            self.risk.set_status("风险待检测", "idle")
        elif not self.risk_enabled:
            self.risk.set_status("风险未启用", "idle")
        else:
            self.risk.set_status(*risk_badge(self.data.get("state", {})))
        if self.page == 0 and self.isVisible() and not self.isMinimized():
            # 非监测页只消费最新快照，恢复显示时再绘制最新帧。
            if "frame" in self.data and "image" not in self.data:
                self._prepare_image()
            self.dashboard.refresh(self.data, self.message, paused=self.paused)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.tools.more.isChecked():
            self.tools.more.setChecked(False)
        elif self.cockpit_expanded and event.key() == Qt.Key.Key_Escape:
            self.toggle_cockpit()
        elif event.key() == Qt.Key.Key_F11 or (self.expanded and event.key() == Qt.Key.Key_Escape):
            self.toggle_video()
        elif event.key() == Qt.Key.Key_H and not self.page:
            self.overlay.trigger()
        elif event.key() == Qt.Key.Key_Space and not self.page:
            if not event.isAutoRepeat():
                self.toggle_pause()
        elif event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.report.cancel_summary()
        if self.review_worker:
            event.ignore()
            self.closing = True
            self.setEnabled(False)
            self.review_worker.requestInterruption()
            return
        if hasattr(self, "dashboard") and "cockpit" in self.dashboard.cards:
            self.dashboard.cards["cockpit"].suspend()
        if self.worker is None or not self.worker.isRunning():
            self.closing = True
            self.voice.bind(None)
            self.timer.stop()
            self.renderer.close()
            super().closeEvent(event)
            return
        event.ignore()
        self.closing = True
        self.voice.bind(None)
        self.setEnabled(False)
        self._status("正在释放视频源…")
        self.worker.requestInterruption()
