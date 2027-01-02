"""会话档案、行程报告和桌面设置。"""

from __future__ import annotations

from pathlib import Path
import sqlite3

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QImage, QPixmap
from PyQt6.QtWidgets import (
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    AvatarWidget, BodyLabel, CaptionLabel, CheckBox, ComboBox, FluentIcon as Icon, InfoBar,
    InfoBarPosition, LineEdit, MessageBox, PrimaryPushButton, PushButton, SettingCard,
    SettingCardGroup, SimpleCardWidget, SmoothScrollArea, StrongBodyLabel, SubtitleLabel,
    SwitchSettingCard, TitleLabel,
)

from identity.contracts import DriverProfile
from identity.enrollment import STYLES
from identity.media import remove_media_file, save_avatar_file, validate_wake_words
from identity.paths import DriverPaths
from identity.sqlite_repository import SQLiteIdentityRepository
from interaction.library import VoiceLibrary
from utils import get_module_config, is_module_enabled, resolve_path

from .history import ReportPage as ReportPage
from .report_ai import configuration
from .session import number
from .theme import (
    DMSIcon, StatusPill, load_mica_enabled, palette, save_mica_enabled,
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


def apply_avatar(widget: AvatarWidget, name: str, avatar_path: Path | None, radius: int) -> None:
    """Display uploaded custom avatar if present, otherwise fallback to the first character."""
    display = (name or "访").strip() or "访"
    if avatar_path is not None and avatar_path.is_file():
        pixmap = QPixmap(str(avatar_path))
        if not pixmap.isNull():
            widget.setImage(pixmap)
            widget.setRadius(radius)
            return
    widget.setImage(QImage())
    widget.setRadius(radius)
    widget.setText(display[0])


def _render_photo_label(label: QLabel, photo_path: Path | None, size: int = 88) -> None:
    if photo_path is not None and photo_path.is_file():
        pixmap = QPixmap(str(photo_path))
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                size, size,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            x = max(0, (scaled.width() - size) // 2)
            y = max(0, (scaled.height() - size) // 2)
            label.setPixmap(scaled.copy(x, y, size, size))
            label.setText("")
            return
    label.setPixmap(QPixmap())
    label.setText("暂无照片")


class DriverSummaryCard(SimpleCardWidget):
    """档案管理概要卡片：直接展示概要信息并提供「修改」与「删除」两个按钮。"""

    editRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)

    def __init__(self, profile: DriverProfile, avatar_path: Path | None, *, active: bool, parent=None):
        super().__init__(parent)
        self.user_id = profile.user_id
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 14, 18, 14)
        row.setSpacing(14)

        avatar = AvatarWidget(self)
        glow = QColor(palette().glow)
        avatar.setBackgroundColor(glow, glow)
        display = profile.name or "未命名驾驶员"
        apply_avatar(avatar, display, avatar_path, 24)
        row.addWidget(avatar)

        info = QVBoxLayout()
        info.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = StrongBodyLabel(display, self)
        title.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(title)
        if active:
            badge = StatusPill(self)
            badge.set_status("当前驾驶", "normal")
            top.addWidget(badge)
        top.addStretch()
        info.addLayout(top)

        extra = profile.extra_params or {}
        style_label = STYLES.get(profile.voice_style or "neutral", ("简洁直接",))[0]
        wake_words = extra.get("wake_words") or []
        wake_text = "、".join(wake_words) if wake_words else "默认唤醒词"
        if profile.calibration.ear_base is not None:
            cal_text = f"EAR {profile.calibration.ear_base:.3f}（已校准）"
        else:
            cal_text = "默认基线"
        comfort = []
        if profile.seat_position_pct is not None:
            comfort.append(f"座椅 {profile.seat_position_pct:g}%")
        if profile.cabin_temperature_c is not None:
            comfort.append(f"空调 {profile.cabin_temperature_c:g}°C")
        line1 = CaptionLabel(f"播报：{style_label}  ·  唤醒词：{wake_text}", self)
        line1.setWordWrap(True)
        info.addWidget(line1)
        summary_parts = [cal_text, *comfort]
        line2 = CaptionLabel("  ·  ".join(summary_parts), self)
        line2.setWordWrap(True)
        info.addWidget(line2)
        row.addLayout(info, 1)

        self.edit_button = PushButton(Icon.EDIT, "修改", self)
        self.edit_button.clicked.connect(lambda: self.editRequested.emit(self.user_id))
        self.delete_button = PushButton(Icon.DELETE, "删除", self)
        self.delete_button.setStyleSheet("PushButton { color: #b32435; }")
        self.delete_button.clicked.connect(lambda: self.deleteRequested.emit(self.user_id))
        row.addWidget(self.edit_button)
        row.addWidget(self.delete_button)


class ProfilePage(Page):
    setupRequested = pyqtSignal(str)
    recalibrateRequested = pyqtSignal(str)
    profileUpdated = pyqtSignal(object)
    profileDeleteRequested = pyqtSignal(str)
    renamed = pyqtSignal(str)

    def __init__(self, parent, params=None):
        super().__init__("驾驶员", "直接查看、注册、修改或删除本机驾驶员档案，无需额外身份验证。", parent)
        self.params = dict(params or {})
        self.paths = DriverPaths.from_config(self.params)
        self.database = self.paths.database
        self._active_profile: dict | None = None
        self._active_pending = False
        self._profiles: list[DriverProfile] = []
        self._view_mode = "home"  # "home" | "manage" | "manage_edit"
        self._selected_id: str | None = None
        self._editing = False
        self._camera_enabled = True
        self._camera_live = False
        self.voice_style = "neutral"
        self._future = None

        # ── 常驻顶部栏（访客模式与已识别个人界面共用） ──
        self.top_card = SimpleCardWidget(self)
        top_box = QVBoxLayout(self.top_card)
        top_box.setContentsMargins(20, 16, 20, 14)
        top_box.setSpacing(8)
        header = QHBoxLayout()
        header.setSpacing(10)
        status_col = QVBoxLayout()
        status_col.setSpacing(4)
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.name = self.display_name = SubtitleLabel("访客模式", self.top_card)
        self.name.setTextFormat(Qt.TextFormat.PlainText)
        self.status = StatusPill(self.top_card)
        status_row.addWidget(self.name)
        status_row.addWidget(self.status)
        status_row.addStretch()
        status_col.addLayout(status_row)
        self.subtitle = CaptionLabel("当前使用系统默认参数。", self.top_card)
        status_col.addWidget(self.subtitle)
        header.addLayout(status_col, 1)

        self.primary = self.enroll_button = PrimaryPushButton(Icon.ADD, "注册新驾驶员", self.top_card)
        self.primary.clicked.connect(lambda: self.setupRequested.emit("enroll"))
        self.manage_button = PushButton(Icon.PEOPLE, "管理已有档案", self.top_card)
        self.manage_button.clicked.connect(self.show_manage)
        header.addWidget(self.primary)
        header.addWidget(self.manage_button)
        top_box.addLayout(header)
        self.hint = CaptionLabel(self.top_card)
        self.hint.setWordWrap(True)
        top_box.addWidget(self.hint)
        self.body.addWidget(self.top_card)

        # ── 访客模式说明卡片（仅主视图未识别驾驶员时显示） ──
        self.guest_card = SimpleCardWidget(self)
        guest_layout = QVBoxLayout(self.guest_card)
        guest_layout.setContentsMargins(22, 20, 22, 20)
        guest_layout.setSpacing(6)
        guest_layout.addWidget(StrongBodyLabel("当前为访客模式", self.guest_card))
        self.guest_hint = CaptionLabel(
            "正视摄像头将自动识别已注册驾驶员；也可以随时点击上方「注册新驾驶员」或「管理已有档案」。",
            self.guest_card,
        )
        self.guest_hint.setWordWrap(True)
        guest_layout.addWidget(self.guest_hint)
        self.body.addWidget(self.guest_card)

        # ── 管理已有档案视图（直接展示所有档案概要 + 修改/删除按钮） ──
        self.manage_view = self.list_view = QWidget(self)
        manage_layout = QVBoxLayout(self.manage_view)
        manage_layout.setContentsMargins(0, 0, 0, 0)
        manage_layout.setSpacing(12)

        manage_bar = QHBoxLayout()
        manage_bar.setSpacing(10)
        self.manage_back_button = PushButton(Icon.RETURN, "返回", self.manage_view)
        self.manage_back_button.clicked.connect(self.show_home)
        self.manage_title = SubtitleLabel("管理已有档案", self.manage_view)
        self.manage_enroll_button = PrimaryPushButton(Icon.ADD, "注册新驾驶员", self.manage_view)
        self.manage_enroll_button.clicked.connect(lambda: self.setupRequested.emit("enroll"))
        manage_bar.addWidget(self.manage_back_button)
        manage_bar.addWidget(self.manage_title)
        manage_bar.addStretch()
        manage_bar.addWidget(self.manage_enroll_button)
        manage_layout.addLayout(manage_bar)

        self.cards_container = QWidget(self.manage_view)
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 0, 0)
        self.cards_layout.setSpacing(10)
        manage_layout.addWidget(self.cards_container)

        self.empty_card = SimpleCardWidget(self.manage_view)
        empty_layout = QVBoxLayout(self.empty_card)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.setSpacing(8)
        empty_layout.addWidget(StrongBodyLabel("暂无已注册驾驶员档案", self.empty_card))
        empty_hint = CaptionLabel(
            "点击右上角「注册新驾驶员」，自动释放主摄像头并进入快速姿态校准。",
            self.empty_card,
        )
        empty_hint.setWordWrap(True)
        empty_layout.addWidget(empty_hint)
        manage_layout.addWidget(self.empty_card)
        self.body.addWidget(self.manage_view)

        # ── 个人档案详情/编辑视图（当前驾驶员主页 & 从管理页点「修改」共用） ──
        self.detail_view = QWidget(self)
        detail_layout = QVBoxLayout(self.detail_view)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(14)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(10)
        self.back_button = PushButton(Icon.RETURN, "返回档案管理", self.detail_view)
        self.back_button.clicked.connect(self.show_manage)
        self.detail_section_title = StrongBodyLabel("个人档案", self.detail_view)
        nav_row.addWidget(self.back_button)
        nav_row.addWidget(self.detail_section_title)
        nav_row.addStretch()
        self.edit_button = PushButton(Icon.EDIT, "修改", self.detail_view)
        self.edit_button.clicked.connect(lambda: self._set_editing(True))
        self.delete_button = PushButton(Icon.DELETE, "删除", self.detail_view)
        self.delete_button.setStyleSheet("PushButton { color: #b32435; }")
        self.delete_button.clicked.connect(lambda: self._confirm_delete(self._selected_id))
        self.cancel_edit_button = PushButton("取消", self.detail_view)
        self.cancel_edit_button.clicked.connect(self._cancel_edit)
        self.save_edit_button = PrimaryPushButton("保存修改", self.detail_view)
        self.save_edit_button.clicked.connect(self._save_edit)
        for btn in (self.edit_button, self.delete_button, self.cancel_edit_button, self.save_edit_button):
            nav_row.addWidget(btn)
        detail_layout.addLayout(nav_row)

        # 身份卡片：自定义头像（可上传） + 姓名 + 注册照片（独立）
        hero_card = SimpleCardWidget(self.detail_view)
        hero_row = QHBoxLayout(hero_card)
        hero_row.setContentsMargins(20, 16, 20, 16)
        hero_row.setSpacing(18)

        avatar_col = QVBoxLayout()
        avatar_col.setSpacing(6)
        avatar_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.avatar = AvatarWidget(hero_card)
        glow = QColor(palette().glow)
        self.avatar.setBackgroundColor(glow, glow)
        self.avatar.setRadius(36)
        avatar_col.addWidget(self.avatar, 0, Qt.AlignmentFlag.AlignCenter)
        avatar_actions = QHBoxLayout()
        avatar_actions.setSpacing(6)
        self.upload_avatar_btn = PushButton("上传头像", hero_card)
        self.upload_avatar_btn.clicked.connect(self._upload_avatar)
        self.clear_avatar_btn = PushButton("恢复默认", hero_card)
        self.clear_avatar_btn.clicked.connect(self._clear_avatar)
        avatar_actions.addWidget(self.upload_avatar_btn)
        avatar_actions.addWidget(self.clear_avatar_btn)
        avatar_col.addLayout(avatar_actions)
        hero_row.addLayout(avatar_col)

        name_col = QVBoxLayout()
        name_col.setSpacing(6)
        name_top = QHBoxLayout()
        name_top.setSpacing(8)
        self.detail_name = SubtitleLabel(hero_card)
        self.detail_name.setTextFormat(Qt.TextFormat.PlainText)
        self.detail_badge = StatusPill(hero_card)
        name_top.addWidget(self.detail_name)
        name_top.addWidget(self.detail_badge)
        name_top.addStretch()
        name_col.addLayout(name_top)
        self.name_edit = LineEdit(hero_card)
        self.name_edit.setMaxLength(24)
        self.name_edit.setPlaceholderText("输入驾驶员姓名（最多 24 字符）")
        name_col.addWidget(self.name_edit)
        self.detail_sub = CaptionLabel("头像支持上传本地图片，与右侧注册照片相互独立。", hero_card)
        self.detail_sub.setWordWrap(True)
        name_col.addWidget(self.detail_sub)
        name_col.addStretch()
        hero_row.addLayout(name_col, 1)

        photo_col = QVBoxLayout()
        photo_col.setSpacing(4)
        photo_col.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_label = QLabel(hero_card)
        self.photo_label.setFixedSize(88, 88)
        self.photo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.photo_label.setStyleSheet("background:#eef3f7; border:1px solid #d5e0ea; border-radius:10px; color:#647079;")
        photo_col.addWidget(self.photo_label, 0, Qt.AlignmentFlag.AlignCenter)
        photo_cap = CaptionLabel("注册照片", hero_card)
        photo_cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        photo_col.addWidget(photo_cap)
        hero_row.addLayout(photo_col)
        detail_layout.addWidget(hero_card)

        # 个人基线参数卡片
        baseline_card = SimpleCardWidget(self.detail_view)
        baseline_layout = QVBoxLayout(baseline_card)
        baseline_layout.setContentsMargins(20, 16, 20, 16)
        baseline_layout.setSpacing(12)
        b_header = QHBoxLayout()
        b_header.addWidget(SubtitleLabel("个人基线参数", baseline_card))
        b_header.addStretch()
        self.recalibrate_button = PushButton(Icon.SYNC, "重新校准", baseline_card)
        self.recalibrate_button.clicked.connect(self._request_recalibrate)
        b_header.addWidget(self.recalibrate_button)
        baseline_layout.addLayout(b_header)

        self.values: dict[str, QWidget] = {}
        b_grid = QGridLayout()
        b_grid.setVerticalSpacing(10)
        b_grid.setHorizontalSpacing(20)
        for i, (key, label) in enumerate((
            ("ear", "EAR 闭眼基线"), ("pose", "正视头姿基线"),
            ("blink", "眨眼率基线"), ("source", "基线来源与版本"),
        )):
            cell = QVBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(CaptionLabel(label, baseline_card))
            val = StrongBodyLabel(baseline_card)
            self.values[key] = val
            cell.addWidget(val)
            b_grid.addLayout(cell, i // 2, i % 2)
            b_grid.setColumnStretch(i % 2, 1)
        baseline_layout.addLayout(b_grid)
        detail_layout.addWidget(baseline_card)

        # 独立唤醒词卡片
        wake_card = SimpleCardWidget(self.detail_view)
        wake_layout = QVBoxLayout(wake_card)
        wake_layout.setContentsMargins(20, 16, 20, 16)
        wake_layout.setSpacing(8)
        wake_layout.addWidget(SubtitleLabel("独立唤醒词", wake_card))
        wake_layout.addWidget(CaptionLabel("识别到此驾驶员时自动启用；留空则沿用系统默认唤醒词。", wake_card))
        self.wake_value = StrongBodyLabel(wake_card)
        self.wake_value.setWordWrap(True)
        self.values["wake_words"] = self.wake_value
        wake_layout.addWidget(self.wake_value)
        self.wake_edit = LineEdit(wake_card)
        self.wake_edit.setPlaceholderText("2~16 个汉字，多个用逗号分隔（如：你好小安，小智同学）")
        self.wake_edit.textChanged.connect(self._update_wake_hint)
        wake_layout.addWidget(self.wake_edit)
        self.wake_edit_hint = CaptionLabel(wake_card)
        self.wake_edit_hint.setWordWrap(True)
        wake_layout.addWidget(self.wake_edit_hint)
        detail_layout.addWidget(wake_card)

        # 交互与座舱偏好卡片
        pref_card = SimpleCardWidget(self.detail_view)
        pref_grid = QGridLayout(pref_card)
        pref_grid.setContentsMargins(20, 16, 20, 18)
        pref_grid.setVerticalSpacing(12)
        pref_grid.setHorizontalSpacing(22)
        pref_grid.addWidget(SubtitleLabel("交互与座舱偏好", pref_card), 0, 0, 1, 2)

        style_cell = QVBoxLayout()
        style_cell.setSpacing(4)
        style_cell.addWidget(CaptionLabel("播报风格", pref_card))
        style_row = QHBoxLayout()
        self.values["style"] = StrongBodyLabel(pref_card)
        self.style_combo = ComboBox(pref_card)
        for key, (label, _) in STYLES.items():
            self.style_combo.addItem(label, userData=key)
        self.preview = PushButton("试听", pref_card)
        self.preview.clicked.connect(self._preview)
        style_row.addWidget(self.values["style"])
        style_row.addWidget(self.style_combo)
        style_row.addWidget(self.preview)
        style_row.addStretch()
        style_cell.addLayout(style_row)
        pref_grid.addLayout(style_cell, 1, 0)

        assist_cell = QVBoxLayout()
        assist_cell.setSpacing(4)
        assist_cell.addWidget(CaptionLabel("风险解除后主动跟进", pref_card))
        self.values["assist"] = StrongBodyLabel(pref_card)
        self.assist_edit = CheckBox("风险解除后主动提供辅助说明", pref_card)
        assist_cell.addWidget(self.values["assist"])
        assist_cell.addWidget(self.assist_edit)
        pref_grid.addLayout(assist_cell, 1, 1)

        learn_cell = QVBoxLayout()
        learn_cell.setSpacing(4)
        learn_cell.addWidget(CaptionLabel("稳定驾驶自动学习", pref_card))
        self.values["learn"] = StatusPill(pref_card)
        self.learn_edit = CheckBox("允许在稳定驾驶时自动学习个人基线", pref_card)
        learn_cell.addWidget(self.values["learn"])
        learn_cell.addWidget(self.learn_edit)
        pref_grid.addLayout(learn_cell, 2, 0)

        comfort_cell = QVBoxLayout()
        comfort_cell.setSpacing(4)
        comfort_cell.addWidget(CaptionLabel("座椅位置 / 空调温度", pref_card))
        comfort_view = QHBoxLayout()
        self.values["seat"] = StrongBodyLabel(pref_card)
        self.values["temperature"] = StrongBodyLabel(pref_card)
        comfort_view.addWidget(self.values["seat"])
        comfort_view.addWidget(CaptionLabel("·", pref_card))
        comfort_view.addWidget(self.values["temperature"])
        comfort_view.addStretch()
        comfort_cell.addLayout(comfort_view)
        comfort_edit = QHBoxLayout()
        self.seat_edit = LineEdit(pref_card)
        self.seat_edit.setPlaceholderText("座椅 0–100%")
        self.temp_edit = LineEdit(pref_card)
        self.temp_edit.setPlaceholderText("空调 16–30 °C")
        comfort_edit.addWidget(self.seat_edit)
        comfort_edit.addWidget(self.temp_edit)
        comfort_cell.addLayout(comfort_edit)
        pref_grid.addLayout(comfort_cell, 2, 1)
        pref_grid.setColumnStretch(0, 1)
        pref_grid.setColumnStretch(1, 1)
        detail_layout.addWidget(pref_card)

        self.body.addWidget(self.detail_view)

        self.preview_timer = QTimer(self)
        self.preview_timer.timeout.connect(self._check_preview)
        self.body.addStretch()
        self.set_available(True, live=False)
        self.show_driver(None)
        self.refresh_library()

    def _repo(self, *, read_only: bool = False) -> SQLiteIdentityRepository:
        return SQLiteIdentityRepository(self.database, read_only=read_only)

    def _preview(self) -> None:
        style = self.style_combo.currentData() if self._editing else self.voice_style
        try:
            self._future = self.window().voice.session.preview(style or "neutral")
        except (AttributeError, RuntimeError, ValueError, OSError):
            self.notify(InfoBar.warning, "暂时无法试听", "请启用语音提醒并检查播放设备。")
            return
        self.preview.setEnabled(False)
        self.preview_timer.start(100)

    def _check_preview(self) -> None:
        if not self._future.done():
            return
        self.preview_timer.stop()
        self.preview.setEnabled(True)
        if self._future.cancelled() or self._future.exception() or not self._future.result():
            self.notify(InfoBar.warning, "试听未完成", "请检查播放设备，安全提醒会优先播放。")

    def refresh_library(self) -> None:
        profiles: list[DriverProfile] = []
        try:
            if self.database.is_file():
                profiles = self._repo(read_only=True).list_profiles()
        except (sqlite3.Error, OSError, ValueError):
            profiles = []
        self._profiles = profiles
        self._rebuild_cards()
        self._update_header_summary()
        self._sync_views()

    def _find_profile(self, user_id: str | None) -> DriverProfile | None:
        if not user_id:
            return None
        for item in self._profiles:
            if item.user_id == user_id:
                return item
        return None

    def _rebuild_cards(self) -> None:
        while self.cards_layout.count():
            widget = self.cards_layout.takeAt(0).widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        active_id = (self._active_profile or {}).get("user_id")
        ordered = sorted(self._profiles, key=lambda p: (p.user_id != active_id, (p.name or "").lower()))
        for profile in ordered:
            card = DriverSummaryCard(
                profile,
                self.paths.resolve_avatar(profile),
                active=(profile.user_id == active_id),
                parent=self.cards_container,
            )
            card.editRequested.connect(lambda uid: self.open_profile(uid, editing=True))
            card.deleteRequested.connect(self._confirm_delete)
            self.cards_layout.addWidget(card)
        self.cards_container.setVisible(bool(ordered))
        self.empty_card.setVisible(not ordered)
        self.manage_title.setText(f"管理已有档案（共 {len(ordered)} 位）")

    def _update_header_summary(self) -> None:
        count = len(self._profiles)
        self.manage_button.setText(f"管理已有档案 ({count})" if count else "管理已有档案")
        if self._active_profile:
            display = self._active_profile.get("name") or "已识别驾驶员"
            self.name.setText(display)
            calibrated = self._active_profile.get("ear_base") is not None
            self.status.set_status("个人基线生效" if calibrated else "已识别 · 默认基线",
                                   "normal" if calibrated else "idle")
            self.subtitle.setText(f"当前已自动加载个人档案 · 本机共 {count} 位已注册驾驶员")
        elif self._active_pending:
            self.name.setText("身份识别中")
            self.status.set_status("识别中…", "idle")
            self.subtitle.setText(f"正在确认驾驶员身份 · 本机共 {count} 位已注册驾驶员")
        else:
            self.name.setText("访客模式")
            self.status.set_status("未识别 · 默认参数", "idle")
            self.subtitle.setText(
                f"本机已注册 {count} 位驾驶员，可随时注册或管理已有档案。"
                if count else "本机尚未注册驾驶员，点击右侧按钮快速注册。"
            )

    def _sync_views(self) -> None:
        if self._view_mode == "manage":
            self.top_card.hide()
            self.guest_card.hide()
            self.detail_view.hide()
            self.manage_view.show()
            return

        if self._view_mode == "manage_edit":
            profile = self._find_profile(self._selected_id)
            if profile is None:
                self._view_mode = "manage"
                self._editing = False
                self._selected_id = None
                self._sync_views()
                return
            self.top_card.show()
            self.guest_card.hide()
            self.manage_view.hide()
            self.back_button.show()
            self.detail_section_title.setText("编辑个人档案" if self._editing else "个人档案详情")
            if not self._editing:
                self._populate_detail(profile)
            self._set_editing(self._editing)
            self.detail_view.show()
            return

        # "home" 主视图：始终展示 top_card（含「注册新驾驶员」和「管理已有档案」）
        self.top_card.show()
        self.manage_view.hide()
        active_id = (self._active_profile or {}).get("user_id")
        active_stored = self._find_profile(active_id)
        if active_stored is not None:
            if self._selected_id != active_stored.user_id:
                self._editing = False
                self._selected_id = active_stored.user_id
            self.guest_card.hide()
            self.back_button.hide()
            self.detail_section_title.setText("当前驾驶员个人档案")
            if not self._editing:
                self._populate_detail(active_stored)
            self._set_editing(self._editing)
            self.detail_view.show()
        else:
            self._editing = False
            self._selected_id = None
            self.detail_view.hide()
            self.guest_card.show()

    def set_available(self, enabled: bool, *, live: bool) -> None:
        self._camera_enabled = enabled
        self._camera_live = live
        can_capture = enabled and live
        self.primary.setEnabled(can_capture)
        self.manage_enroll_button.setEnabled(can_capture)
        self.recalibrate_button.setEnabled(can_capture)
        self.hint.setText(
            "点击「注册新驾驶员」将直接释放主摄像头并开启校准视频，完成后自动恢复监测。"
            if live else "当前为本地视频源，请切换到摄像头后再注册或重新校准。"
        )

    def show_driver(self, profile: dict | None, *, pending: bool = False) -> None:
        prev_id = (self._active_profile or {}).get("user_id")
        new_id = (profile or {}).get("user_id")
        if self._active_profile == profile and self._active_pending == pending:
            return
        self._active_profile = dict(profile) if profile else None
        self._active_pending = pending
        self._update_header_summary()
        if prev_id != new_id:
            if new_id and self._find_profile(new_id) is None and self.database.is_file():
                self.refresh_library()
                return
            self._rebuild_cards()
        self._sync_views()

    def show_home(self) -> None:
        self._editing = False
        self._view_mode = "home"
        self.refresh_library()

    def show_manage(self) -> None:
        self._editing = False
        self._selected_id = None
        self._view_mode = "manage"
        self.refresh_library()

    # 兼容已有调用方（如删除后返回列表）
    def show_list(self) -> None:
        if self._view_mode in ("manage", "manage_edit"):
            self.show_manage()
        else:
            self.show_home()

    def open_profile(self, user_id: str, *, editing: bool = False) -> bool:
        self.refresh_library()
        profile = self._find_profile(user_id)
        if profile is None:
            return False
        self._selected_id = user_id
        self._view_mode = "manage_edit"
        self._editing = False
        self._populate_detail(profile)
        self._set_editing(editing)
        self._sync_views()
        return True

    def _populate_detail(self, profile: DriverProfile) -> None:
        display = profile.name or "未命名驾驶员"
        active = self._active_profile if (self._active_profile or {}).get("user_id") == profile.user_id else None
        merged = profile.as_pipeline_mapping()
        if active:
            for key in ("ear_base", "pitch_base", "yaw_base", "blink_rate_base",
                        "calibration_source", "calibration_version"):
                if active.get(key) is not None:
                    merged[key] = active[key]

        self.detail_name.setText(display)
        self.name_edit.setText(profile.name or "")
        avatar_path = self.paths.resolve_avatar(profile)
        apply_avatar(self.avatar, display, avatar_path, 36)
        self.clear_avatar_btn.setVisible(avatar_path is not None)
        _render_photo_label(self.photo_label, self.paths.resolve_photo(profile), size=88)

        calibrated = merged.get("ear_base") is not None
        if active:
            self.detail_badge.set_status("当前驾驶", "normal")
        elif calibrated:
            self.detail_badge.set_status("个人基线生效", "normal")
        else:
            self.detail_badge.set_status("默认基线", "idle")

        origin = "默认参数"
        source = merged.get("calibration_source")
        version = merged.get("calibration_version")
        if calibrated:
            origin = "5 秒姿态校准" if source == "perception" else "个人校准"
            if version:
                origin = f"稳定驾驶学习 v{str(version).lstrip('v')}"
        self.values["source"].setText(origin)
        self.values["ear"].setText(number(merged.get("ear_base"), ".3f"))
        pitch = number(merged.get("pitch_base"), ".1f", "°")
        yaw = number(merged.get("yaw_base"), ".1f", "°")
        self.values["pose"].setText(f"俯仰 {pitch}   偏航 {yaw}")
        self.values["blink"].setText(number(merged.get("blink_rate_base"), "g", " 次/分"))

        extra = profile.extra_params or {}
        wake_words = extra.get("wake_words") or []
        self.wake_value.setText("、".join(wake_words) if wake_words else "使用系统默认")
        self.wake_edit.setText("，".join(wake_words))
        self._update_wake_hint()

        style = profile.voice_style or "neutral"
        if style not in STYLES:
            style = "neutral"
        self.voice_style = style
        self.values["style"].setText(STYLES[style][0])
        idx = self.style_combo.findData(style)
        if idx >= 0:
            self.style_combo.setCurrentIndex(idx)

        assist = bool(extra.get("post_alert_assist", True))
        self.values["assist"].setText("已开启" if assist else "已关闭")
        self.assist_edit.setChecked(assist)

        learn = bool(extra.get("learn_baseline", False))
        self.values["learn"].set_status("已开启" if learn else "未开启", "normal" if learn else "idle")
        self.learn_edit.setChecked(learn)

        seat = profile.seat_position_pct
        temp = profile.cabin_temperature_c
        self.values["seat"].setText(number(seat, "g", "%") if seat is not None else "座椅未设置")
        self.values["temperature"].setText(number(temp, "g", " °C") if temp is not None else "空调未设置")
        self.seat_edit.setText("" if seat is None else f"{seat:g}")
        self.temp_edit.setText("" if temp is None else f"{temp:g}")

    def _set_editing(self, editing: bool) -> None:
        self._editing = editing
        self.edit_button.setVisible(not editing)
        self.delete_button.setVisible(not editing)
        self.cancel_edit_button.setVisible(editing)
        self.save_edit_button.setVisible(editing)

        self.detail_name.setVisible(not editing)
        self.name_edit.setVisible(editing)
        self.wake_value.setVisible(not editing)
        self.wake_edit.setVisible(editing)
        self.wake_edit_hint.setVisible(editing)
        self.values["style"].setVisible(not editing)
        self.style_combo.setVisible(editing)
        self.values["assist"].setVisible(not editing)
        self.assist_edit.setVisible(editing)
        self.values["learn"].setVisible(not editing)
        self.learn_edit.setVisible(editing)
        self.values["seat"].setVisible(not editing)
        self.values["temperature"].setVisible(not editing)
        self.seat_edit.setVisible(editing)
        self.temp_edit.setVisible(editing)

    def _cancel_edit(self) -> None:
        profile = self._find_profile(self._selected_id)
        if profile is not None:
            self._populate_detail(profile)
        self._set_editing(False)

    def _update_wake_hint(self) -> None:
        raw = self.wake_edit.text().strip()
        if not raw:
            self.wake_edit_hint.setStyleSheet("")
            self.wake_edit_hint.setText("留空将沿用系统默认唤醒词。")
            return
        try:
            words = validate_wake_words(raw, params=self.params)
        except ValueError as error:
            self.wake_edit_hint.setStyleSheet("color:#b34717;")
            self.wake_edit_hint.setText(str(error))
            return
        self.wake_edit_hint.setStyleSheet("color:#116937;")
        self.wake_edit_hint.setText("独立唤醒词有效：" + "、".join(words))

    def _save_edit(self) -> None:
        if not self._selected_id:
            return
        try:
            wake_words = validate_wake_words(self.wake_edit.text(), params=self.params)
            seat = float(self.seat_edit.text()) if self.seat_edit.text().strip() else None
            temp = float(self.temp_edit.text()) if self.temp_edit.text().strip() else None
            style = self.style_combo.currentData() or "neutral"
            updated = self._repo().save_profile_metadata(
                self._selected_id,
                name=self.name_edit.text(),
                voice_style=style,
                seat_position_pct=seat,
                cabin_temperature_c=temp,
                extra_updates={
                    "post_alert_assist": self.assist_edit.isChecked(),
                    "learn_baseline": self.learn_edit.isChecked(),
                    "wake_words": wake_words,
                },
            )
        except ValueError as error:
            msg = str(error) if not str(error).startswith("could not convert") else "座椅位置和空调温度请填写数字。"
            self.notify(InfoBar.warning, "无法保存修改", msg)
            return
        except (OSError, sqlite3.Error, KeyError) as error:
            self.notify(InfoBar.error, "保存失败", str(error))
            return

        self._set_editing(False)
        self.refresh_library()
        self._populate_detail(updated)
        self.profileUpdated.emit(updated)
        self.notify(InfoBar.success, "档案已更新", updated.name or "驾驶员档案")

    def _upload_avatar(self) -> None:
        if not self._selected_id:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, "上传自定义头像", "", "图片文件 (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not file_path:
            return
        avatar_name = f"{self._selected_id}.png"
        dest = self.paths.avatar_path(self._selected_id, avatar_name)
        try:
            save_avatar_file(file_path, dest)
            updated = self._repo().save_profile_metadata(
                self._selected_id, extra_updates={"avatar": avatar_name},
            )
        except (ValueError, OSError, sqlite3.Error, KeyError) as error:
            self.notify(InfoBar.warning, "上传头像失败", str(error))
            return
        self.refresh_library()
        self._populate_detail(updated)
        self.profileUpdated.emit(updated)
        self.notify(InfoBar.success, "头像已更新", "已应用自定义头像（与注册照片独立）")

    def _clear_avatar(self) -> None:
        if not self._selected_id:
            return
        profile = self._find_profile(self._selected_id)
        old_path = self.paths.resolve_avatar(profile) if profile else None
        try:
            updated = self._repo().save_profile_metadata(
                self._selected_id, extra_updates={"avatar": None},
            )
        except (OSError, sqlite3.Error, KeyError) as error:
            self.notify(InfoBar.warning, "清除头像失败", str(error))
            return
        remove_media_file(old_path)
        self.refresh_library()
        self._populate_detail(updated)
        self.profileUpdated.emit(updated)
        self.notify(InfoBar.info, "已恢复默认头像", "将显示驾驶员姓名首字")

    def _request_recalibrate(self) -> None:
        if self._selected_id and self._camera_enabled and self._camera_live:
            self.recalibrateRequested.emit(self._selected_id)

    def _confirm_delete(self, user_id: str | None = None) -> None:
        target_id = user_id or self._selected_id
        profile = self._find_profile(target_id)
        if profile is None:
            return
        display = profile.name or "该驾驶员"
        box = MessageBox(
            f"删除「{display}」的档案？",
            "将永久删除该驾驶员的本地人脸特征、注册照片、头像、个人基线及关联驾驶记录。此操作无法撤销。",
            self.window(),
        )
        box.yesButton.setText("确认删除")
        box.cancelButton.setText("取消")
        if box.exec():
            self.profileDeleteRequested.emit(profile.user_id)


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
        cloud = ("生成复盘时会发送统计与事件摘要，失败时自动切换至本地规则。" if configuration()
                 else "未配置复盘模型，使用本地规则生成总结。")
        storage.addSettingCard(SettingCard(Icon.INFO, "行程复盘总结", cloud))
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
        self.note.setText(prefix + "启用存储时，重启会自动保存当前行程。设置仅本次运行有效。")

    def _apply_modules(self):
        self._applied = self._selection()
        self._dependencies()
        self.modulesRequested.emit(self._applied)
