"""与 Smart-DMS Fluent 浅色界面同构的企业级 3D 驾驶舱卡片（默认浅色影棚，全屏深色剧场）。"""

from __future__ import annotations

from math import isfinite

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)
from qfluentwidgets import (
    FluentIcon as Icon, IconWidget, SegmentedWidget, SimpleCardWidget,
    StrongBodyLabel, ToolTipPosition, TransparentToolButton,
)

from perception.eye_tracker.inference import GazeZones

from ..session import GazeReadout, number
from ..theme import (
    DMSIcon, StatusPill, attach_tooltip, cockpit_palette, palette, tabular_font,
)
from .renderer import CockpitGLWidget


class _TelemetryPill(QWidget):
    """3D 视口左下角唯一精简亚克力遥测条（随浅色影棚 / 深色全屏自动换色）。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._fill = "#c8ffffff"
        self._border = "#16000000"
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def set_colors(self, fill: str, border: str) -> None:
        if self._fill != fill or self._border != border:
            self._fill, self._border = fill, border
            self.update()

    def paintEvent(self, event) -> None:
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setBrush(QColor(self._fill))
            p.setPen(QPen(QColor(self._border), 1.0))
            p.drawRoundedRect(rect, 11.0, 11.0)


class Cockpit3DCard(SimpleCardWidget):
    """同构 Fluent 3D 座舱卡片：顶栏原生标题与状态胶囊，中央 3D 视口，底栏 SegmentedWidget。"""

    expandRequested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBorderRadius(10)
        self.setMinimumSize(0, 220)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._expanded = False
        self._compact = False
        self._syncing_preset = False
        self._last_angles: tuple[float | None, float | None, float | None] = (None, None, None)
        self._last_delta: tuple[float | None, float | None, float | None] = (None, None, None)

        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 12, 18, 11)
        self.body.setSpacing(8)

        # ---- 顶栏：与 FatigueEyeCard / BehaviorCard 严格同构 ----
        self.head_icon = IconWidget(DMSIcon.HEAD, self)
        self.head_icon.setFixedSize(17, 17)
        self.title_label = StrongBodyLabel("3D 座舱", self)
        self.zone_pill = StatusPill(self, pulse_on_danger=True)
        self.lock_pill = self.zone_pill
        self.zone_pill.set_status("正在寻找驾驶员", "idle")

        self.heading = QHBoxLayout()
        self.heading.setSpacing(8)
        self.heading.addWidget(self.head_icon)
        self.heading.addWidget(self.title_label)
        self.heading.addStretch(1)
        self.heading.addWidget(self.zone_pill)
        self.body.addLayout(self.heading)

        # ---- 中央：8px 圆角 3D 影棚视口（内部仅保留左下角 1 处遥测条） ----
        self.viewport = CockpitGLWidget(self)
        self.viewport.setMinimumSize(0, 150)
        self.viewport.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.viewport.set_radius(8)
        self.viewport.doubleClicked.connect(self.expandRequested)
        self.viewport.presetChanged.connect(self._sync_preset_segment)
        attach_tooltip(self.viewport, "左键拖拽旋转 · 滚轮缩放 · 右键复位 · 双击全屏", ToolTipPosition.BOTTOM)
        self.body.addWidget(self.viewport, 1)

        self._hud_grid = QGridLayout(self.viewport)
        self._hud_grid.setContentsMargins(8, 8, 8, 8)
        self._hud_grid.setRowStretch(0, 1)
        self._hud_grid.setColumnStretch(1, 1)

        self.telemetry_pill = _TelemetryPill(self.viewport)
        tel_lay = QHBoxLayout(self.telemetry_pill)
        tel_lay.setSizeConstraint(QHBoxLayout.SizeConstraint.SetFixedSize)
        tel_lay.setContentsMargins(9, 4, 9, 4)
        tel_lay.setSpacing(7)
        self.pose_label = QLabel("偏航 —  ·  俯仰 —  ·  横滚 —", self.telemetry_pill)
        self.pose_label.setFont(tabular_font(11, False))
        self.delta_label = QLabel("", self.telemetry_pill)
        self.delta_label.setFont(tabular_font(11, False))
        self.delta_label.hide()
        tel_lay.addWidget(self.pose_label)
        tel_lay.addWidget(self.delta_label)
        self._hud_grid.addWidget(
            self.telemetry_pill, 1, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
        )

        # ---- 底栏：原生 Fluent SegmentedWidget + 回正 / 全屏图标按钮 ----
        self.controls = QHBoxLayout()
        self.controls.setSpacing(6)
        self.preset_segment = SegmentedWidget(self)
        self.preset_segment.setFixedHeight(28)
        self.preset_segment.setItemFontSize(12)
        for key, label in (("left_oblique", "左斜"), ("front_face", "正脸"), ("top", "俯视")):
            self.preset_segment.addItem(
                routeKey=key,
                text=label,
                onClick=lambda _checked=False, k=key: self._on_preset_clicked(k),
            )
        self.preset_segment.setCurrentItem("left_oblique")
        self._light_seg_qss = self.preset_segment.styleSheet()
        self._light_item_qss = {
            k: self.preset_segment.widget(k).styleSheet()
            for k in ("left_oblique", "front_face", "top")
        }
        self.controls.addWidget(self.preset_segment)
        self.controls.addStretch(1)

        self.reset_btn = TransparentToolButton(Icon.SYNC, self)
        self.reset_btn.setFixedSize(28, 28)
        self.reset_btn.clicked.connect(self.viewport.reset_view_and_pose)
        attach_tooltip(self.reset_btn, "重置 6D 坐姿基准与左斜视角", ToolTipPosition.TOP)
        self.controls.addWidget(self.reset_btn)

        self.expand_btn = TransparentToolButton(Icon.FULL_SCREEN, self)
        self.expand_btn.setFixedSize(28, 28)
        self.expand_btn.clicked.connect(self.expandRequested)
        attach_tooltip(self.expand_btn, "全屏查看 3D 驾驶舱", ToolTipPosition.TOP)
        self.controls.addWidget(self.expand_btn)
        self.body.addLayout(self.controls)

        self._apply_chrome_theme(dark=False)

    def _on_preset_clicked(self, key: str) -> None:
        if not self._syncing_preset:
            self.viewport.set_preset(key, animate=True)

    def _sync_preset_segment(self, active: str) -> None:
        if self.preset_segment.currentRouteKey() == active:
            return
        self._syncing_preset = True
        try:
            self.preset_segment.setCurrentItem(active)
        finally:
            self._syncing_preset = False

    def _apply_chrome_theme(self, *, dark: bool) -> None:
        cp = cockpit_palette(dark=dark)
        self.zone_pill.set_dark(dark)
        self.telemetry_pill.set_colors(cp.telemetry_fill, cp.telemetry_border)
        self.pose_label.setStyleSheet(f"color: {cp.telemetry_text}; background: transparent;")
        self.delta_label.setStyleSheet(f"color: {cp.telemetry_sub}; background: transparent;")
        if dark:
            self.head_icon.setIcon(DMSIcon.HEAD.icon(color="#e6eff5"))
            self.title_label.setTextColor("#eef4f8", "#eef4f8")
            self.reset_btn.setIcon(Icon.SYNC.icon(color="#dce8f0"))
            self.expand_btn.setIcon(Icon.BACK_TO_WINDOW.icon(color="#dce8f0"))
            self.preset_segment.setStyleSheet(
                "SegmentedWidget { background-color: rgba(255, 255, 255, 0.08); border-radius: 6px; }"
            )
            dark_item_qss = (
                "PivotItem { padding: 4px 12px; color: #c8d7e4; background-color: transparent; border: none; }"
                "PivotItem:hover { color: #ffffff; }"
                "PivotItem[isSelected=true] { color: #111822; font-weight: 600; }"
                "PivotItem[isSelected=true]:hover { color: #111822; }"
            )
            for k in self._light_item_qss:
                self.preset_segment.widget(k).setStyleSheet(dark_item_qss)
        else:
            ink = palette().ink
            self.head_icon.setIcon(DMSIcon.HEAD.icon(color=ink))
            self.title_label.setTextColor(ink, ink)
            self.reset_btn.setIcon(Icon.SYNC)
            self.expand_btn.setIcon(Icon.FULL_SCREEN)
            self.preset_segment.setStyleSheet(self._light_seg_qss)
            for k, qss in self._light_item_qss.items():
                self.preset_segment.widget(k).setStyleSheet(qss)
        self.update()

    def paintEvent(self, event) -> None:
        if self._expanded:
            with QPainter(self) as p:
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
                p.setBrush(QColor("#111720"))
                p.setPen(QPen(QColor("#20ffffff"), 1.0))
                r = 0.0 if (self.window().isMaximized() or self.window().isFullScreen()) else 10.0
                if r > 0:
                    p.drawRoundedRect(rect, r, r)
                else:
                    p.drawRect(rect)
            return
        super().paintEvent(event)

    def set_compact(self, compact: bool) -> None:
        self._compact = compact
        if not self._expanded:
            x, y = (12, 7) if compact else (18, 12)
            self.body.setContentsMargins(x, y, x, max(6, y - 1))
            self.body.setSpacing(5 if compact else 8)
            self._hud_grid.setContentsMargins(6 if compact else 8, 6, 6, 6 if compact else 8)
        self._refresh_delta_visibility()

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.viewport.set_dark_mode(expanded)
        self._apply_chrome_theme(dark=expanded)
        attach_tooltip(
            self.expand_btn,
            "退出 3D 全屏（Esc）" if expanded else "全屏查看 3D 驾驶舱",
            ToolTipPosition.TOP,
        )
        if expanded:
            self.body.setContentsMargins(16, 12, 16, 12)
            self.body.setSpacing(10)
            self.viewport.set_radius(8)
        else:
            self.viewport.set_radius(8)
            self.set_compact(self._compact)
        self._refresh_delta_visibility()

    def _refresh_delta_visibility(self) -> None:
        narrow = not self._expanded and self.width() < 430
        self.pose_label.setFont(tabular_font(10 if narrow else 11, False))
        show_delta = (self._expanded or self.width() >= 490) and bool(self.delta_label.text())
        self.delta_label.setVisible(show_delta)
        self.telemetry_pill.adjustSize()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_delta_visibility()

    def suspend(self) -> None:
        self.viewport.suspend()

    def refresh(self, data: dict) -> None:
        state = data.get("state") or {}
        gaze = data.get("gaze", GazeReadout())
        zones = data.get("gaze_zones") or GazeZones()
        self.viewport.resume()
        self.viewport.push_state(state, gaze, driver_side=zones.driver_side)

        target = self.viewport.smoother.target
        has_danger = any(a.tone == "danger" for a in target.spatial_alerts)
        has_warning = gaze.warning or bool(target.spatial_alerts)
        lock_mode = target.driver_lock_mode
        if lock_mode == "locked":
            self.zone_pill.set_status("已锁定驾驶员", "normal")
        elif lock_mode == "lost":
            self.zone_pill.set_status("未锁定驾驶员", "warning")
        else:
            self.zone_pill.set_status("正在寻找驾驶员", "idle")
        self.viewport.set_border_tone(
            "danger" if has_danger else "warning" if has_warning else "normal" if gaze.zone else "idle"
        )

        head = state.get("head") or {}
        angles = head.get("euler_angles") or {}
        yaw = angles.get("yaw")
        pitch = angles.get("pitch")
        roll = angles.get("roll")
        if (yaw, pitch, roll) != self._last_angles:
            self._last_angles = (yaw, pitch, roll)
            self.pose_label.setText(
                f"偏航 {number(yaw, '+.1f', '°')}  ·  "
                f"俯仰 {number(pitch, '+.1f', '°')}  ·  "
                f"横滚 {number(roll, '+.1f', '°')}"
            )

        delta = tuple(float(v) for v in target.delta_mm) if target.angles is not None else (None, None, None)
        if delta != self._last_delta:
            self._last_delta = delta
            if delta[0] is not None and all(isfinite(v) for v in delta):
                self.delta_label.setText(
                    f"|  Δ {delta[0]:+.0f} / {delta[1]:+.0f} / {delta[2]:+.0f} mm"
                )
            else:
                self.delta_label.setText("")
            self._refresh_delta_visibility()
