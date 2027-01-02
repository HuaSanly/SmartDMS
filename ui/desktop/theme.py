"""桌面外观、语义色与轻量绘制控件。"""

from dataclasses import dataclass
from enum import Enum

from PyQt6.QtCore import (
    QEasingCurve, QRectF, QSettings, QSize, Qt, QVariantAnimation,
)
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import (
    FluentIconBase, IndeterminateProgressRing, Theme, ToolTipFilter, ToolTipPosition,
)


def _appearance():
    settings = QSettings("Smart-DMS", "Desktop")
    settings.beginGroup("appearance")
    return settings


def load_mica_enabled() -> bool:
    return _appearance().value("mica", True, type=bool)


def save_mica_enabled(enabled: bool):
    _appearance().setValue("mica", enabled)


@dataclass(frozen=True)
class Palette:
    ink: str
    slate: str
    muted: str
    surface: str
    border: str
    separator: str
    trend: str
    trend_fill: str
    outline: str
    lane: str
    wheel: str
    glow: str
    normal: tuple[str, str]
    warning: tuple[str, str]
    danger: tuple[str, str]
    idle: tuple[str, str]
    accent: str
    video: tuple[str, str]
    hud: str = "#b910141a"
    hud_border: str = "#1cffffff"
    white: str = "#f7f9fa"
    tracking: str = "#8ee1db"
    green: str = "#72d9a3"
    amber: str = "#ffcb79"
    red: str = "#ff919b"

    def colors(self, tone):
        return getattr(self, tone) if tone in ("normal", "warning", "danger") else self.idle


LIGHT_PALETTE = Palette(
    "#1a1a1a", "#525c64", "#647079", "#d9ffffff", "#10000000", "#1c000000",
    "#007a82", "#33007a82", "#74848b", "#b5c2c7", "#53656d", "#36007a82",
    ("#116937", "#dff4e7"), ("#955400", "#fff1d4"),
    ("#b32435", "#fde7e9"), ("#56616b", "#10000000"),
    "#007a82", ("#282f36", "#171c22"),
)


def palette() -> Palette:
    return LIGHT_PALETTE


@dataclass(frozen=True)
class CockpitPalette:
    """3D 座舱浅色影棚（陶土模型）与深色剧场（全屏）统一视觉变量。"""

    dark: bool
    bg_center: tuple[float, float, float]
    bg_edge: tuple[float, float, float]
    floor: tuple[float, float, float]
    car_paint: tuple[float, float, float]
    car_leather: tuple[float, float, float]
    car_leather_insert: tuple[float, float, float]
    car_dash: tuple[float, float, float]
    car_trim: tuple[float, float, float]
    car_metal: tuple[float, float, float]
    car_rubber: tuple[float, float, float]
    car_glass: tuple[float, float, float]
    driver_jacket: tuple[float, float, float]
    driver_trousers: tuple[float, float, float]
    driver_shoe: tuple[float, float, float]
    driver_skin: tuple[float, float, float]
    eye_normal: tuple[float, float, float]
    accent: tuple[float, float, float]
    accent_glow: tuple[float, float, float]
    warning: tuple[float, float, float]
    danger: tuple[float, float, float]
    idle: tuple[float, float, float]
    viewport_border: str
    telemetry_fill: str
    telemetry_border: str
    telemetry_text: str
    telemetry_sub: str
    callout_fill: str
    callout_border: str
    callout_text: str


LIGHT_COCKPIT = CockpitPalette(
    dark=False,
    bg_center=(0.957, 0.965, 0.973),   # #F4F6F8
    bg_edge=(0.898, 0.914, 0.929),     # #E5E9ED
    floor=(0.916, 0.927, 0.939),
    car_paint=(0.610, 0.705, 0.780),          # #9CB4C7 保时捷冰川浅蓝银金属漆（浅色系真实车漆）
    car_leather=(0.565, 0.415, 0.285),        # #906A49 暖马鞍驼棕真皮座椅/门板
    car_leather_insert=(0.655, 0.515, 0.375), # #A78360 浅沙棕打孔真皮座椅内衬
    car_dash=(0.205, 0.228, 0.255),           # #343A41 防反光深炭灰仪表台
    car_trim=(0.145, 0.162, 0.184),           # #25292F 缎面深炭黑内饰件
    car_metal=(0.760, 0.785, 0.815),          # #C2C8D0 拉丝铝合金金属
    car_rubber=(0.115, 0.125, 0.140),         # #1D2024 哑光炭黑橡胶轮胎
    car_glass=(0.62, 0.74, 0.80),
    driver_jacket=(0.227, 0.259, 0.294),   # #3A424B 哑光石墨夹克
    driver_trousers=(0.180, 0.208, 0.240),
    driver_shoe=(0.135, 0.155, 0.182),
    driver_skin=(0.835, 0.855, 0.875),     # #D5DADF 浅陶瓷头手
    eye_normal=(0.155, 0.190, 0.225),      # 正常状态冷静深色细缝
    accent=(0.000, 0.478, 0.510),          # #007A82 品牌青
    accent_glow=(0.094, 0.710, 0.745),     # #18B5BE 柔光青
    warning=(0.860, 0.530, 0.060),
    danger=(0.780, 0.165, 0.225),
    idle=(0.45, 0.50, 0.56),
    viewport_border="#14000000",
    telemetry_fill="#c8ffffff",
    telemetry_border="#16000000",
    telemetry_text="#1a1a1a",
    telemetry_sub="#525c64",
    callout_fill="#ebffffff",
    callout_border="#22007a82",
    callout_text="#1a1a1a",
)

DARK_COCKPIT = CockpitPalette(
    dark=True,
    bg_center=(0.105, 0.135, 0.175),
    bg_edge=(0.048, 0.064, 0.088),
    floor=(0.072, 0.092, 0.120),
    car_paint=(0.485, 0.575, 0.655),          # 冰川蓝银金属漆（深色剧场版）
    car_leather=(0.455, 0.325, 0.215),        # 干邑马鞍棕真皮
    car_leather_insert=(0.545, 0.415, 0.295), # 暖沙棕座椅内衬
    car_dash=(0.155, 0.178, 0.208),
    car_trim=(0.110, 0.128, 0.152),
    car_metal=(0.640, 0.680, 0.725),
    car_rubber=(0.095, 0.108, 0.128),
    car_glass=(0.36, 0.48, 0.56),
    driver_jacket=(0.175, 0.205, 0.250),
    driver_trousers=(0.135, 0.160, 0.198),
    driver_shoe=(0.095, 0.112, 0.140),
    driver_skin=(0.800, 0.825, 0.860),
    eye_normal=(0.140, 0.185, 0.230),
    accent=(0.094, 0.710, 0.745),
    accent_glow=(0.165, 0.855, 0.895),
    warning=(0.980, 0.715, 0.275),
    danger=(0.975, 0.360, 0.425),
    idle=(0.48, 0.56, 0.64),
    viewport_border="#24ffffff",
    telemetry_fill="#bf0d141f",
    telemetry_border="#28ffffff",
    telemetry_text="#eef4f8",
    telemetry_sub="#8fb8c4",
    callout_fill="#d8101824",
    callout_border="#4818b5be",
    callout_text="#f2f7fa",
)


def cockpit_palette(*, dark: bool = False) -> CockpitPalette:
    return DARK_COCKPIT if dark else LIGHT_COCKPIT


def tabular_font(size: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(["Segoe UI", "Microsoft YaHei UI"])
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    font.setFeature(QFont.Tag("tnum"), 1)
    return font


class DMSIcon(FluentIconBase, Enum):
    PULSE = "M2 12h5l3-9 4 18 3-11 2 2h3"
    HEAD = ("M5 13Q2 2 12 2Q22 2 19 13Q18 21 12 22Q6 21 5 13Z "
            "M5 10Q1 9 5 15M19 10Q23 9 19 15M9 11h1m4 0h1M10 16q2 1 4 0")
    MIC_OFF = ("M8 5a4 4 0 0 1 8 0v8 M8 8v4a4 4 0 0 0 6.8 2.8 "
               "M4 11v1a8 8 0 0 0 13.7 5.6 M20 11v1l-.5 3 M12 20v3 M2 2L22 22")
    WARNING_TRIANGLE = "M12 2L23 21H1Z M12 9V14 M12 17V17.4"

    def render(self, painter, rect, theme=Theme.LIGHT, indexes=None, **attributes):
        color = attributes.get("stroke") or attributes.get("fill") or LIGHT_PALETTE.ink
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
               f'<path d="{self.value}" fill="none" stroke="{QColor(color).name()}" '
               'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        QSvgRenderer(svg.encode()).render(painter, QRectF(rect))

    def icon(self, theme=Theme.LIGHT, color=None):
        image = QPixmap(64, 64)
        image.fill(Qt.GlobalColor.transparent)
        with QPainter(image) as painter:
            self.render(painter, image.rect(), theme, stroke=color)
        return QIcon(image)


def attach_tooltip(widget, text: str, position=ToolTipPosition.TOP):
    widget.setToolTip(text)
    widget.setAccessibleName(text)
    if not widget.findChild(ToolTipFilter, options=Qt.FindChildOption.FindDirectChildrenOnly):
        widget.installEventFilter(ToolTipFilter(widget, showDelay=300, position=position))


class BusyRing(IndeterminateProgressRing):
    """仅在实际显示时启动 Fluent 的无限循环动画。"""

    def __init__(self, parent, size=16):
        super().__init__(parent, start=False)
        self.setFixedSize(size, size)
        self.setStrokeWidth(2 if size <= 20 else 3)
        self.hide()

    def sync_animation(self):
        if self.isVisible() and not self.window().isMinimized():
            if self.aniGroup.state() != QVariantAnimation.State.Running:
                self.start()
        else:
            self.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_animation()

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)


_DARK_PILL_COLORS = {
    "normal": ("#7ee0aa", "#2428b86a"),
    "warning": ("#ffd082", "#28e89a20"),
    "danger": ("#ff98a3", "#2be04556"),
    "idle": ("#c8d4df", "#1effffff"),
}


class StatusPill(QWidget):
    def __init__(self, parent=None, *, pulse_on_danger=False):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(12)
        self.setFont(font)
        self.setFixedHeight(24)
        self.tone = "idle"
        self._dark = False
        self._text = ""
        self._colors = tuple(map(QColor, self._tone_colors("idle")))
        self._transition = QVariantAnimation(self)
        self._transition.setDuration(220)
        self._transition.setStartValue(0.)
        self._transition.setEndValue(1.)
        self._transition.valueChanged.connect(self._blend)
        self.active = True
        self.pulse = None
        if pulse_on_danger:
            self.pulse = QVariantAnimation(self)
            self.pulse.setDuration(1800)
            self.pulse.setLoopCount(-1)
            self.pulse.setEasingCurve(QEasingCurve.Type.InOutSine)
            self.pulse.setStartValue(0.)
            self.pulse.setKeyValueAt(.5, 1.)
            self.pulse.setEndValue(0.)
            self.pulse.valueChanged.connect(self.update)

    def sizeHint(self):
        return QSize(self.fontMetrics().horizontalAdvance(self._text) + 20, 24)

    def text(self):
        return self._text

    def _tone_colors(self, tone):
        if self._dark:
            return _DARK_PILL_COLORS.get(tone, _DARK_PILL_COLORS["idle"])
        return palette().colors(tone)

    def set_dark(self, dark: bool):
        if self._dark != dark:
            self._dark = dark
            self._retint()

    def set_status(self, text, tone="normal"):
        if self._text != text:
            self._text = text
            self.setAccessibleName(text)
            self.updateGeometry()
            self.update()
        if self.tone == tone:
            return
        self.tone = tone
        self._transition.stop()
        if self.active and self.isVisible() and not self.window().isMinimized():
            self._start = self._colors
            self._end = tuple(map(QColor, self._tone_colors(tone)))
            self._transition.start()
        else:
            self._retint()
        self._sync_pulse()

    def _blend(self, t):
        colors = []
        for start, end in zip(self._start, self._end):
            channels = zip(start.getRgbF(), end.getRgbF())
            colors.append(QColor.fromRgbF(*(x + (y - x) * t for x, y in channels)))
        self._colors = colors
        self.update()

    def _retint(self):
        self._transition.stop()
        self._colors = tuple(map(QColor, self._tone_colors(self.tone)))
        self.update()

    def set_active(self, active):
        self.active = active
        self._sync_pulse()

    def _sync_pulse(self):
        if self.pulse is None:
            return
        if (self.isVisible() and self.tone == "danger" and not self.window().isMinimized()
                and self.active):
            self.pulse.start()
        else:
            self.pulse.stop()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_pulse()

    def hideEvent(self, event):
        if self.pulse:
            self.pulse.stop()
        self._retint()
        super().hideEvent(event)

    def paintEvent(self, event):
        fg, bg = self._colors
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(self.rect(), 12, 12)
            if self.pulse and self.pulse.state() == QVariantAnimation.State.Running:
                tint = QColor(fg)
                tint.setAlphaF(.14 * self.pulse.currentValue())
                p.setBrush(tint)
                p.drawRoundedRect(self.rect(), 12, 12)
            p.setPen(fg)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._text)
