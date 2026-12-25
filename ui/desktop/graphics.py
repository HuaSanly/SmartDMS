"""视频标注、趋势线和座舱示意图。"""

from __future__ import annotations

from functools import lru_cache
from math import atan, isfinite

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from qfluentwidgets import FluentIcon, Theme

from perception.eye_tracker.inference import GazeZones

from .session import GazeReadout

WHITE = "#edf6ff"
CYAN = "#31ecff"
GREEN = "#31ed9d"
AMBER = "#ffca44"
RED = "#ff7883"
CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
INK = "#1b3049"
SLATE = "#536b85"
TEAL = "#007f83"

# 个别专用图标采用统一的 24 × 24 路径。
_PATHS = {
    "pulse": "M1 12H7L10 3L14 21L17 10L19 12H23",
    "warning": "M12 2L23 21H1Z M12 9V14 M12 17V17.4",
    "head": "M5 13Q2 2 12 2Q22 2 19 13Q18 21 12 22Q6 21 5 13Z M5 10Q1 9 5 15 M19 10Q23 9 19 15",
    "eye": "M1 12Q12 -2 23 12Q12 26 1 12Z M8 12a4 4 0 1 1 8 0a4 4 0 1 1 -8 0",
    "mic_off": ("M8 5a4 4 0 0 1 8 0v8 M8 8v4a4 4 0 0 0 6.8 2.8 "
                "M4 11v1a8 8 0 0 0 13.7 5.6 M20 11v1l-.5 3 M12 20v3 M2 2L22 22"),
    "minimize": "M3 12H21",
    "maximize": "M4 4H20V20H4Z",
}


@lru_cache(maxsize=64)
def icon_pixmap(key: str | FluentIcon, color: str = INK) -> QPixmap:
    if key == FluentIcon.VIEW:
        key = "eye"
    if isinstance(key, FluentIcon):
        return key.icon(Theme.LIGHT, QColor(color)).pixmap(80, 80)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           f'<path d="{_PATHS[key]}" fill="none" stroke="{color}" stroke-width="1.55" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap(80, 80)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return pixmap


def gradient(x, y, dx, dy, *colors):
    brush = QLinearGradient(x, y, x + dx, y + dy)
    for index, color in enumerate(colors):
        brush.setColorAt(index / (len(colors) - 1), QColor(color))
    return brush


def pen(color, width=1):
    return QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin)


# 座舱逻辑坐标。边界只参与定位，为光点最大外圈和抗锯齿留出空间。
CABIN_BOUNDS = QRectF(-165, -20, 330, 130)
_POINT_BOUNDS = CABIN_BOUNDS.adjusted(15, 15, -15, -15)

# 车道线的远端、近端坐标（半宽，高度）。
_LANE_FAR = (30, 15)
_LANE_NEAR = (58, 54.5)


def _wheel_x(zones: GazeZones) -> int:
    return -38 if zones.driver_side == "left" else 38


def cabin_point(gaze: GazeReadout, zones: GazeZones, yaw: float | None,
                pitch: float | None) -> tuple[float, float] | None:
    """用相对视线角连续投影。向右、向下为正，分区只用于判断是否有有效落点。"""
    if not gaze.zone or yaw is None or pitch is None or not (isfinite(yaw) and isfinite(pitch)):
        return None

    def axis(angle: float, sensitivity: float) -> float:
        # 放大正视附近的小幅扫视，两个方向各自在 ±90° 到达隐形边界。
        angle = max(-90., min(90., angle))
        return atan(angle / sensitivity) / atan(90. / sensitivity)

    horizontal = axis(yaw, zones.mirror_yaw_min_deg)
    vertical = axis(pitch, (zones.road_pitch_up_deg + zones.road_pitch_down_deg) / 2)
    center = _POINT_BOUNDS.center()
    return (center.x() + horizontal * _POINT_BOUNDS.width() / 2,
            center.y() + vertical * _POINT_BOUNDS.height() / 2)


class Canvas(QPainter):
    def __init__(self, widget):
        super().__init__(widget)
        self.setRenderHints(self.RenderHint.Antialiasing | self.RenderHint.SmoothPixmapTransform)

    def text(self, x, y, width, height, value, size=18, color=WHITE, align=LEFT, bold=False):
        font = QFont("Microsoft YaHei UI")
        font.setPixelSize(size)
        font.setBold(bold)
        self.setFont(font)
        self.setPen(QColor(color))
        self.drawText(QRectF(x, y, width, height), align, str(value))

    def icon(self, key, x, y, size=25):
        img = icon_pixmap(key, WHITE)
        self.drawPixmap(QRectF(x, y, size, size), img, QRectF(img.rect()))

    def box(self, x, y, w, h, fill, border="#406284", radius=12):
        self.setBrush(QColor(fill) if isinstance(fill, str) else fill)
        self.setPen(pen(border) if border else Qt.PenStyle.NoPen)
        self.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

    def line(self, x, y, end_x, end_y, color="#3d5f80", width=1):
        self.setPen(pen(color, width))
        self.drawLine(QPointF(x, y), QPointF(end_x, end_y))

    def dot(self, x, y, radius, color):
        self.setPen(Qt.PenStyle.NoPen)
        self.setBrush(QColor(color))
        self.drawEllipse(QPointF(x, y), radius, radius)

    def trace(self, x, y, w, h, points):
        valid = [v for v in points if v is not None and isfinite(v)]
        if not valid:
            self.line(x, y + h / 2, x + w, y + h / 2, "#ccdeea")
            return
        low, high = min(valid), max(valid)
        scale = max(high - low, 0.12)
        last = None
        for i, v in enumerate(points):
            if v is None or not isfinite(v):
                last = None
                continue
            pt = (x + w * (i + 90 - len(points)) / 89, y + h * (.5 - (v - (high + low) / 2) / scale))
            if last:
                self.line(*last, *pt, "#00b7c1", 2)
            last = pt
        if last:
            self.dot(*last, 2.5, TEAL)

    def cabin(self, gaze: GazeReadout, zones: GazeZones, point: QPointF | None) -> None:
        """驾驶员视角的座舱示意图。标记指示分区，不代表实测的像素位置。"""
        self.save()
        if gaze.zone is None:
            self.setOpacity(.48)
        # 车内视角。左右镜固定在视野两侧，驾驶位随左右舵切换。
        outline = "#7894ac"
        light = "#b5cada"
        self.setBrush(Qt.BrushStyle.NoBrush)
        self.setPen(pen(light, 1.6))
        dash = QPainterPath(QPointF(-128, 64))
        dash.quadTo(0, 40, 128, 64)
        self.drawPath(dash)
        for side in (-1, 1):
            self.line(side * _LANE_FAR[0], _LANE_FAR[1], side * _LANE_NEAR[0], _LANE_NEAR[1],
                      light, 1.9)
            self.save()
            self.scale(side, 1)
            mirror = QPainterPath(QPointF(91, 49))
            mirror.lineTo(95, 39)
            mirror.quadTo(97, 35, 107, 35)
            mirror.lineTo(119, 35)
            mirror.quadTo(125, 35, 121, 44)
            mirror.quadTo(119, 50, 112, 50)
            mirror.closeSubpath()
            self.setPen(pen(outline, 1.7))
            self.drawPath(mirror)
            self.restore()

        wheel = _wheel_x(zones)
        self.setBrush(Qt.BrushStyle.NoBrush)
        self.setPen(pen(outline, 2.4))
        self.drawEllipse(QPointF(wheel, 79), 18, 18)
        spokes = QPainterPath(QPointF(wheel - 17, 76))
        spokes.quadTo(wheel, 83, wheel + 17, 76)
        self.drawPath(spokes)
        self.line(wheel, 80, wheel, 96, outline, 2.4)
        self.box(wheel - 6, 76, 12, 8, outline, None, 4)

        if point is not None:
            x = max(_POINT_BOUNDS.left(), min(_POINT_BOUNDS.right(), point.x()))
            y = max(_POINT_BOUNDS.top(), min(_POINT_BOUNDS.bottom(), point.y()))
            if gaze.warning:
                self.dot(x, y, 9, "#50ffca44")
                self.dot(x, y, 5, AMBER)
            else:
                self.dot(x, y, 14, "#4400bea8")
                self.dot(x, y, 9, "#00adaf")
                self.dot(x, y, 6.5, "#ffffff")
                self.dot(x, y, 4, TEAL)
        self.restore()
