"""视频标注、趋势线和座舱示意图。"""

from __future__ import annotations

from functools import lru_cache
from math import isfinite

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtSvg import QSvgRenderer
from qfluentwidgets import FluentIcon, Theme

from perception.eye_tracker.inference import GazeZones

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


# 车道线的远端、近端坐标（半宽，高度），同时用于投影视线光点。
_LANE_FAR = (30, 15)
_LANE_NEAR = (58, 54.5)


def _wheel_x(zones: GazeZones) -> int:
    return -38 if zones.driver_side == "left" else 38


def _cabin_point(zone: str | None, zones: GazeZones, yaw: float | None,
                 pitch: float | None) -> tuple[float, float] | None:
    """按当帧分区限制光点的移动范围。相对角向右、向下为正。"""
    if not zone or yaw is None or pitch is None or not (isfinite(yaw) and isfinite(pitch)):
        return None
    if zone == "off_road_other":
        scale = max(abs(yaw) / 122, abs(pitch) / 40)
        return (yaw / scale, 45 + pitch / scale) if scale else None

    def unit(value: float, low: float, high: float) -> float:
        return max(0., min(1., (value - low) / (high - low)))

    side = 1 if zones.driver_side == "left" else -1
    road = zones.road_yaw_deg
    up, down = zones.road_pitch_up_deg, zones.road_pitch_down_deg
    near, far = zones.mirror_yaw_min_deg, zones.mirror_yaw_max_deg
    lower = zones.instrument_pitch_down_deg
    x = 2 * unit(yaw, -road, road) - 1
    y = 2 * unit(pitch, -up, down) - 1
    dash = unit(pitch, down, lower)
    if zone == "road_ahead":
        height = 34 + 13 * y
        far_width, top = _LANE_FAR
        near_width, bottom = _LANE_NEAR
        half_width = far_width + (near_width - far_width) * (height - top) / (bottom - top)
        return (half_width - 12) * x, height
    if zone in ("left_mirror", "right_mirror"):
        mirror = -1 if zone == "left_mirror" else 1
        return mirror * (99 + 14 * unit(abs(yaw), near, far)), 43 + 4 * y
    if zone == "rearview_mirror":
        return side * (20 * unit(side * yaw, 0, near) - 10), 8 + 6 * unit(pitch, -2 * up, -up)
    if zone == "instrument_cluster":
        return _wheel_x(zones) + 12 * x, 60 + 6 * dash
    if zone == "center_console":
        return side * (24 * unit(side * yaw, road, far) - 5), 68 + 12 * dash
    if zone == "lap_phone_zone":
        return _wheel_x(zones) + 16 * yaw / near, 83 + 7 * unit(pitch, lower, 90)
    if zone == "passenger_side":
        return side * (33 + 49 * unit(side * yaw, road, 90)), 60 + 19 * unit(pitch, -up, 90)
    return None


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

    def cabin(self, zone: str | None, zones: GazeZones,
              yaw: float | None, pitch: float | None) -> None:
        """驾驶员视角的座舱示意图。标记指示分区，不代表实测的像素位置。"""
        self.save()
        if zone is None:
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

        point = _cabin_point(zone, zones, yaw, pitch)
        if point is not None:
            x, y = point
            if zone == "off_road_other":
                self.dot(x, y, 9, "#50ffca44")
                self.dot(x, y, 5, AMBER)
            else:
                self.dot(x, y, 14, "#4400bea8")
                self.dot(x, y, 9, "#00adaf")
                self.dot(x, y, 6.5, "#ffffff")
                self.dot(x, y, 4, TEAL)
        self.restore()
