"""视频标注与轻量绘图画布。"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from qfluentwidgets import Theme

from .theme import palette, tabular_font

CENTER = Qt.AlignmentFlag.AlignCenter
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter


def gradient(x, y, dx, dy, *colors):
    brush = QLinearGradient(x, y, x + dx, y + dy)
    for index, color in enumerate(colors):
        brush.setColorAt(index / (len(colors) - 1), QColor(color))
    return brush


def pen(color, width=1):
    return QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin)


class Canvas(QPainter):
    def __init__(self, widget):
        super().__init__(widget)
        self.colors = palette()
        self.setRenderHints(self.RenderHint.Antialiasing | self.RenderHint.SmoothPixmapTransform)

    def text(self, x, y, width, height, value, size=18, color=None, align=LEFT, bold=False):
        if str(value).isascii():
            font = tabular_font(size, bold)
        else:
            font = QFont("Microsoft YaHei UI")
            font.setPixelSize(size)
            font.setBold(bold)
        self.setFont(font)
        self.setPen(QColor(color or self.colors.white))
        self.drawText(QRectF(x, y, width, height), align, str(value))

    def icon(self, key, x, y, size=25):
        key.render(self, QRectF(x, y, size, size), Theme.DARK)

    def box(self, x, y, w, h, fill, border=None, radius=12):
        self.setBrush(QColor(fill) if isinstance(fill, str) else fill)
        self.setPen(pen(border) if border else Qt.PenStyle.NoPen)
        self.drawRoundedRect(QRectF(x, y, w, h), radius, radius)

    def line(self, x, y, end_x, end_y, color=None, width=1):
        self.setPen(pen(color or self.colors.border, width))
        self.drawLine(QPointF(x, y), QPointF(end_x, end_y))

    def dot(self, x, y, radius, color):
        self.setPen(Qt.PenStyle.NoPen)
        self.setBrush(QColor(color))
        self.drawEllipse(QPointF(x, y), radius, radius)
