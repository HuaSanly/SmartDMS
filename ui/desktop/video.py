"""按原始比例显示视频，所有标注均使用当前帧的推理结果。"""

from __future__ import annotations

from PyQt6.QtCore import QRectF, QSizeF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainterPath
from PyQt6.QtWidgets import QWidget
from qfluentwidgets import FluentIcon as Icon

from .graphics import AMBER, CENTER, CYAN, GREEN, RED, WHITE, Canvas, gradient
from .session import GazeReadout


class VideoView(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.data = {}
        self.message = ""
        self.expanded = False
        self.paused = False

    def paintEvent(self, event):
        with Canvas(self) as painter:
            square = self.expanded and (self.window().isMaximized() or self.window().isFullScreen())
            draw_video(painter, self.data, self.message, self.expanded, self.paused, 0 if square else 12)


def draw_video(p: Canvas, data: dict, message: str, large: bool, paused: bool = False,
               radius: int = 12) -> None:
    rect = QRectF(p.viewport())
    image: QImage | None = data.get("image")
    has_frame = image is not None and not image.isNull()
    if has_frame:
        # 圆角和文字都以实际画面为边界，保留完整视野。
        scale = min(rect.width() / image.width(), rect.height() / image.height())
        center = rect.center()
        rect.setSize(QSizeF(image.size()) * scale)
        rect.moveCenter(center)
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(rect, radius, radius)
    p.setClipPath(clip)
    if has_frame:
        p.drawImage(rect, image)
        head = data["state"].get("head") or {}
        box = head.get("face_bbox")
        if data.get("options") and data["options"].face and box is not None:
            # 使用适配窗口后的坐标，保证四角的线宽不随视频分辨率变化。
            x1, y1, x2, y2 = box
            length = min(24, scale * min(x2 - x1, y2 - y1) * .16)
            for x, dx in ((x1, length), (x2, -length)):
                for y, dy in ((y1, length), (y2, -length)):
                    u, v = rect.left() + x * scale, rect.top() + y * scale
                    p.line(u, v, u + dx, v, "#2ff6e1", 2.5)
                    p.line(u, v, u, v + dy, "#2ff6e1", 2.5)
        captions_rect = rect
        if not message:
            fps = data.get("fps")
            value = "已暂停" if paused else f"{fps:.0f} FPS" if fps is not None else "— FPS"
            size = 16 if large else 12 if rect.height() < 400 else 14
            height = size + 12
            width = size * 5 + 6
            x, y = rect.left() + 10, rect.top() + 10
            p.box(x, y, width, height, "#bd07182b", None, 7)
            p.text(x, y, width, height, value, size, WHITE, CENTER, bold=True)
            captions_rect = rect.adjusted(0, height + 8, 0, 0)
        if data.get("captions"):
            _captions(p, captions_rect, data["captions"], large)
        if data.get("options"):
            _badges(p, rect, data, data["options"], large)
    else:
        p.fillRect(rect, gradient(0, 125, 0, 420, "#0b1b30", "#102a46"))
    if message:
        if has_frame:
            box = QRectF(rect.right() - 350, rect.bottom() - 46, 340, 38)
            p.box(box.x(), box.y(), box.width(), box.height(), "#ce081522")
            p.text(box.x(), box.y(), box.width(), box.height(), message[:20], 16, align=CENTER)
        else:
            p.text(16, rect.center().y() - 25, rect.width() - 32, 50, message[:32], 16, align=CENTER)
    p.restore()


def _badges(p, rect, data, options, large):
    """保留中文提示；锁定状态以行为模块返回的主驾跟踪结果为准。"""
    x, y = rect.right() - 163, rect.top() + (83 if large else 14)
    observation = data["state"].get("behavior_observation") or {}
    lock = observation.get("driver_lock")
    if options.driver and lock in ("locked", "lost", "searching"):
        text = {"locked": "主驾已锁定", "lost": "主驾跟踪丢失", "searching": "搜索主驾"}[lock]
        p.box(x, y, 148, 35, "#ce07182b")
        p.dot(x + 16, y + 17, 5, GREEN if lock == "locked" else AMBER)
        p.text(x + 29, y, 118, 35, text, 16)
        y += 43
    gaze = data.get("gaze", GazeReadout())
    if options.gaze_status and gaze.zone:
        p.box(x, y, 148, 35, "#ce07182b", CYAN)
        p.icon(Icon.VIEW, x + 10, y + 7, 21)
        p.text(x + 33, y, 109, 35, gaze.caption, 16, CYAN, CENTER)


def _captions(p, rect, lines, large):
    """在目标窗口分辨率上排字，避免高分辨率视频缩小后数字不可读。"""
    width = max(220, min(430, rect.width() * .34))
    size = max(10, min(17 if large else 14, int(rect.height() / 30)))
    x, y = rect.left() + 10, rect.top() + 9
    font = QFont("Consolas")
    font.setPixelSize(size)
    p.setFont(font)
    metrics = p.fontMetrics()
    rows = []
    for line, bgr in lines:
        color = {(0, 255, 0): GREEN, (0, 0, 255): RED, (0, 220, 255): AMBER,
                 (0, 140, 255): AMBER}.get(bgr, WHITE)
        # 每条尽量完整，较长的分区名、失效原因或并发事件按字段折行。
        text = ""
        parts = line.split(" | ")
        if parts[0].startswith("FPS:") and len(parts) > 1:
            parts = parts[1:]
        if line.startswith("Behavior: "):
            parts = line.split(", ")
        for part in parts:
            separator = ", " if line.startswith("Behavior: ") else " | "
            joined = text + separator + part if text else part
            if text and metrics.horizontalAdvance(joined) > width:
                rows.append((text, color))
                text = part
            else:
                text = joined
        rows.append((text, color))
    step = min(size + 5, (rect.height() - 28) / len(rows))
    if step < size + 2:
        font.setPixelSize(max(8, int(step) - 2))
        p.setFont(font)
        metrics = p.fontMetrics()
    panel_width = max(metrics.horizontalAdvance(text) for text, _ in rows) + 14
    p.box(x, y, panel_width, step * len(rows) + 6, "#b307182b", None, 6)
    for i, (text, color) in enumerate(rows):
        top = y + 3 + i * step
        p.setPen(QColor(color))
        p.drawText(QRectF(x + 7, top, panel_width - 7, step), Qt.AlignmentFlag.AlignVCenter, text)
