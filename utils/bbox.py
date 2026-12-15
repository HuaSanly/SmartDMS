"""原图坐标系中的二维框平滑。"""

FloatBox = tuple[float, float, float, float]


def smooth_box(previous: FloatBox, current: FloatBox, *, dead_zone: float = 0.0) -> FloatBox:
    """按各边位移相对框尺寸的比例调整 EMA 权重。"""
    dx1, dy1, dx2, dy2 = (new - old for old, new in zip(previous, current))
    dx, dy = max(abs(dx1), abs(dx2)), max(abs(dy1), abs(dy2))
    if max(dx, dy) < dead_zone:
        return previous

    x1, y1, x2, y2 = previous
    motion = max(dx / max(1.0, x2 - x1), dy / max(1.0, y2 - y1))
    weight = 0.35 + 0.50 * min(motion / 0.25, 1.0)
    return x1 + weight * dx1, y1 + weight * dy1, x2 + weight * dx2, y2 + weight * dy2
