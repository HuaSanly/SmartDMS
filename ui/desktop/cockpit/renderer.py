"""原生 OpenGL 4.1 Core 企业级影棚座舱渲染器、轨道相机与 3D 锚定标注层。"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, radians, sin, tan
from typing import Any

import numpy as np
from PyQt6.QtCore import QElapsedTimer, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor, QFont, QFontMetricsF, QImage, QMatrix4x4, QOffscreenSurface, QOpenGLContext,
    QPainter, QPainterPath, QPen, QRadialGradient, QSurfaceFormat, QVector3D,
)
from PyQt6.QtOpenGL import (
    QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat,
    QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile, QOpenGLVertexArrayObject,
)
from PyQt6.QtWidgets import QWidget

from utils import get_logger

from ..session import LABELS
from ..theme import CockpitPalette, cockpit_palette
from .behavior_poses import GESTURE_SPECS
from .geometry import EYE_Y, HEAD_REF, MOUTH_Y, DriverSide, Mesh, build_geometry, unit
from .gltf_loader import CarSubMesh, load_porsche_boxster
from .mapper import CockpitSmoother, CockpitState
from .shaders import (
    BEAM_FRAG, BEAM_VERT, BG_FRAG, BG_VERT, DISC_FRAG, DISC_VERT,
    LINE_FRAG, LINE_VERT, SHADOW_FRAG, SHADOW_VERT,
    SOLID_STUDIO_FRAG, SOLID_STUDIO_VERT, compile_program,
)

logger = get_logger(__name__)

# OpenGL 常用枚举常量（避免引入 PyOpenGL 额外依赖）。
GL_TRIANGLES = 0x0004
GL_LINES = 0x0001
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406
GL_DEPTH_TEST = 0x0B71
GL_BLEND = 0x0BE2
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_R32F = 0x822E
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_NEAREST = 0x2600
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_CLAMP_TO_EDGE = 0x812F

GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_ZERO = 0x0000
GL_ONE = 0x0001
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100

SHADOW_SIZE = 1024
SCENE_INTERVAL_MS = 100
SCENE_MAX_WIDTH = 560
SCENE_MAX_HEIGHT = 420
KEY_LIGHT_DIR = unit(np.array([-0.38, 0.86, 0.36], dtype=float))

# 程序化兜底座舱的材质粗糙度与金属度配置（颜色由 CockpitPalette 动态注入）。
FALLBACK_MAT_SPEC: dict[str, tuple[str, float, float]] = {
    "floor": ("floor", 0.90, 0.0),
    "dash": ("car_dash", 0.72, 0.04),
    "leather": ("car_leather", 0.76, 0.0),
    "trim": ("car_trim", 0.56, 0.10),
    "metal": ("car_metal", 0.28, 0.70),
    "mirror": ("car_metal", 0.16, 0.82),
    "display": ("car_trim", 0.24, 0.05),
}


@dataclass(frozen=True)
class CameraPreset:
    name: str
    target: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    distance: float


# 30° 产品摄影焦段机位：默认左斜 3/4 俯视（三分法构图），正脸看表情细节，俯视纵览全舱。
PRESETS: dict[str, CameraPreset] = {
    "left_oblique": CameraPreset("left_oblique", (0.28, 0.12, 0.24), -136.0, 27.0, 2.78),
    "front_face": CameraPreset("front_face", (0.04, 0.25, 0.06), -18.0, 18.0, 1.88),
    "top": CameraPreset("top", (0.345, 0.02, 0.14), -168.0, 68.0, 4.45),
}


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _mat4_from_numpy(m: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*(float(v) for v in m.ravel()))


def _trs_matrix(
    translation=(0.0, 0.0, 0.0),
    rot3: np.ndarray | None = None,
    scale=(1.0, 1.0, 1.0),
) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    r = np.eye(3, dtype=np.float32) if rot3 is None else np.asarray(rot3, dtype=np.float32)
    s = np.diag(np.asarray(scale, dtype=np.float32))
    mat[:3, :3] = r @ s
    mat[:3, 3] = np.asarray(translation, dtype=np.float32)
    return mat


def _basis_from_normal(normal: np.ndarray) -> np.ndarray:
    n = unit(np.asarray(normal, dtype=float))
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    right = unit(np.cross(ref, n))
    up = unit(np.cross(n, right))
    return np.column_stack((right, up, n))


def _look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """座舱使用 (+X 车右, +Y 车顶, +Z 车前) 左手米制坐标，映射到 OpenGL 视图空间。"""
    f = unit(target - eye)
    r = unit(np.cross(np.asarray(up, dtype=float), f))
    u = np.cross(f, r)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -r @ eye, -u @ eye, f @ eye
    return m


def _perspective(fov_deg: float, aspect: float, near: float = 0.05, far: float = 30.0) -> np.ndarray:
    f = 1.0 / tan(radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 0.1)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _ortho(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 2.0 / (right - left)
    m[1, 1] = 2.0 / (top - bottom)
    m[2, 2] = -2.0 / (far - near)
    m[0, 3] = -(right + left) / (right - left)
    m[1, 3] = -(top + bottom) / (top - bottom)
    m[2, 3] = -(far + near) / (far - near)
    return m


def _build_light_vp(driver_side: DriverSide, visual_mirror: bool) -> np.ndarray:
    sign = -1.0 if (driver_side == "right" or visual_mirror) else 1.0
    center = np.array([0.345 * sign, 0.0, 0.15], dtype=float)
    eye = center + KEY_LIGHT_DIR * 5.0
    return _ortho(-2.55, 2.55, -2.55, 2.55, 0.4, 10.5) @ _look_at(eye, center)


def _slot_color(cp: CockpitPalette, slot: str, original: tuple[float, float, float]) -> tuple[float, float, float]:
    if slot == "original":
        return original
    return getattr(cp, f"car_{slot}", cp.car_dash)


def _tone_rgb(cp: CockpitPalette, tone: str) -> tuple[float, float, float]:
    if tone == "danger":
        return cp.danger
    if tone == "warning":
        return cp.warning
    if tone == "normal":
        return cp.accent
    return cp.idle


class OrbitCamera:
    """支持平滑预设运镜与鼠标自由旋转/缩放的产品级轨道相机（30° 长焦感）。"""

    def __init__(
        self,
        preset: str = "left_oblique",
        *,
        driver_side: DriverSide = "left",
        visual_mirror: bool = False,
    ) -> None:
        self.visual_mirror = visual_mirror
        self.set_preset(preset, driver_side=driver_side, animate=False)

    def set_preset(self, name: str, *, driver_side: DriverSide = "left", animate: bool = True) -> None:
        preset = PRESETS.get(name, PRESETS["left_oblique"])
        self.preset_name = preset.name
        tgt = np.array(preset.target, dtype=float)
        yaw = preset.yaw_deg
        if driver_side == "right" or self.visual_mirror:
            tgt[0], yaw = -tgt[0], -yaw
        if not animate:
            self.target, self.yaw_deg, self.pitch_deg, self.distance = (
                tgt, yaw, preset.pitch_deg, preset.distance,
            )
            self._anim = None
            return
        dy = (yaw - self.yaw_deg + 180.0) % 360.0 - 180.0
        self._anim = (
            self.target.copy(), self.yaw_deg, self.pitch_deg, self.distance,
            tgt, self.yaw_deg + dy, preset.pitch_deg, preset.distance, 0.0,
        )

    def orbit(self, dx_px: float, dy_px: float) -> None:
        self._anim = None
        self.yaw_deg = (self.yaw_deg + dx_px * 0.42 + 180.0) % 360.0 - 180.0
        self.pitch_deg = max(4.0, min(82.0, self.pitch_deg + dy_px * 0.34))

    def zoom(self, delta_steps: float) -> None:
        self._anim = None
        self.distance = max(1.05, min(7.40, self.distance * (0.90 ** delta_steps)))

    def step(self, dt: float) -> bool:
        if self._anim is None:
            return False
        t0, y0, p0, d0, t1, y1, p1, d1, elapsed = self._anim
        elapsed += max(0.0, dt)
        progress = min(1.0, elapsed / 0.32)
        e = _ease_out_cubic(progress)
        self.target = t0 + (t1 - t0) * e
        self.yaw_deg = y0 + (y1 - y0) * e
        self.pitch_deg = p0 + (p1 - p0) * e
        self.distance = d0 + (d1 - d0) * e
        if progress >= 1.0:
            self._anim = None
        else:
            self._anim = (t0, y0, p0, d0, t1, y1, p1, d1, elapsed)
        return True

    def eye(self) -> np.ndarray:
        yaw, pitch = radians(self.yaw_deg), radians(self.pitch_deg)
        offset = self.distance * np.array([
            cos(pitch) * sin(yaw),
            sin(pitch),
            cos(pitch) * cos(yaw),
        ])
        return self.target + offset

    def view_projection(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        eye = self.eye()
        view = _look_at(eye, self.target)
        aspect = max(width, 1) / max(height, 1)
        proj = _perspective(30.0, aspect)
        # 窄卡片在水平方向保留驾驶员和前风挡构图。
        if aspect < 1.28:
            proj[:2] *= aspect / 1.28
        return proj @ view, eye


@dataclass
class _GPUMesh:
    mesh: Mesh
    vao: QOpenGLVertexArrayObject
    vbo: QOpenGLBuffer
    tri_ebo: QOpenGLBuffer | None
    line_ebo: QOpenGLBuffer | None
    tri_count: int
    line_count: int


@dataclass
class _CarGPUMesh:
    submesh: CarSubMesh
    vao: QOpenGLVertexArrayObject
    vbo: QOpenGLBuffer
    tri_ebo: QOpenGLBuffer
    tri_count: int


class CockpitGLWidget(QWidget):
    """使用离屏 OpenGL 渲染座舱，普通 QWidget 负责合成和矢量标注。"""

    presetChanged = pyqtSignal(str)
    doubleClicked = pyqtSignal()

    def __init__(
        self,
        parent=None,
        *,
        driver_side: DriverSide = "left",
        visual_mirror: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.setMouseTracking(False)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, False)
        self.radius = 8

        self._driver_side: DriverSide = driver_side
        self._dark_mode = False
        self._border_tone = "idle"
        self.smoother = CockpitSmoother(driver_side=driver_side, visual_mirror=visual_mirror)
        self.camera = OrbitCamera(driver_side=driver_side, visual_mirror=visual_mirror)

        self._ctx: QOpenGLContext | None = None
        self._surface: QOffscreenSurface | None = None
        self._fbo_scene: QOpenGLFramebufferObject | None = None
        self._fbo_static: QOpenGLFramebufferObject | None = None
        self._fbo_shadow: QOpenGLFramebufferObject | None = None
        self._fbo_size = QSize()
        self._frame_image: QImage | None = None
        self._last_vp: np.ndarray | None = None
        self._dirty_gl = True
        self._shadow_dirty = True
        self._static_view: tuple | None = None
        self._last_scene: tuple | None = None
        self._redraw_requested = True

        self._gl: Any = None
        self._gl_ready = False
        self._gl_failed = False
        self._programs: dict[str, Any] = {}
        self._material_uniforms: dict[str, int] = {}
        self._gpu_meshes: dict[str, _GPUMesh] = {}
        self._car_meshes: list[_CarGPUMesh] = []
        self._bg_vao: QOpenGLVertexArrayObject | None = None
        self._drag_pos: QPointF | None = None
        self._active = True

        self._elapsed = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(SCENE_INTERVAL_MS)
        self._timer.timeout.connect(self._tick)

    @property
    def gl_ready(self) -> bool:
        return self._gl_ready and not self._gl_failed

    @property
    def dark_mode(self) -> bool:
        return self._dark_mode

    def set_dark_mode(self, dark: bool) -> None:
        if self._dark_mode != bool(dark):
            self._dark_mode = bool(dark)
            self._mark_dirty()

    def set_border_tone(self, tone: str) -> None:
        if self._border_tone != tone:
            self._border_tone = tone
            self.update()

    def set_radius(self, radius: int) -> None:
        if self.radius != radius:
            self.radius = radius
            self.update()

    def set_driver_side(self, side: DriverSide) -> None:
        if side not in ("left", "right") or side == self._driver_side:
            return
        self._driver_side = side
        self.smoother.driver_side = side
        self.camera.set_preset(self.camera.preset_name, driver_side=side, animate=False)
        self._shadow_dirty = True
        if self._gl_ready and self._ctx is not None and self._surface is not None:
            if self._ctx.makeCurrent(self._surface):
                self._upload_meshes()
                self._ctx.doneCurrent()
        self._mark_dirty()

    def set_preset(self, name: str, *, animate: bool = True) -> None:
        self.camera.set_preset(name, driver_side=self._driver_side, animate=animate)
        self.presetChanged.emit(self.camera.preset_name)
        self._ensure_running()
        self._mark_dirty()

    def reset_view_and_pose(self) -> None:
        self.smoother.reset_neutral_pose()
        self.set_preset("left_oblique", animate=True)

    def push_state(self, raw_state: dict[str, Any], gaze, driver_side: DriverSide = "left") -> None:
        if driver_side != self._driver_side:
            self.set_driver_side(driver_side)
        self.smoother.set_target(raw_state, gaze)
        self._ensure_running()

    def suspend(self) -> None:
        self._active = False
        self._timer.stop()

    def resume(self) -> None:
        self._active = True
        self._ensure_running()

    def _mark_dirty(self) -> None:
        self._redraw_requested = True
        self._ensure_running()

    def _scene_signature(self, state: CockpitState) -> tuple:
        """量化可见变化，避免姿态浮点抖动反复触发 GPU 读回。"""
        return (
            tuple(np.round(state.quaternion, 3)),
            tuple(np.round(state.offset, 3)),
            tuple(np.round(state.wrist_left, 3)),
            tuple(np.round(state.wrist_right, 3)),
            round(state.eye_open, 2), round(state.mouth_open, 2),
            round(state.eye_alert, 2), round(state.ghost, 2),
            round(state.gaze_alpha, 2), tuple(np.round(state.hit_point, 2)),
            state.zone, state.zone_caption, state.outside_mirror, state.tone,
            state.spatial_alerts, state.hand_prop, state.active_behavior,
            state.active_hand, round(state.gesture_blend, 2),
        )

    def _ensure_running(self) -> None:
        if self._active and self.isVisible() and not self.window().isMinimized():
            if not self._timer.isActive():
                self._elapsed.start()
                self._timer.start()

    def _tick(self) -> None:
        if not self.isVisible() or self.window().isMinimized():
            self._timer.stop()
            return
        dt = min(0.25, max(0.001, self._elapsed.restart() / 1000.0))
        state = self.smoother.step(dt)
        camera_moved = self.camera.step(dt)
        animated = (
            state.spatial_alerts or state.active_behavior is not None
            or state.gesture_blend > 1e-3 or len(state.gaze_trail) > 1
            or (state.gaze_alpha > 0.02 and state.zone != "road_ahead")
        )
        if self._redraw_requested or camera_moved or animated or self._scene_signature(state) != self._last_scene:
            self._redraw_requested = False
            self._dirty_gl = True
            self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._active = True
        self._ensure_running()
        self._mark_dirty()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._mark_dirty()

    def closeEvent(self, event) -> None:
        self.suspend()
        self._cleanup_gl()
        super().closeEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.set_preset("left_oblique", animate=True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            self.camera.orbit(delta.x(), delta.y())
            self._mark_dirty()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_pos is not None:
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.camera.zoom(steps)
            self._mark_dirty()
            event.accept()
            return
        super().wheelEvent(event)

    # ---- 离屏 OpenGL 4.1 Core 生命周期 ----

    def _init_offscreen_gl(self) -> None:
        if self._gl_ready or self._gl_failed:
            return
        try:
            fmt = QSurfaceFormat()
            fmt.setVersion(4, 1)
            fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            fmt.setDepthBufferSize(24)

            ctx = QOpenGLContext()
            ctx.setFormat(fmt)
            if not ctx.create():
                raise RuntimeError("OpenGL 4.1 offscreen context creation failed")

            surface = QOffscreenSurface()
            surface.setFormat(ctx.format())
            surface.create()
            if not surface.isValid() or not ctx.makeCurrent(surface):
                raise RuntimeError("OpenGL offscreen surface unavailable")

            profile = QOpenGLVersionProfile()
            profile.setVersion(4, 1)
            profile.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            funcs = QOpenGLVersionFunctionsFactory.get(profile, ctx)
            if funcs is None or not funcs.initializeOpenGLFunctions():
                ctx.doneCurrent()
                raise RuntimeError("OpenGL 4.1 Core functions unavailable")

            self._ctx = ctx
            self._surface = surface
            self._gl = funcs
            self.destroyed.connect(self._cleanup_gl)

            self._programs = {
                "bg": compile_program(self, BG_VERT, BG_FRAG),
                "shadow": compile_program(self, SHADOW_VERT, SHADOW_FRAG),
                "solid": compile_program(self, SOLID_STUDIO_VERT, SOLID_STUDIO_FRAG),
                "line": compile_program(self, LINE_VERT, LINE_FRAG),
                "beam": compile_program(self, BEAM_VERT, BEAM_FRAG),
                "disc": compile_program(self, DISC_VERT, DISC_FRAG),
            }
            self._bg_vao = QOpenGLVertexArrayObject(self)
            self._bg_vao.create()
            self._ensure_shadow_fbo()
            self._upload_meshes()
            ctx.doneCurrent()
            self._gl_ready = True
            self._gl_failed = False
        except Exception as error:
            logger.warning("离屏 OpenGL 4.1 初始化失败，自动切换 2D 透视回退渲染：%s", error)
            self._gl_ready = False
            self._gl_failed = True

    def _ensure_shadow_fbo(self) -> None:
        if self._fbo_shadow is not None and self._fbo_shadow.isValid():
            return
        sfmt = QOpenGLFramebufferObjectFormat()
        sfmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
        sfmt.setInternalTextureFormat(GL_R32F)
        fbo = QOpenGLFramebufferObject(QSize(SHADOW_SIZE, SHADOW_SIZE), sfmt)
        if fbo.isValid():
            gl = self._gl
            gl.glBindTexture(GL_TEXTURE_2D, fbo.texture())
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            gl.glBindTexture(GL_TEXTURE_2D, 0)
            self._fbo_shadow = fbo
            self._shadow_dirty = True
        else:
            self._fbo_shadow = None

    def _ensure_fbos(self, pixel_size: QSize) -> bool:
        if self._fbo_size == pixel_size:
            return True
        self._fbo_scene = None
        self._fbo_static = None
        self._fbo_size = QSize()
        self._static_view = None

        scene_format = QOpenGLFramebufferObjectFormat()
        scene_format.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
        scene = QOpenGLFramebufferObject(pixel_size, scene_format)
        static = QOpenGLFramebufferObject(pixel_size, scene_format)
        if not scene.isValid() or not static.isValid():
            return False
        self._fbo_scene = scene
        self._fbo_static = static
        self._fbo_size = QSize(pixel_size)
        return True

    def _release_meshes(self) -> None:
        for item in self._gpu_meshes.values():
            if item.tri_ebo is not None:
                item.tri_ebo.destroy()
            if item.line_ebo is not None:
                item.line_ebo.destroy()
            item.vbo.destroy()
            item.vao.destroy()
        self._gpu_meshes.clear()
        for item in self._car_meshes:
            item.tri_ebo.destroy()
            item.vbo.destroy()
            item.vao.destroy()
        self._car_meshes.clear()

    def _cleanup_gl(self) -> None:
        ctx, surface = self._ctx, self._surface
        if ctx is None or surface is None:
            return
        if ctx.makeCurrent(surface):
            self._fbo_scene = None
            self._fbo_static = None
            self._static_view = None
            self._fbo_shadow = None
            self._fbo_size = QSize()
            self._release_meshes()
            if self._bg_vao is not None:
                self._bg_vao.destroy()
                self._bg_vao = None
            for prog in self._programs.values():
                prog.release()
            self._programs.clear()
            self._material_uniforms.clear()
            ctx.doneCurrent()
        self._gl_ready = False
        self._ctx = None
        self._surface = None
        self._frame_image = None
        self._dirty_gl = True

    def _upload_meshes(self) -> None:
        self._release_meshes()
        solid = self._programs["solid"]
        for mesh in build_geometry(self._driver_side, self.smoother.visual_mirror):
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            vao.bind()

            interleaved = np.ascontiguousarray(
                np.column_stack((mesh.vertices, mesh.normals, mesh.weights, mesh.ao)), dtype=np.float32
            )
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            vbo.allocate(interleaved.tobytes(), interleaved.nbytes)

            stride = interleaved.strides[0]
            for index, offset, size in ((0, 0, 3), (1, 3, 3), (2, 6, 3), (3, 9, 1)):
                solid.enableAttributeArray(index)
                solid.setAttributeBuffer(index, GL_FLOAT, offset * 4, size, stride)

            tri_ebo = None
            if mesh.triangles.size:
                tri_data = np.ascontiguousarray(mesh.triangles, dtype=np.uint32)
                tri_ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                tri_ebo.create()
                tri_ebo.bind()
                tri_ebo.allocate(tri_data.tobytes(), tri_data.nbytes)
                tri_ebo.release()

            line_ebo = None
            if mesh.lines.size:
                line_data = np.ascontiguousarray(mesh.lines, dtype=np.uint32)
                line_ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                line_ebo.create()
                line_ebo.bind()
                line_ebo.allocate(line_data.tobytes(), line_data.nbytes)
                line_ebo.release()

            vbo.release()
            vao.release()
            self._gpu_meshes[mesh.name] = _GPUMesh(
                mesh=mesh, vao=vao, vbo=vbo, tri_ebo=tri_ebo, line_ebo=line_ebo,
                tri_count=int(mesh.triangles.size), line_count=int(mesh.lines.size),
            )

        try:
            car_subs = load_porsche_boxster(self._driver_side)
        except Exception as error:
            logger.warning("保时捷 GLB 车模加载失败，回退至程序化左舵座舱：%s", error)
            car_subs = ()
        for sub in car_subs:
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            vao.bind()
            weights = np.zeros_like(sub.vertices, dtype=np.float32)
            weights[:, 0] = 1.0
            interleaved = np.ascontiguousarray(
                np.column_stack((sub.vertices, sub.normals, weights, sub.ao)), dtype=np.float32
            )
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            vbo.bind()
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            vbo.allocate(interleaved.tobytes(), interleaved.nbytes)
            stride = interleaved.strides[0]
            for index, offset, size in ((0, 0, 3), (1, 3, 3), (2, 6, 3), (3, 9, 1)):
                solid.enableAttributeArray(index)
                solid.setAttributeBuffer(index, GL_FLOAT, offset * 4, size, stride)
            tri_ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            tri_ebo.create()
            tri_ebo.bind()
            tri_ebo.allocate(sub.triangles.tobytes(), sub.triangles.nbytes)
            tri_ebo.release()
            vbo.release()
            vao.release()
            self._car_meshes.append(_CarGPUMesh(
                submesh=sub, vao=vao, vbo=vbo, tri_ebo=tri_ebo, tri_count=int(sub.triangles.size),
            ))
        self._shadow_dirty = True
        self._static_view = None

    def grabFramebuffer(self) -> QImage:
        """渲染并返回最新一帧离屏 OpenGL 图像（供测试或截图调用）。"""
        self._render_offscreen()
        if self._frame_image is not None:
            return self._frame_image.mirrored(False, True)
        return QImage()

    def _render_shadow_pass(self, light_vp_qt: QMatrix4x4) -> None:
        gl = self._gl
        self._fbo_shadow.bind()
        gl.glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE)
        gl.glClearColor(1.0, 1.0, 1.0, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)

        prog = self._programs["shadow"]
        prog.bind()
        prog.setUniformValue("uLightVP", light_vp_qt)
        prog.setUniformValue("uModel", QMatrix4x4())
        prog.setUniformValue("uSkinned", 0)

        def cast(gpu):
            gpu.vao.bind()
            gpu.tri_ebo.bind()
            gl.glDrawElements(GL_TRIANGLES, gpu.tri_count, GL_UNSIGNED_INT, None)
            gpu.tri_ebo.release()
            gpu.vao.release()

        if self._car_meshes:
            for item in self._car_meshes:
                if not item.submesh.material.transparent:
                    cast(item)
        else:
            for gpu in self._gpu_meshes.values():
                if gpu.mesh.group in FALLBACK_MAT_SPEC and gpu.mesh.group != "floor" and gpu.tri_count:
                    cast(gpu)

        prog.release()
        self._fbo_shadow.release()

    def _render_offscreen(self) -> None:
        self._dirty_gl = self._redraw_requested = False
        self._last_scene = self._scene_signature(self.smoother.current)
        if not self._gl_ready and not self._gl_failed:
            self._init_offscreen_gl()
        if not self.gl_ready or self._ctx is None or self._surface is None:
            return
        # 高清矢量标注由 QWidget 绘制，3D 颜色/深度只按受限尺寸缓存。
        width, height = max(1, self.width()), max(1, self.height())
        scale = min(1.0, SCENE_MAX_WIDTH / width, SCENE_MAX_HEIGHT / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        if not self._ctx.makeCurrent(self._surface):
            self._last_scene = None
            return
        try:
            if not self._ensure_fbos(QSize(w, h)):
                self._frame_image = None
                return
            light_vp_qt = _mat4_from_numpy(_build_light_vp(self._driver_side, self.smoother.visual_mirror))
            if self._shadow_dirty and self._fbo_shadow is not None:
                self._render_shadow_pass(light_vp_qt)
                self._shadow_dirty = False

            camera = self.camera
            static_view = (width, height, self._dark_mode, camera.yaw_deg,
                           camera.pitch_deg, camera.distance, *camera.target)
            if static_view != self._static_view:
                self._fbo_static.bind()
                self._draw_scene_gl(w, h, light_vp_qt, static=True)
                self._fbo_static.release()
                self._static_view = static_view

            rect = QRect(0, 0, w, h)
            QOpenGLFramebufferObject.blitFramebuffer(
                self._fbo_scene, rect, self._fbo_static, rect, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT,
                GL_NEAREST, 0, 0, QOpenGLFramebufferObject.FramebufferRestorePolicy.DontRestoreFramebufferBinding,
            )
            self._fbo_scene.bind()
            self._draw_scene_gl(w, h, light_vp_qt, static=False)
            self._fbo_scene.release()
            self._frame_image = self._fbo_scene.toImage(False)
        finally:
            self._ctx.doneCurrent()

    def _draw_scene_gl(self, w: int, h: int, light_vp_qt: QMatrix4x4, *, static: bool) -> None:
        gl = self._gl
        state = self.smoother.current
        cp = cockpit_palette(dark=self._dark_mode)
        gl.glViewport(0, 0, w, h)
        gl.glDisable(GL_BLEND)

        vp, eye = self.camera.view_projection(self.width(), self.height())
        self._last_vp = vp
        vp_qt = _mat4_from_numpy(vp)
        eye_vec = QVector3D(float(eye[0]), float(eye[1]), float(eye[2]))
        identity = np.eye(4, dtype=np.float32)
        side_sign = -1.0 if (self._driver_side == "right" or self.smoother.visual_mirror) else 1.0

        if static:
            gl.glDepthMask(True)
            gl.glClearColor(*cp.bg_edge, 1.0)
            gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            # 1. 无缝影棚渐变背景墙。
            gl.glDisable(GL_DEPTH_TEST)
            bg = self._programs["bg"]
            bg.bind()
            bg.setUniformValue("uBgCenter", QVector3D(*cp.bg_center))
            bg.setUniformValue("uBgEdge", QVector3D(*cp.bg_edge))
            self._bg_vao.bind()
            gl.glDrawArrays(GL_TRIANGLES, 0, 3)
            self._bg_vao.release()
            bg.release()

        # 2. 线性空间 GGX PBR + PCF 3x3 软阴影主渲染通道。
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthMask(True)
        gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)
        solid = self._programs["solid"]
        solid.bind()
        locations = self._material_uniforms

        def set_uniform(name, value):
            location = locations.get(name)
            if location is None:
                location = locations[name] = solid.uniformLocation(name)
            solid.setUniformValue(location, value)

        set_uniform("uViewProj", vp_qt)
        set_uniform("uLightVP", light_vp_qt)
        set_uniform("uCameraPos", eye_vec)
        set_uniform("uTime", float(state.time_sec))
        set_uniform("uIsDark", 1.0 if cp.dark else 0.0)
        set_uniform("uCutawaySign", float(side_sign))

        use_shadow = 1 if (self._fbo_shadow is not None and self._fbo_shadow.isValid()) else 0
        if use_shadow:
            gl.glActiveTexture(GL_TEXTURE0)
            gl.glBindTexture(GL_TEXTURE_2D, self._fbo_shadow.texture())
        set_uniform("uShadowMap", 0)
        set_uniform("uUseShadow", use_shadow)
        def draw(
            gpu,
            color,
            roughness: float = 0.65,
            *,
            model=identity,
            alpha: float = 1.0,
            ghost: float = 0.0,
            emission: float = 0.0,
            metallic: float = 0.0,
            clearcoat: float = 0.0,
            skinned: bool = False,
            bones=None,
            collar_y: float = -10.0,
            jacket_color=cp.driver_jacket,
            is_floor: float = 0.0,
            cutaway: float = 0.0,
            alert_rim_color=(0.0, 0.0, 0.0),
            alert_rim_strength: float = 0.0,
        ):
            if bones is not None:
                for i, bone in enumerate(bones):
                    set_uniform(f"uBones[{i}]", _mat4_from_numpy(bone))
            set_uniform("uModel", _mat4_from_numpy(model))
            set_uniform("uSkinned", int(skinned))
            set_uniform("uColor", QVector3D(*color))
            set_uniform("uJacketColor", QVector3D(*jacket_color))
            set_uniform("uCollarY", float(collar_y))
            set_uniform("uRoughness", float(roughness))
            set_uniform("uMetallic", float(metallic))
            set_uniform("uClearcoat", float(clearcoat))
            set_uniform("uAlpha", float(alpha))
            set_uniform("uGhost", float(ghost))
            set_uniform("uEmission", float(emission))
            set_uniform("uIsFloor", float(is_floor))
            set_uniform("uCutaway", float(cutaway))
            set_uniform("uAlertRimColor", QVector3D(*alert_rim_color))
            set_uniform("uAlertRimStrength", float(alert_rim_strength))
            gpu.vao.bind()
            gpu.tri_ebo.bind()
            gl.glDrawElements(GL_TRIANGLES, gpu.tri_count, GL_UNSIGNED_INT, None)
            gpu.tri_ebo.release()
            gpu.vao.release()

        use_porsche = bool(self._car_meshes)
        if static:
            # 保时捷敞篷本身拥有极低腰线与开阔座舱视野，保持完整流畅的雕塑车身，不做生硬网点镂空。
            enable_door_cutaway = False

            if use_porsche:
                # 影棚地面：支持边缘渐隐融入背景墙，保留投射软阴影与车底接触阴影。
                gl.glEnable(GL_BLEND)
                draw(self._gpu_meshes["porsche_stage"], cp.floor, 0.92, is_floor=1.0)
                gl.glDisable(GL_BLEND)

                for item in self._car_meshes:
                    m = item.submesh.material
                    if m.transparent:
                        continue
                    cut = 1.0 if (enable_door_cutaway and m.slot in ("paint", "leather", "trim", "dash")) else 0.0
                    draw(
                        item,
                        _slot_color(cp, m.slot, m.color),
                        m.roughness,
                        metallic=m.metallic,
                        clearcoat=m.clearcoat,
                        emission=m.emission,
                        cutaway=cut,
                    )
            else:
                for gpu in self._gpu_meshes.values():
                    mesh = gpu.mesh
                    if mesh.group not in FALLBACK_MAT_SPEC or not gpu.tri_count:
                        continue
                    attr, rough, metal = FALLBACK_MAT_SPEC[mesh.group]
                    col = getattr(cp, attr)
                    if mesh.group == "floor":
                        gl.glEnable(GL_BLEND)
                        draw(gpu, col, rough, is_floor=1.0)
                        gl.glDisable(GL_BLEND)
                    else:
                        draw(gpu, col, rough, metallic=metal)

            solid.release()
            if use_shadow:
                gl.glBindTexture(GL_TEXTURE_2D, 0)
            return

        # 3. 人偶与行为告警微光（正常状态零发光、冷静克制；告警时仅对应身体部位泛起轻柔轮廓光）。
        cues = {a.cue: a.tone for a in state.spatial_alerts}
        alert_by_label = {a.label: a.tone for a in state.spatial_alerts}
        active_spec = GESTURE_SPECS.get(state.active_behavior) if state.active_behavior else None
        pulse = 0.65 + 0.35 * sin(state.time_sec * 4.2)
        head_rim_col = (0.0, 0.0, 0.0)
        head_rim_str = 0.0
        arm_rim_col = (0.0, 0.0, 0.0)
        arm_rim_str = 0.0
        if state.ghost < 0.5:
            active_tone = alert_by_label.get(state.active_behavior) if state.active_behavior else None
            if "visor" in cues or "mouth" in cues:
                t = cues.get("visor") or cues.get("mouth")
                head_rim_col = _tone_rgb(cp, t)
                head_rim_str = 0.55 * pulse
            if "ear" in cues or "phone" in cues:
                t = cues.get("ear") or cues.get("phone")
                arm_rim_col = _tone_rgb(cp, t)
                arm_rim_str = 0.70 * pulse
            elif active_spec is not None and active_spec.rim_target in ("arm", "both"):
                t = active_tone or cues.get(active_spec.cue) or "warning"
                arm_rim_col = _tone_rgb(cp, t)
                arm_rim_str = 0.65 * pulse * min(1.0, state.gesture_blend)

        if state.ghost > 0.01:
            gl.glEnable(GL_BLEND)
        head = state.bones[2]
        for name in ("pelvis", "leg_left", "leg_right"):
            if name in self._gpu_meshes:
                draw(self._gpu_meshes[name], cp.driver_trousers, 0.84, ghost=state.ghost)
        for name in ("shoe_left", "shoe_right"):
            if name in self._gpu_meshes:
                draw(self._gpu_meshes[name], cp.driver_shoe, 0.74, ghost=state.ghost)

        draw(
            self._gpu_meshes["avatar"],
            cp.driver_skin,
            0.46,
            ghost=state.ghost,
            skinned=True,
            bones=state.bones,
            collar_y=0.156,
            jacket_color=cp.driver_jacket,
            alert_rim_color=head_rim_col,
            alert_rim_strength=head_rim_str,
        )
        left_rim_col = arm_rim_col if state.active_hand == "left" else (0.0, 0.0, 0.0)
        left_rim_str = arm_rim_str if state.active_hand == "left" else 0.0
        right_rim_col = arm_rim_col if state.active_hand != "left" else (0.0, 0.0, 0.0)
        right_rim_str = arm_rim_str if state.active_hand != "left" else 0.0
        if "arm_left" in self._gpu_meshes:
            draw(
                self._gpu_meshes["arm_left"], cp.driver_jacket, 0.78,
                ghost=state.ghost, skinned=True, bones=state.arm_bones_left,
                alert_rim_color=left_rim_col, alert_rim_strength=left_rim_str,
            )
        if "arm_right" in self._gpu_meshes:
            draw(
                self._gpu_meshes["arm_right"], cp.driver_jacket, 0.78,
                ghost=state.ghost, skinned=True, bones=state.arm_bones_right,
                alert_rim_color=right_rim_col, alert_rim_strength=right_rim_str,
            )
        if "hand_left" in self._gpu_meshes:
            draw(
                self._gpu_meshes["hand_left"], cp.driver_skin, 0.48,
                model=state.hand_left_mat, ghost=state.ghost,
                alert_rim_color=left_rim_col, alert_rim_strength=left_rim_str,
            )
        if "hand_right" in self._gpu_meshes:
            draw(
                self._gpu_meshes["hand_right"], cp.driver_skin, 0.48,
                model=state.hand_right_mat, ghost=state.ghost,
                alert_rim_color=right_rim_col, alert_rim_strength=right_rim_str,
            )
        if state.hand_prop in ("phone_call", "phone_use") and "hand_phone" in self._gpu_meshes:
            draw(
                self._gpu_meshes["hand_phone"],
                (0.20, 0.24, 0.30),
                0.22,
                metallic=0.35,
                clearcoat=0.55,
                model=state.prop_mat,
                ghost=state.ghost,
                alert_rim_color=arm_rim_col,
                alert_rim_strength=arm_rim_str * 1.1,
            )
        elif state.hand_prop == "cup":
            if "prop_cup" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_cup"],
                    (0.32, 0.52, 0.60),
                    0.30,
                    metallic=0.14,
                    clearcoat=0.35,
                    model=state.prop_mat,
                    ghost=state.ghost,
                    alert_rim_color=arm_rim_col,
                    alert_rim_strength=arm_rim_str * 1.0,
                )
            if "prop_cup_cap" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_cup_cap"],
                    (0.16, 0.19, 0.23),
                    0.46,
                    model=state.prop_mat,
                    ghost=state.ghost,
                )
        elif state.hand_prop == "cigarette":
            if "prop_cigarette_filter" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_cigarette_filter"],
                    (0.76, 0.52, 0.28),
                    0.72,
                    model=state.prop_mat,
                    ghost=state.ghost,
                )
            if "prop_cigarette_body" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_cigarette_body"],
                    (0.92, 0.92, 0.90),
                    0.78,
                    model=state.prop_mat,
                    ghost=state.ghost,
                )
            if "prop_cigarette_tip" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_cigarette_tip"],
                    (0.96, 0.30, 0.10),
                    0.40,
                    emission=0.82 * (0.75 + 0.25 * pulse),
                    model=state.prop_mat,
                    ghost=state.ghost,
                )
        elif state.hand_prop == "food":
            if "prop_food" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_food"],
                    (0.79, 0.61, 0.38),
                    0.72,
                    model=state.prop_mat,
                    ghost=state.ghost,
                    alert_rim_color=arm_rim_col,
                    alert_rim_strength=arm_rim_str * 0.8,
                )
            if "prop_food_filling" in self._gpu_meshes:
                draw(
                    self._gpu_meshes["prop_food_filling"],
                    (0.46, 0.25, 0.17),
                    0.68,
                    model=state.prop_mat,
                    ghost=state.ghost,
                )

        # 极简眉弓与眼口微状态：正常状态下眼睛为克制深色细缝（不发霓虹光），仅异常闭眼时柔和点亮。
        brow_col = (0.48, 0.52, 0.57) if not cp.dark else (0.36, 0.41, 0.48)
        draw(self._gpu_meshes["visor"], brow_col, 0.52, model=head, ghost=state.ghost)
        eye_h = max(0.085 + 0.14 * state.eye_alert, state.eye_open)
        eye_mat = head @ _trs_matrix((0.0, EYE_Y, 0.0), scale=(1.0, eye_h, 1.0))
        eye_col = (
            (1.0 - state.eye_alert) * np.array(cp.eye_normal)
            + state.eye_alert * np.array(cp.danger)
        )
        eye_emit = float(0.86 * state.eye_alert)
        for name in ("eye_left", "eye_right"):
            draw(
                self._gpu_meshes[name], eye_col, 0.34,
                model=eye_mat, emission=eye_emit, ghost=state.ghost,
            )
        mouth_col = (0.38, 0.42, 0.47) if not cp.dark else (0.26, 0.30, 0.36)
        mouth_mat = head @ _trs_matrix((0.0, MOUTH_Y, 0.0), scale=(1.0, max(0.075, state.mouth_open), 1.0))
        draw(self._gpu_meshes["mouth"], mouth_col, 0.62, model=mouth_mat, ghost=state.ghost)

        # 4. 透明玻璃件与当前视线聚焦区高亮。
        gl.glEnable(GL_BLEND)
        gl.glDepthMask(False)
        if use_porsche:
            for item in self._car_meshes:
                m = item.submesh.material
                if not m.transparent:
                    continue
                alpha = m.alpha * (0.65 if not cp.dark else 0.92)
                draw(item, cp.car_glass, m.roughness, alpha=alpha, clearcoat=0.45)

        data_col = _tone_rgb(cp, state.tone)
        active = None if state.outside_mirror else state.zone
        glass = [gpu for gpu in self._gpu_meshes.values() if gpu.mesh.group == "glass"]
        for gpu in glass:
            panel = gpu.mesh
            if panel.name == active and state.gaze_alpha > 0.01:
                opacity = 0.055 if panel.name == "road_ahead" else 0.18
                draw(gpu, data_col, 0.25, alpha=opacity * state.gaze_alpha, emission=0.72)
            elif not use_porsche and panel.name not in ("lap_phone_zone", "passenger_side"):
                draw(gpu, cp.car_glass, 0.18, alpha=0.10)
        solid.release()

        if use_shadow:
            gl.glBindTexture(GL_TEXTURE_2D, 0)

        # 仅绘制当前激活区域的 1px 清晰轮廓线（移除地面杂乱同心网格线）。
        for gpu in glass:
            mesh = gpu.mesh
            if mesh.name == active and state.gaze_alpha > 0.01:
                self._draw_lines(mesh.name, identity, vp_qt, data_col, 0.72 * state.gaze_alpha)
            elif not use_porsche and mesh.name not in ("lap_phone_zone", "passenger_side"):
                self._draw_lines(mesh.name, identity, vp_qt, cp.car_trim, 0.22)
        if "wall" in cues:
            self._draw_lines("wall", identity, vp_qt, cp.danger, 0.85 * pulse, 1.15)

        # 5. 半透明视线锥与 Fluent 同心圆落点准星（浅色模式用标准混合避免发白，深色全屏用加色微光）。
        if cp.dark:
            gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE, GL_ZERO, GL_ONE)
        else:
            gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)
        if state.gaze_alpha > 0.02:
            self._draw_gaze_beam_and_reticle(state, vp_qt, eye_vec, cp, data_col)

        gl.glDepthMask(True)
        gl.glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)

    def _draw_gaze_beam_and_reticle(
        self,
        state: CockpitState,
        vp_qt: QMatrix4x4,
        eye_vec: QVector3D,
        cp: CockpitPalette,
        col: tuple[float, float, float],
    ) -> None:
        gl = self._gl
        beam_gpu = self._gpu_meshes.get("beam")
        disc_gpu = self._gpu_meshes.get("disc")
        if beam_gpu is None or disc_gpu is None:
            return
        origin = np.asarray(state.origin, dtype=float)
        hit = np.asarray(state.hit_point, dtype=float)
        vec = hit - origin
        if float(np.linalg.norm(vec)) < 1e-4:
            return
        axis = _basis_from_normal(vec)
        alpha = float(np.clip(state.gaze_alpha, 0.0, 1.0))

        prog = self._programs["beam"]
        prog.bind()
        prog.setUniformValue("uOrigin", QVector3D(*origin))
        prog.setUniformValue("uHit", QVector3D(*hit))
        prog.setUniformValue("uRight", QVector3D(*axis[:, 0]))
        prog.setUniformValue("uUp", QVector3D(*axis[:, 1]))
        prog.setUniformValue("uViewProj", vp_qt)
        prog.setUniformValue("uCameraPos", eye_vec)
        prog.setUniformValue("uColor", QVector3D(*col))
        prog.setUniformValue("uTime", float(state.time_sec))
        beam_gpu.vao.bind()
        beam_gpu.tri_ebo.bind()
        layers = (
            ((0.005, 0.015, 0.16), (0.0018, 0.0038, 0.62))
            if cp.dark
            else ((0.005, 0.016, 0.22), (0.0018, 0.0038, 0.72))
        )
        for r0, r1, a_mul in layers:
            prog.setUniformValue("uRadiusStart", float(r0))
            prog.setUniformValue("uRadiusEnd", float(r1))
            prog.setUniformValue("uAlpha", float(alpha * a_mul))
            gl.glDrawElements(GL_TRIANGLES, beam_gpu.tri_count, GL_UNSIGNED_INT, None)
        beam_gpu.tri_ebo.release()
        beam_gpu.vao.release()
        prog.release()

        normal = unit(np.asarray(state.hit_normal, dtype=float))
        if normal @ (np.array([eye_vec.x(), eye_vec.y(), eye_vec.z()]) - hit) < 0:
            normal = -normal
        reticle_rot = _basis_from_normal(normal)
        reticle_mat = _trs_matrix(hit + normal * 0.004, reticle_rot, (0.044, 0.044, 0.044))
        self._draw_disc(reticle_mat, vp_qt, col, alpha * 0.94, state.time_sec, mode=0)

    def _draw_lines(
        self,
        name: str,
        model: np.ndarray,
        vp_qt: QMatrix4x4,
        color: tuple[float, float, float],
        alpha: float,
        boost: float = 1.0,
    ) -> None:
        gpu = self._gpu_meshes.get(name)
        if gpu is None or gpu.line_ebo is None or gpu.line_count == 0 or alpha <= 0.002:
            return
        prog = self._programs["line"]
        prog.bind()
        prog.setUniformValue("uModel", _mat4_from_numpy(model))
        prog.setUniformValue("uViewProj", vp_qt)
        prog.setUniformValue("uColor", QVector3D(*color))
        prog.setUniformValue("uAlpha", float(alpha))
        prog.setUniformValue("uBoost", float(boost))
        gpu.vao.bind()
        gpu.line_ebo.bind()
        self._gl.glDrawElements(GL_LINES, gpu.line_count, GL_UNSIGNED_INT, None)
        gpu.line_ebo.release()
        gpu.vao.release()
        prog.release()

    def _draw_disc(
        self,
        model: np.ndarray,
        vp_qt: QMatrix4x4,
        color: tuple[float, float, float],
        alpha: float,
        time_sec: float,
        mode: int,
    ) -> None:
        gpu = self._gpu_meshes.get("disc")
        if gpu is None or gpu.tri_ebo is None or alpha <= 0.002:
            return
        prog = self._programs["disc"]
        prog.bind()
        prog.setUniformValue("uModel", _mat4_from_numpy(model))
        prog.setUniformValue("uViewProj", vp_qt)
        prog.setUniformValue("uColor", QVector3D(*color))
        prog.setUniformValue("uAlpha", float(alpha))
        prog.setUniformValue("uTime", float(time_sec))
        prog.setUniformValue("uMode", int(mode))
        gpu.vao.bind()
        gpu.tri_ebo.bind()
        self._gl.glDrawElements(GL_TRIANGLES, gpu.tri_count, GL_UNSIGNED_INT, None)
        gpu.tri_ebo.release()
        gpu.vao.release()
        prog.release()

    # ---- 2D 矢量标注与 Fluent 视口合成 ----

    def _project_3d(self, point: np.ndarray, vp: np.ndarray, w: float, h: float) -> QPointF | None:
        clip = vp @ np.array([float(point[0]), float(point[1]), float(point[2]), 1.0], dtype=np.float32)
        if clip[3] <= 0.08:
            return None
        ndc_x = float(clip[0] / clip[3])
        ndc_y = float(clip[1] / clip[3])
        return QPointF((ndc_x * 0.5 + 0.5) * w, (0.5 - ndc_y * 0.5) * h)

    def _paint_overlays(self, p: QPainter, cp: CockpitPalette, rect: QRectF) -> None:
        state = self.smoother.current
        vp = self._last_vp
        w, h = rect.width(), rect.height()
        if vp is None or w < 40 or h < 40:
            return

        # A. 1.5s 视线落点余晖轨迹（柔和渐隐折线 + 末尾微点）。
        if state.gaze_alpha > 0.15 and len(state.gaze_trail) >= 2:
            col_rgb = _tone_rgb(cp, state.tone)
            pts_2d: list[tuple[QPointF, float]] = []
            for pt3, age in state.gaze_trail:
                qpt = self._project_3d(pt3, vp, w, h)
                if qpt is not None:
                    fade = max(0.0, 1.0 - age / 1.5) ** 1.6
                    pts_2d.append((qpt, fade))
            for i in range(1, len(pts_2d)):
                p0, f0 = pts_2d[i - 1]
                p1, f1 = pts_2d[i]
                seg_a = 0.52 * min(f0, f1) * state.gaze_alpha
                if seg_a < 0.02:
                    continue
                c = QColor.fromRgbF(*col_rgb, seg_a)
                pen = QPen(c, 1.6 + 1.0 * f1)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(p0, p1)

        # B. 3D 空间锚定 Fluent 标注卡片（细引线 + 精炼标签，不遮挡人偶与底部遥测栏）。
        placed_rects: list[QRectF] = []
        bottom_safe = h - 44.0

        def draw_callout(
            anchor_3d: np.ndarray,
            text: str,
            tone: str,
            prefer_left: bool = False,
        ) -> None:
            anchor = self._project_3d(anchor_3d, vp, w, h)
            if anchor is None:
                return
            if not (-20 <= anchor.x() <= w + 20 and -20 <= anchor.y() <= h + 20):
                return
            font = QFont("Microsoft YaHei UI")
            font.setPixelSize(11)
            font.setWeight(QFont.Weight.DemiBold)
            p.setFont(font)
            fm = QFontMetricsF(font)
            tw = fm.horizontalAdvance(text)
            pill_w = tw + 26.0
            pill_h = 24.0

            dx = -28.0 - pill_w if prefer_left else 24.0
            dy = -34.0
            if anchor.x() + dx + pill_w > w - 10.0:
                dx = -24.0 - pill_w
            if anchor.x() + dx < 10.0:
                dx = 24.0
            if anchor.y() + dy < 10.0:
                dy = 18.0
            px = max(10.0, min(w - pill_w - 10.0, anchor.x() + dx))
            py = max(10.0, min(bottom_safe - pill_h, anchor.y() + dy))
            pill = QRectF(px, py, pill_w, pill_h)
            for other in placed_rects:
                if pill.intersects(other.adjusted(-4, -4, 4, 4)):
                    py = max(10.0, other.top() - pill_h - 6.0)
                    if py < 10.0:
                        py = min(bottom_safe - pill_h, other.bottom() + 6.0)
                    pill = QRectF(px, py, pill_w, pill_h)
            placed_rects.append(pill)

            tone_col = QColor.fromRgbF(*_tone_rgb(cp, tone))
            line_col = QColor(tone_col)
            line_col.setAlpha(150 if not cp.dark else 185)
            # 连接锚点到胶囊边缘的细引线。
            attach_x = pill.left() if pill.center().x() >= anchor.x() else pill.right()
            attach = QPointF(attach_x, pill.center().y())
            p.setPen(QPen(line_col, 1.15))
            p.drawLine(anchor, attach)

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(tone_col)
            p.drawEllipse(anchor, 2.8, 2.8)

            # Fluent 磨砂卡片胶囊。
            fill = QColor(cp.callout_fill)
            border = QColor(tone_col)
            border.setAlpha(95 if tone in ("warning", "danger") else 58)
            p.setBrush(fill)
            p.setPen(QPen(border, 1.0))
            p.drawRoundedRect(pill, 12.0, 12.0)

            dot_c = QPointF(pill.left() + 10.5, pill.center().y())
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(tone_col)
            p.drawEllipse(dot_c, 3.0, 3.0)

            p.setPen(QColor(cp.callout_text))
            text_rect = pill.adjusted(18.0, 0.0, -8.0, 0.0)
            p.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

        if state.ghost < 0.5:
            # 1) 偏离正前方的注视分区或超限告警时，在 3D 落点旁锚定分区名称与停留时长。
            if (
                state.gaze_alpha > 0.35
                and state.zone
                and (state.zone != "road_ahead" or state.tone == "warning" or state.outside_mirror)
            ):
                caption = state.zone_caption
                if state.zone_dwell_sec >= 0.3:
                    caption = f"{caption} · {state.zone_dwell_sec:.1f} s"
                draw_callout(state.hit_point, caption, state.tone, prefer_left=False)

            # 2) 空间危险行为告警，直接锚定至对应 3D 身体部位。
            if state.spatial_alerts:
                primary = state.spatial_alerts[0]
                label = LABELS.get(primary.label, primary.label)
                head_rot = state.bones[2, :3, :3]
                head_pos = head_rot @ HEAD_REF + state.bones[2, :3, 3]
                side_sign = -1.0 if (self._driver_side == "right" or self.smoother.visual_mirror) else 1.0
                spec = GESTURE_SPECS.get(primary.label)
                active_wrist = state.wrist_left if state.active_hand == "left" else state.wrist_right
                if spec is not None and spec.callout_anchor == "hand" and state.active_behavior == primary.label:
                    base_pt = state.prop_mat[:3, 3] if state.hand_prop else active_wrist
                    anchor = base_pt + np.array([0.0, 0.04, 0.0])
                elif primary.cue in ("ear", "phone"):
                    anchor = active_wrist + np.array([0.0, 0.04, 0.0])
                elif primary.cue == "mouth":
                    anchor = head_pos + head_rot @ np.array([0.0, MOUTH_Y - HEAD_REF[1], 0.11])
                elif primary.cue == "visor":
                    anchor = head_pos + head_rot @ np.array([0.0, 0.06, 0.08])
                else:
                    anchor = np.array([0.345 * side_sign, 0.22, 0.06])
                draw_callout(anchor, label, primary.tone, prefer_left=True)

    def _viewport_border_color(self, cp: CockpitPalette) -> QColor:
        if self._border_tone == "danger":
            return QColor("#96c72a39" if not cp.dark else "#a8ff5c6c")
        if self._border_tone == "warning":
            return QColor("#78db870f" if not cp.dark else "#90ffb84d")
        return QColor(cp.viewport_border)

    def paintEvent(self, event) -> None:
        if self._dirty_gl:
            self._render_offscreen()
        if not self.gl_ready or self._frame_image is None or self._frame_image.isNull():
            self._paint_fallback_2d()
            return
        cp = cockpit_palette(dark=self._dark_mode)
        with QPainter(self) as p:
            p.setRenderHints(
                QPainter.RenderHint.Antialiasing
                | QPainter.RenderHint.SmoothPixmapTransform
                | QPainter.RenderHint.TextAntialiasing
            )
            rect = QRectF(self.rect())
            if self.radius > 0:
                clip = QPainterPath()
                clip.addRoundedRect(rect, self.radius, self.radius)
                p.setClipPath(clip)
            p.save()
            p.translate(0.0, rect.height())
            p.scale(1.0, -1.0)
            p.drawImage(rect, self._frame_image)
            p.restore()
            self._paint_overlays(p, cp, rect)
            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            pen_w = 1.5 if self._border_tone in ("warning", "danger") else 1.0
            p.setPen(QPen(self._viewport_border_color(cp), pen_w))
            if self.radius > 0:
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), self.radius, self.radius)
            else:
                p.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))

    # ---- OpenGL 不可用时保留浅色/深色影棚 2D 透视回退 ----

    def _paint_fallback_2d(self) -> None:
        state = self.smoother.current
        cp = cockpit_palette(dark=self._dark_mode)
        w, h = max(1, self.width()), max(1, self.height())
        vp, _ = self.camera.view_projection(w, h)
        self._last_vp = vp

        def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            arr = np.asarray(pts, dtype=np.float32)
            hom = np.concatenate((arr, np.ones((len(arr), 1), dtype=np.float32)), axis=1)
            clip = hom @ vp.T
            valid = clip[:, 3] > 0.08
            ndc = clip[:, :3] / np.maximum(clip[:, 3:4], 1e-4)
            sx = (ndc[:, 0] * 0.5 + 0.5) * w
            sy = (0.5 - ndc[:, 1] * 0.5) * h
            return np.column_stack((sx, sy)), valid

        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(self.rect())
            if self.radius > 0:
                clip = QPainterPath()
                clip.addRoundedRect(rect, self.radius, self.radius)
                p.setClipPath(clip)
            bg = QRadialGradient(QPointF(w * 0.50, h * 0.44), max(w, h) * 0.72)
            bg.setColorAt(0.0, QColor.fromRgbF(*cp.bg_center))
            bg.setColorAt(1.0, QColor.fromRgbF(*cp.bg_edge))
            p.fillRect(self.rect(), bg)

            active_zone = None if state.outside_mirror else state.zone
            data_col = _tone_rgb(cp, state.tone)
            for mesh in build_geometry(self._driver_side, self.smoother.visual_mirror):
                if mesh.group != "glass":
                    continue
                if mesh.name == active_zone and state.gaze_alpha > 0.05:
                    color = QColor.fromRgbF(*data_col, 0.90)
                else:
                    color = QColor.fromRgbF(*cp.car_trim, 0.35)
                pts, valid = project(mesh.vertices)
                segs = mesh.lines.reshape(-1, 2)
                p.setPen(QPen(color, 1.25))
                for i0, i1 in segs:
                    if valid[i0] and valid[i1]:
                        p.drawLine(QPointF(pts[i0, 0], pts[i0, 1]), QPointF(pts[i1, 0], pts[i1, 1]))

            if state.gaze_alpha > 0.05:
                pts, valid = project(np.vstack((state.origin, state.hit_point)))
                if valid.all():
                    col = QColor.fromRgbF(*data_col, float(state.gaze_alpha))
                    p.setPen(QPen(col, 2.2))
                    p.drawLine(QPointF(pts[0, 0], pts[0, 1]), QPointF(pts[1, 0], pts[1, 1]))
                    p.setBrush(col)
                    p.drawEllipse(QPointF(pts[1, 0], pts[1, 1]), 5.0, 5.0)
            self._paint_overlays(p, cp, rect)
            p.setClipping(False)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(self._viewport_border_color(cp), 1.0))
            if self.radius > 0:
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), self.radius, self.radius)
            else:
                p.drawRect(rect.adjusted(0.5, 0.5, -0.5, -0.5))
