"""Smart-DMS 全组共享的数据契约，由项目架构师维护。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

__all__ = [
    "ROI_KEYS",
    "SystemPhase",
    "RiskLevel",
    "GazeZone",
    "BehaviorLabel",
    "BBox",
    "EulerAngles",
    "HeadPoseData",
    "EyeGazeData",
    "BehaviorItem",
    "DriverProfile",
    "AlertEvent",
    "DriverFrameState",
]

# 左右眼以驾驶员自身视角命名。
ROI_KEYS = ("left_eye", "right_eye", "mouth", "upper_body")


class SystemPhase(str, Enum):
    """驾驶员会话阶段，依次表示无人、识别、校准和监测。"""

    NO_DRIVER = "no_driver"
    IDENTIFYING = "identifying"
    CALIBRATING = "calibrating"
    MONITORING = "monitoring"


class RiskLevel(IntEnum):
    """由低到高的风险等级，分别为正常、一级预警和二级干预。"""

    NORMAL = 0
    WARNING_L1 = 1
    CRITICAL_L2 = 2


class GazeZone(str, Enum):
    """座舱视线落点，UNKNOWN 表示暂时无法判定。"""

    FRONT = "front"
    DASHBOARD = "dashboard"
    CENTER_CONSOLE = "center_console"
    LEFT_MIRROR = "left_mirror"
    RIGHT_MIRROR = "right_mirror"
    REARVIEW_MIRROR = "rearview_mirror"
    UNKNOWN = "unknown"


class BehaviorLabel(str, Enum):
    """统一危险行为标签，供训练类别映射、推理和日志共用。"""

    SMOKING = "smoking"
    PHONE_CALL = "phone_call"
    DRINKING = "drinking"
    ONE_HAND_DRIVING = "one_hand_driving"
    UNKNOWN = "unknown"


@dataclass
class BBox:
    """原图轴对齐像素框，左上角包含，右下角排除。"""

    x1: int  # 左边界
    y1: int  # 上边界
    x2: int  # 右边界，可等于帧宽
    y2: int  # 下边界，可等于帧高

    @property
    def width(self) -> int:
        """非负宽度，单位为像素。"""
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        """非负高度，单位为像素。"""
        return max(0, self.y2 - self.y1)

    @property
    def center(self) -> Tuple[float, float]:
        """两边界的几何中点，保留半像素精度。"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def is_valid(self) -> bool:
        """宽高都为正时有效，图像边界由调用方通过 clip 处理。"""
        return self.width > 0 and self.height > 0

    def as_tuple(self) -> Tuple[int, int, int, int]:
        """按左、上、右、下顺序返回边界。"""
        return (self.x1, self.y1, self.x2, self.y2)

    def clip(self, frame_width: int, frame_height: int) -> BBox:
        """逐轴限制到画面边界并返回新框，允许零尺寸，负尺寸抛出 ValueError。"""
        if frame_width < 0 or frame_height < 0:
            raise ValueError("帧宽和帧高必须为非负整数")
        return BBox(
            x1=max(0, min(self.x1, frame_width)),
            y1=max(0, min(self.y1, frame_height)),
            x2=max(0, min(self.x2, frame_width)),
            y2=max(0, min(self.y2, frame_height)),
        )


@dataclass
class EulerAngles:
    """头部欧拉角，单位为度。"""

    pitch: float = 0.0  # 俯仰，绕 X 轴
    yaw: float = 0.0  # 偏航，绕 Y 轴
    roll: float = 0.0  # 横滚，绕 Z 轴

    def as_tuple(self) -> Tuple[float, float, float]:
        """按 pitch、yaw、roll 顺序返回角度。"""
        return (self.pitch, self.yaw, self.roll)


@dataclass
class HeadPoseData:
    """模块 1 的头部几何、关键点与原图 ROI，空数据使用 None。"""

    detected: bool = False  # 当前帧是否检测到驾驶员人脸
    face_bbox: Optional[BBox] = None  # 原图人脸像素框
    # 头部世界系到相机系的旋转和平移，形状均为 (3, 1)，平移单位为毫米。
    rvec: Optional[NDArray[np.float64]] = None
    tvec: Optional[NDArray[np.float64]] = None
    euler_angles: EulerAngles = field(default_factory=EulerAngles)
    # 2D 为原图像素坐标 (478, 2)，3D 为头部世界系毫米坐标 (478, 3)。
    landmarks_2d: Optional[NDArray[np.float32]] = None
    landmarks_3d: Optional[NDArray[np.float32]] = None
    # 原图 BGR 裁剪，形状 (H, W, 3)，按 ROI_KEYS 命名。
    rois: Dict[str, Optional[NDArray[np.uint8]]] = field(
        default_factory=lambda: {name: None for name in ROI_KEYS}
    )
    # 与 rois 逐键对应的原图像素框。
    roi_bboxes: Dict[str, Optional[BBox]] = field(
        default_factory=lambda: {name: None for name in ROI_KEYS}
    )

    def has_roi(self, name: str) -> bool:
        """指定键对应的裁剪已有非空像素时返回 True。"""
        roi = self.rois.get(name)
        return roi is not None and roi.size > 0


@dataclass
class EyeGazeData:
    """模块 2 的眼嘴几何、视线与疲劳融合结果。"""

    ear_left: float = 0.0  # 左眼纵横比
    ear_right: float = 0.0  # 右眼纵横比
    ear_avg: float = 0.0  # 双眼平均纵横比
    mar: float = 0.0  # 嘴部纵横比
    blink_rate: float = 0.0  # 眨眼频率，单位为次/分钟
    perclos: float = 0.0  # 统计窗口内眼闭合时长比例，范围 [0, 1]
    eye_closed_prob: float = 0.0  # 闭眼分类概率，范围 [0, 1]
    yawn_prob: float = 0.0  # 哈欠分类概率，范围 [0, 1]
    gaze_vector_3d: Optional[Tuple[float, float, float]] = None  # 相机系单位方向向量
    gaze_target: GazeZone = GazeZone.UNKNOWN  # 座舱视线落点
    is_fatigued: bool = False  # 疲劳融合判定
    is_distracted: bool = False  # 分心判定


@dataclass
class BehaviorItem:
    """模块 3 输出的一项危险行为。"""

    label: BehaviorLabel  # 标准行为类别
    conf: float  # 置信度，范围 [0, 1]
    bbox: BBox  # 回映到原图的像素框
    duration_sec: float = 0.0  # 当前行为连续成立的时长，单位为秒


@dataclass
class DriverProfile:
    """身份识别或校准后提供的驾驶员参数，默认值适用于访客。"""

    user_id: str = "guest"  # 与持久化记录关联的稳定标识
    name: str = "Guest"  # 展示或播报使用的称呼
    is_registered: bool = False  # 是否有已注册的身份记录
    voice_style: str = "friendly"  # 提醒措辞风格
    ear_base: float = 0.28  # 正视时眼部纵横比基线
    mar_base: float = 0.35  # 自然闭嘴时嘴部纵横比基线
    pitch_base: float = 0.0  # 正视时俯仰角基线，单位为度
    yaw_base: float = 0.0  # 正视时偏航角基线，单位为度
    # 扩展参数，持久化时使用可 JSON 序列化值。
    extra_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AlertEvent:
    """供交互、界面和日志共享的单次预警事件。"""

    event_type: str  # 稳定的事件类型标识
    level: RiskLevel  # 事件触发时的风险等级
    message: str  # 面向驾驶员的提示文字
    timestamp: float  # 事件发生时间，Unix 秒
    # 触发时的指标快照，持久化时使用可 JSON 序列化值。
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DriverFrameState:
    """主流程汇总的单帧状态，供决策、交互与调试视图消费。"""

    frame_id: int  # 当前视频流内递增的帧编号
    timestamp: float  # 采集时间，Unix 秒
    phase: SystemPhase = SystemPhase.NO_DRIVER  # 当前会话阶段
    profile: DriverProfile = field(default_factory=DriverProfile)  # 当前驾驶员身份与基线
    head: HeadPoseData = field(default_factory=HeadPoseData)  # 当前帧的头部结果
    eye_gaze: Optional[EyeGazeData] = None  # 未运行或缺少有效输入时为 None
    behaviors: List[BehaviorItem] = field(default_factory=list)  # 当前帧适用的行为结果
    risk_level: RiskLevel = RiskLevel.NORMAL  # 当前汇总风险等级
    active_events: List[AlertEvent] = field(default_factory=list)  # 当前有效的预警事件
    latency_ms: Dict[str, float] = field(default_factory=dict)  # 各环节耗时，单位为毫秒
