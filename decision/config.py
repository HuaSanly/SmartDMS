"""疲劳检测实验参数，时间单位为秒，角度单位为度。"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real

# 指标名和统计周期是一一对应的，改变周期时须同步更新接口。
SHORT = 10
MINUTE = 60
BEHAVIOR = 180
HISTORY = 300
EPS = 1e-6  # 容纳 Unix 时间戳相减的浮点误差


@dataclass(frozen=True)
class FatigueConfig:
    max_gap_sec: float = 0.35
    hold_sec: float = 2.0
    min_valid_sec: float = 5.0
    perclos_min_sec: float = 30.0
    min_coverage: float = 0.80
    max_abs_yaw_deg: float = 33.0
    max_abs_pitch_deg: float = 35.0
    pitch_base: float = 0.0
    pitch_sign: int = 1
    down_enter_deg: float = 22.0
    down_exit_deg: float = 15.0
    down_min_sec: float = 0.65
    nod_return_sec: float = 3.0

    # 闭眼五档依次对应长闭眼占比、异常计数和三级直接判定。
    closure_sec: tuple = (0.45, 0.70, 1.0, 1.5, 2.0)
    closure_points: tuple = (5, 12, 20, 30, 40)
    perclos_ratios: tuple = (0.10, 0.15, 0.20, 0.25, 0.30)
    perclos_points: tuple = (5, 12, 20, 28, 35)
    perclos_hold_sec: tuple = (10, 15)
    long_closure_points: tuple = (3, 6, 9, 12, 15)
    yawn_points: tuple = (3, 6, 10, 15)
    rubbing_points: tuple = (1, 3, 5)
    nod_points: tuple = (8, 15, 20)
    blink_deviation: tuple = (0.30, 0.50)
    blink_points: tuple = (2, 5)
    blink_hold_sec: float = 30.0
    blink_rate_base: float | None = None
    group_caps: tuple = (60, 20, 20)

    repeat_count: int = 3
    paired_count: int = 2
    frequent_yawns: int = 3
    frequent_nods: int = 3
    enter_scores: tuple = (20, 40, 60)
    enter_sec: tuple = (5, 3, 2)
    exit_scores: tuple = (15, 30, 45)
    exit_sec: tuple = (60, 45, 30)

    def __post_init__(self) -> None:
        def number(x):
            return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)

        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if isinstance(field.default, tuple):
                if (not isinstance(value, (tuple, list)) or len(value) != len(field.default)
                        or not all(number(v) and v >= 0 for v in value)):
                    raise ValueError(f"fatigue.{name} 需要 {len(field.default)} 个非负有限数值")
                object.__setattr__(self, name, tuple(value))
            elif name == "blink_rate_base" and value is None:
                continue
            elif not number(value) or (name not in ("pitch_base", "pitch_sign") and value <= 0):
                raise ValueError(f"fatigue.{name} 参数无效")
            elif isinstance(field.default, int) and not isinstance(value, int):
                raise ValueError(f"fatigue.{name} 必须为整数")

        for name in ("closure_sec", "perclos_ratios", "blink_deviation", "enter_scores", "exit_scores"):
            values = getattr(self, name)
            if values[0] <= 0 or any(a >= b for a, b in zip(values, values[1:])):
                raise ValueError(f"fatigue.{name} 必须为严格递增的正数")
        if not (self.min_valid_sec <= self.perclos_min_sec <= MINUTE and self.min_coverage <= 1
                and self.perclos_ratios[-1] <= 1 and self.pitch_sign in (-1, 1)
                and self.down_exit_deg < self.down_enter_deg and self.down_min_sec < self.nod_return_sec
                and self.closure_sec[-1] <= SHORT and self.enter_scores[-1] <= 100
                and sum(self.group_caps) == 100
                and all(a < b for a, b in zip(self.exit_scores, self.enter_scores))):
            raise ValueError("fatigue 观测窗口、角度、分组上限或升降级阈值无效")
