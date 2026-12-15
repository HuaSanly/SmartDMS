"""Smart-DMS 主流程调度与单帧处理管线模板。"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from inspect import Parameter, signature
from typing import Any

from perception.head_tracker import HeadTracker
from utils import get_logger, get_module_config, is_module_enabled, load_params

__all__ = ["SmartDMSPipeline"]

logger = get_logger(__name__)


def _is_face_detected(head: Any) -> bool:
    """兼容 dict 或自定义对象的检测状态判断。"""
    if head is None:
        return False
    if isinstance(head, Mapping):
        return bool(head.get("detected", True))
    return bool(getattr(head, "detected", True))


def _get_event_level(event: Any, default: Any) -> Any:
    """兼容 dict 或自定义对象的事件等级读取。"""
    if isinstance(event, Mapping):
        return event.get("level", default)
    return getattr(event, "level", default)


def _call_tracker(run: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """只向旧版或自定义追踪器传入其签名支持的参数。"""
    handler = getattr(run, "side_effect", None)
    try:
        parameters = signature(handler if callable(handler) else run).parameters
    except (TypeError, ValueError):
        return run(*args, **kwargs)
    if not any(parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values()):
        kwargs = {name: value for name, value in kwargs.items()
                  if name in parameters and parameters[name].kind in (
                      Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY,
                  )}
    return run(*args, **kwargs)


class SmartDMSPipeline:
    """Smart-DMS 单帧处理管线模板。

    根据 ``configs/params.yaml`` 中的 ``enabled`` 决定是否执行对应步骤，
    开启则执行，关闭则跳过。
    """

    def __init__(self, params: Mapping[str, Any] | None = None, *, intrinsics: Any = None) -> None:
        self.params: dict[str, Any] = dict(load_params() if params is None else params)

        self.head_tracker: Any = None
        self.eye_tracker: Any = None
        self.behavior_tracker: Any = None
        self.identity: Any = None
        self.decision: Any = None
        self.interaction: Any = None
        self.storage: Any = None
        self._last_occlusion_hint: dict[str, bool] | None = None

        if is_module_enabled("head_tracker", self.params):
            try:
                self.head_tracker = HeadTracker(
                    self._driver_module_config("head_tracker"), intrinsics=intrinsics
                )
            except FileNotFoundError as error:
                logger.warning("头部追踪未启动：%s。其余管线继续运行", error)
        if is_module_enabled("eye_tracker", self.params):
            from perception.eye_tracker import EyeTracker

            eye_config = get_module_config("eye_tracker", self.params)
            orientation = get_module_config("behavior_tracker", self.params).get("head_orientation") or {}
            gaze_gating = dict(eye_config.get("gaze_gating") or {})
            for key, value in (("yaw_sign", "yaw_sign"), ("pitch_base", "head_pitch_base"),
                               ("yaw_base", "head_yaw_base"), ("pitch_sign", "head_pitch_sign")):
                if key in orientation:
                    gaze_gating.setdefault(value, orientation[key])
            eye_config["gaze_gating"] = gaze_gating
            try:
                self.eye_tracker = EyeTracker(eye_config)
            except FileNotFoundError as error:
                logger.warning("视线推理未启动：%s。继续计算眼部开合指标", error)
                self.eye_tracker = EyeTracker({**eye_config, "gaze_enabled": False})
        if is_module_enabled("behavior_tracker", self.params):
            from perception.behavior_tracker import BehaviorTracker

            try:
                behavior_config = self._driver_module_config("behavior_tracker")
                gaze_gating = get_module_config("eye_tracker", self.params).get("gaze_gating") or {}
                if "yaw_sign" in gaze_gating:
                    orientation = dict(behavior_config.get("head_orientation") or {})
                    orientation["yaw_sign"] = gaze_gating["yaw_sign"]
                    behavior_config["head_orientation"] = orientation
                self.behavior_tracker = BehaviorTracker(behavior_config)
            except FileNotFoundError as error:
                logger.warning("危险行为检测未启动：缺少 %s", error)
        if is_module_enabled("identity", self.params):
            # TODO: 在此导入并初始化 identity
            pass
        if is_module_enabled("decision", self.params):
            # TODO: 在此导入并初始化 decision
            pass
        if is_module_enabled("interaction", self.params):
            # TODO: 在此导入并初始化 interaction
            pass
        if is_module_enabled("storage", self.params):
            # TODO: 在此导入并初始化 storage
            pass

        self.phase: str = "no_driver"
        self.profile: Any = None
        self._identified: bool = False

    def _driver_module_config(self, module_name: str) -> dict[str, Any]:
        config = get_module_config(module_name, self.params)
        if "driver_roi" in self.params:
            config.setdefault("driver_roi", self.params["driver_roi"])
        return config

    def _run_step(
        self,
        name: str,
        latency_ms: dict[str, float],
        func: Callable[[], Any],
    ) -> Any:
        """执行单个步骤并记录耗时，异常时打印 ERROR 日志并继续执行。"""
        start = time.perf_counter()
        try:
            return func()
        except Exception:
            logger.exception("[%s] 执行出错，已跳过本帧该步骤", name)
            return None
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latency_ms[name] = round(latency_ms.get(name, 0.0) + elapsed_ms, 3)

    def process_frame(
        self,
        frame: Any,
        frame_id: int,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        """按配置顺序处理单帧图像，返回汇总结果字典。"""
        frame_ts = time.time() if timestamp is None else timestamp
        total_start = time.perf_counter()

        state: dict[str, Any] = {
            "frame_id": frame_id,
            "timestamp": frame_ts,
            "phase": self.phase,
            "profile": self.profile,
            "head": None,
            "eye_gaze": None,
            "behaviors": [],
            "behavior_observation": {"state": "unavailable"},
            "risk_level": 0,
            "active_events": [],
            "latency_ms": {},
        }

        # 1. 头部 6D 位姿与 ROI
        if is_module_enabled("head_tracker", self.params) and self.head_tracker is not None:
            state["head"] = self._run_step(
                "head_tracker",
                state["latency_ms"],
                lambda: self.head_tracker.run(frame, timestamp_ms=int(frame_ts * 1000)),
            )

        # 2. 会话状态与身份识别
        if self.head_tracker is not None:
            if not _is_face_detected(state["head"]):
                if self.phase != "no_driver":
                    self._reset_identity()
            else:
                if (
                    not self._identified
                    and is_module_enabled("identity", self.params)
                    and self.identity is not None
                ):
                    self.phase = "identifying"
                    head = state["head"]
                    face_bbox = head.get("face_bbox") if isinstance(head, Mapping) else None
                    driver_frame = frame
                    if face_bbox is not None:
                        x1, y1, x2, y2 = face_bbox
                        driver_frame = frame[y1:y2, x1:x2]
                    profile = self._run_step(
                        "identity",
                        state["latency_ms"],
                        lambda: self.identity.identify(driver_frame),
                    )
                    if profile is not None:
                        self.profile = profile
                        self._identified = True
                self.phase = "monitoring"

        state["phase"] = self.phase
        state["profile"] = self.profile

        # 3. 眼部状态、视线与疲劳
        if self.eye_tracker is not None:
            if not is_module_enabled("eye_tracker", self.params):
                self._reset_eye_tracker()
            elif _is_face_detected(state["head"]):
                state["eye_gaze"] = self._run_step(
                    "eye_tracker",
                    state["latency_ms"],
                    lambda: _call_tracker(
                        self.eye_tracker.run, frame, state["head"], state["profile"], timestamp=frame_ts,
                        occlusion_hint=self._last_occlusion_hint,
                    ),
                )

        # 4. 危险行为检测
        self._last_occlusion_hint = None
        if (
            is_module_enabled("behavior_tracker", self.params)
            and self.behavior_tracker is not None
        ):
            behaviors = self._run_step(
                "behavior_tracker",
                state["latency_ms"],
                lambda: _call_tracker(
                    self.behavior_tracker.run, frame, state["head"], timestamp=frame_ts,
                    frame_id=frame_id, eye_gaze=state["eye_gaze"], profile=state["profile"],
                ),
            )
            observation = getattr(self.behavior_tracker, "last_observation", None)
            if isinstance(observation, Mapping):
                state["behavior_observation"] = dict(observation)
            if behaviors is not None:
                state["behaviors"] = behaviors
                hint = state["behavior_observation"].get("occlusion_hint")
                if _is_face_detected(state["head"]) and isinstance(hint, Mapping):
                    self._last_occlusion_hint = dict(hint)
                    apply_occlusion = getattr(type(self.eye_tracker), "apply_occlusion", None)
                    face = state["behavior_observation"].get("face_actions") or {}
                    tilted_drinking = face.get("tilted_drinking", False)
                    if (callable(apply_occlusion) and isinstance(state["eye_gaze"], dict)
                            and (tilted_drinking or any(hint.values()))):
                        self._run_step(
                            "eye_tracker", state["latency_ms"],
                            lambda: apply_occlusion(self.eye_tracker, state["eye_gaze"], frame_ts, hint,
                                                    eyes_unreliable=tilted_drinking),
                        )

        # 5. 风险决策（预留）
        if is_module_enabled("decision", self.params) and self.decision is not None:
            result = self._run_step(
                "decision",
                state["latency_ms"],
                lambda: self.decision.evaluate(state),
            )
            if isinstance(result, tuple) and len(result) == 2:
                state["risk_level"], state["active_events"] = result
            elif isinstance(result, Mapping):
                state["risk_level"] = result.get("risk_level", 0)
                state["active_events"] = result.get("active_events", [])

        # 6. 语音交互与日志保存
        events = state["active_events"] or []
        if events:
            if (
                is_module_enabled("interaction", self.params)
                and self.interaction is not None
            ):
                for event in events:
                    level = _get_event_level(event, state["risk_level"])
                    self._run_step(
                        "interaction",
                        state["latency_ms"],
                        lambda ev=event, lv=level: self.interaction.notify(
                            state["profile"], ev, lv
                        ),
                    )
            if is_module_enabled("storage", self.params) and self.storage is not None:
                for event in events:
                    self._run_step(
                        "storage",
                        state["latency_ms"],
                        lambda ev=event: self.storage.save_event(state["profile"], ev),
                    )

        state["latency_ms"]["total"] = round(
            (time.perf_counter() - total_start) * 1000.0, 3
        )
        return state

    def _reset_eye_tracker(self) -> None:
        reset = getattr(self.eye_tracker, "reset", None)
        if callable(reset):
            reset()

    def reset(self) -> None:
        """重置当前驾驶员会话状态。"""
        self._reset_identity()
        reset_head = getattr(self.head_tracker, "reset", None)
        if callable(reset_head):
            reset_head()
        if self.behavior_tracker is not None:
            self.behavior_tracker.reset()

    def _reset_identity(self) -> None:
        """人脸暂时不可见时，保留基于人体姿态的驾驶员锁定。"""
        self.phase = "no_driver"
        self.profile = None
        self._identified = False
        self._last_occlusion_hint = None
        self._reset_eye_tracker()

    def close(self) -> None:
        """释放已初始化对象的资源。"""
        for obj in (
            self.head_tracker,
            self.eye_tracker,
            self.behavior_tracker,
            self.identity,
            self.decision,
            self.interaction,
            self.storage,
        ):
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.exception("释放资源失败")

    def __enter__(self) -> SmartDMSPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
