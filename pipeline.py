"""Smart-DMS 主流程调度与单帧处理管线模板。"""

from __future__ import annotations

import math
import sqlite3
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


def _driver_id(profile: Any) -> str | None:
    return profile.get("user_id") if isinstance(profile, Mapping) else getattr(profile, "user_id", None)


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

    def __init__(self, params: Mapping[str, Any] | None = None, *, intrinsics: Any = None,
                 driver_session=None, voice_manager=None, vehicle=None) -> None:
        self.params: dict[str, Any] = dict(load_params() if params is None else params)

        identity_config = get_module_config("identity", self.params)
        self.lock_lost_timeout_sec = float(identity_config.get("lock_lost_timeout_sec", 5.0))
        if not math.isfinite(self.lock_lost_timeout_sec) or self.lock_lost_timeout_sec < 0:
            raise ValueError("identity.lock_lost_timeout_sec 必须为有限非负数")
        self.rematch_interval_frames = int(identity_config.get("rematch_interval_frames", 15))
        if self.rematch_interval_frames < 0:
            raise ValueError("identity.rematch_interval_frames 必须为非负整数")

        self.head_tracker: Any = None
        self.eye_tracker: Any = None
        self.behavior_tracker: Any = None
        self.identity: Any = None
        self._managed_identity: Any = None
        self.identity_gate = None
        self.fatigue_detector: Any = None
        self.decision: Any = None
        self.interaction: Any = voice_manager
        self.driver_session = driver_session
        self.driver_dialogue = None
        self._owns_driver_session = False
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
        if self.driver_session is None:
            self._configure_driver_services()
        if self.driver_session is not None and vehicle is not None:
            self.driver_session.vehicle = vehicle
        if is_module_enabled("decision", self.params):
            from decision import FatigueDetector, RiskDecision

            decision_config = get_module_config("decision", self.params)
            self.fatigue_detector = FatigueDetector(decision_config.get("fatigue"))
            risk_config = get_module_config("risk", decision_config)
            if is_module_enabled("risk", decision_config):
                self.decision = RiskDecision(risk_config)
        if self.interaction is None and is_module_enabled("interaction", self.params):
            from interaction import VoiceManager

            try:
                self.interaction = VoiceManager(get_module_config("interaction", self.params))
            except (OSError, ValueError) as error:
                logger.warning("语音管理未启动，继续风险检测：%s", error)
        self.phase: str = "no_driver"
        self.profile: Any = None
        self._last_driver_id: str | None = None
        self.driver_lock_state = "unlocked"
        self.last_seen_ts: float | None = None
        self.last_match_ts: float | None = None
        self._locked_frames: int = 0
        self._locked_track_id: Any = None

    def _configure_driver_services(self):
        if is_module_enabled("storage", self.params):
            from personalization.yf_session import YfDriverSession

            self.driver_session = YfDriverSession.from_config(self.params)
            self._owns_driver_session = self.driver_session is not None
        elif is_module_enabled("identity", self.params):
            from identity import FaceEncoder, IdentityService, SQLiteIdentityRepository

            from identity.paths import DriverPaths
            from identity.temporal import IdentityGate

            paths = DriverPaths.from_config(self.params)
            if paths.database.is_file():
                try:
                    self.identity = IdentityService(FaceEncoder(paths.models),
                                                    SQLiteIdentityRepository(paths.database, read_only=True))
                    self._managed_identity = self.identity
                    self.identity_gate = IdentityGate()
                except (OSError, ValueError, sqlite3.Error) as error:
                    logger.warning("身份服务不可用，使用默认参数：%s", error)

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

    def _probe_identity(self, frame, state):
        head = state["head"]
        box = head.get("face_bbox") if isinstance(head, Mapping) else None
        session = self.driver_session
        recognize = session.recognize if session is not None else self.identity.recognize

        def match():
            try:
                return _call_tracker(recognize, frame, target_bbox=box)
            except (sqlite3.Error, FileNotFoundError) as error:
                from identity.service import IdentityResult

                logger.warning("身份库或模型不可用，使用访客参数：%s", error)
                return IdentityResult("anonymous", None, (), 0, 0)

        return self._run_step("identity", state["latency_ms"], match)

    def _reset_driver_trackers(self) -> None:
        self._last_occlusion_hint = None
        self._reset_eye_tracker()
        reset_behavior = getattr(self.behavior_tracker, "reset", None)
        if callable(reset_behavior):
            reset_behavior()
        if self.fatigue_detector is not None:
            self.fatigue_detector.reset()
        if self.decision is not None:
            self.decision.reset()
        if self.interaction is not None:
            self.interaction.reset()

    def _demote_to_guest(self, state, frame_ts, track_id=None) -> None:
        """已匹配驾驶员持续未匹配超时后，回退到访客模式并保留主驾锁定。"""
        self._last_driver_id = None
        if self.driver_session is not None:
            self.driver_session.clear_driver()
        if self.identity_gate is not None:
            self.identity_gate.reset()
        self._reset_driver_trackers()
        self.phase = "monitoring"
        self.profile = None
        self.driver_lock_state = "locked_stranger"
        self.last_seen_ts = frame_ts
        self.last_match_ts = None
        self._locked_frames = 0
        self._locked_track_id = track_id
        state["behaviors"] = []
        state["eye_gaze"] = None

    def _apply_matched_driver(self, result, state, frame_ts, track_id=None) -> None:
        """切换到新匹配到的已注册驾驶员并隔离上一位驾驶员的监测状态。"""
        self._last_driver_id = None
        if self.driver_session is not None:
            self.driver_session.clear_driver()
        if self.identity_gate is not None:
            self.identity_gate.reset()
        self._reset_driver_trackers()
        if self.driver_session is not None:
            self.phase, self.profile = self._run_step(
                "driver_profile", state["latency_ms"],
                lambda: self.driver_session.accept_identity(result, frame_ts, live=True),
            ) or ("monitoring", None)
        else:
            verified, _ = self.identity_gate.update(result, frame_ts)
            self.profile = verified.profile.as_pipeline_mapping() if verified else None
            self.phase = "monitoring"
        self.driver_lock_state = "locked_known" if self.profile is not None else "locked_stranger"
        self.last_seen_ts = frame_ts
        self.last_match_ts = frame_ts if self.driver_lock_state == "locked_known" else None
        self._locked_frames = 0
        self._locked_track_id = track_id
        self._last_driver_id = _driver_id(self.profile)
        state["behaviors"] = []
        state["eye_gaze"] = None

    def _acquire_driver(self, frame, state, live):
        head = state["head"]
        observation = state["behavior_observation"]
        face_missing = self.head_tracker is not None and not _is_face_detected(head)
        if face_missing or observation.get("head_is_non_driver"):
            self.phase, self.profile = "no_driver", None
            return
        now = state["timestamp"]
        box = head.get("face_bbox") if isinstance(head, Mapping) else None
        session = self.driver_session
        self.phase = "identifying"
        if session is not None and not live:
            self.phase, self.profile = self._run_step(
                "driver_profile", state["latency_ms"], lambda: session.identify(frame, now)
            ) or ("identifying", None)
        elif session is not None or (self.identity_gate is not None and self.identity is self._managed_identity):
            result = self._probe_identity(frame, state)
            if result is None:
                return
            if session is not None:
                self.phase, self.profile = self._run_step(
                    "driver_profile", state["latency_ms"], lambda: session.accept_identity(result, now, live=True)
                ) or ("identifying", None)
            else:
                from identity.service import GUEST_STATUSES

                verified, _ = self.identity_gate.update(result, now)
                self.profile = verified.profile.as_pipeline_mapping() if verified else None
                if self.profile or result.status in GUEST_STATUSES:
                    self.phase = "monitoring"
                elif result.status == "no_face":
                    self.phase = "no_driver"
        elif self.identity is not None:
            driver_frame = frame
            if box is not None:
                x1, y1, x2, y2 = box
                driver_frame = frame[y1:y2, x1:x2]
            self.profile = self._run_step("identity", state["latency_ms"], lambda: self.identity.identify(driver_frame))
            self.phase = "monitoring"
        elif (self.head_tracker is not None or observation.get("driver_visible")
              or observation.get("driver_lock") == "locked"):
            self.phase = "monitoring"
        else:
            self.phase = "no_driver"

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
            "fatigue": None,
            "risk_level": None if self.decision else 0,
            "llm_summary": None,
            "llm_due": False,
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
        # 预计算特征没有视觉跟踪目标，换驾演示也显式使用逐帧识别。
        live = self.lock_lost_timeout_sec > 0 and getattr(frame, "ndim", None) != 1
        locked = self.driver_lock_state != "unlocked"
        if locked and self.driver_session is not None:
            self.phase, self.profile = self._run_step(
                "driver_profile", state["latency_ms"], lambda: self.driver_session.tracked_profile(frame_ts)
            ) or (self.phase, self.profile)
        elif not locked and (self.behavior_tracker is None or not live):
            self._acquire_driver(frame, state, live)

        driver_id = _driver_id(self.profile)
        if driver_id != _driver_id(state["profile"]):
            self._last_occlusion_hint = None
        state["phase"] = self.phase
        state["profile"] = self.profile
        if driver_id is not None and driver_id != self._last_driver_id:
            # Keep safety timers across brief recognition gaps, but isolate confirmed driver changes.
            if self._last_driver_id is not None:
                reset_behavior = getattr(self.behavior_tracker, "reset", None)
                if callable(reset_behavior):
                    reset_behavior()
                if self.fatigue_detector is not None:
                    self.fatigue_detector.reset()
            self._last_driver_id = driver_id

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
            if behaviors is not None and isinstance(observation, Mapping):
                state["behavior_observation"] = dict(observation)
            if behaviors is not None:
                state["behaviors"] = behaviors
                if (state["behavior_observation"].get("head_is_non_driver")
                        and isinstance(state["head"], dict) and state["head"].get("detected")):
                    non_driver_box = state["head"].get("face_bbox")
                    others = list(state["head"].get("other_face_bboxes") or [])
                    if non_driver_box is not None and non_driver_box not in others:
                        others.append(non_driver_box)
                    state["head"] = {
                        **state["head"],
                        "detected": False,
                        "face_bbox": None,
                        "rvec": None,
                        "tvec": None,
                        "euler_angles": None,
                        "landmarks_2d": None,
                        "roi_bboxes": {k: None for k in (state["head"].get("roi_bboxes") or {})},
                        "other_face_bboxes": others,
                    }
                    state["eye_gaze"] = None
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

        # 等待同帧骨架结果排除乘客，再识别或复核主驾。
        observation = state["behavior_observation"]
        face_visible = _is_face_detected(state["head"]) and not observation.get("head_is_non_driver")
        body_visible = bool(observation.get("driver_visible", observation.get("driver_lock") == "locked"))
        visible = face_visible or body_visible
        track_id = observation.get("driver_id")
        if live and not locked and self.behavior_tracker is not None:
            self._acquire_driver(frame, state, live)
        if live and self.phase == "monitoring":
            if not locked:
                self.driver_lock_state = "locked_known" if self.profile is not None else "locked_stranger"
                self.last_seen_ts = frame_ts
                self.last_match_ts = frame_ts if self.driver_lock_state == "locked_known" else None
                self._locked_frames = 0
                self._locked_track_id = track_id
                visible = True
            else:
                if visible:
                    self.last_seen_ts = frame_ts
                self._locked_frames += 1
                track_changed = (
                    track_id is not None
                    and self._locked_track_id is not None
                    and track_id != self._locked_track_id
                )
                if track_id is not None and self._locked_track_id is None:
                    self._locked_track_id = track_id
                periodic_due = self.rematch_interval_frames > 0 and self._locked_frames >= self.rematch_interval_frames
                known_timeout_due = (
                    self.driver_lock_state == "locked_known"
                    and self.last_match_ts is not None
                    and frame_ts - self.last_match_ts >= self.lock_lost_timeout_sec
                )
                can_probe_face = face_visible if self.head_tracker is not None else visible
                has_identity_backend = (
                    self.driver_session is not None
                    or (self.identity_gate is not None and self.identity is self._managed_identity)
                )
                if has_identity_backend and can_probe_face and (periodic_due or track_changed or known_timeout_due):
                    self._locked_frames = 0
                    probe = self._probe_identity(frame, state)
                    if probe is not None:
                        from identity.service import GUEST_STATUSES

                        if probe.status == "matched" and probe.profile is not None:
                            matched_id = _driver_id(probe.profile)
                            if matched_id == _driver_id(self.profile) and self.driver_lock_state == "locked_known":
                                self.last_match_ts = frame_ts
                                self._locked_track_id = track_id
                            else:
                                self._apply_matched_driver(probe, state, frame_ts, track_id=track_id)
                        elif probe.status in GUEST_STATUSES and self.driver_lock_state == "locked_known":
                            if track_changed or (
                                self.last_match_ts is not None
                                and frame_ts - self.last_match_ts >= self.lock_lost_timeout_sec
                            ):
                                self._demote_to_guest(state, frame_ts, track_id=track_id)
                if not visible and self.last_seen_ts is not None and frame_ts - self.last_seen_ts >= self.lock_lost_timeout_sec:
                    self.reset()
                    state["behaviors"] = []
                    state["behavior_observation"] = {"state": "unavailable"}
                    state["eye_gaze"] = None
                elif (
                    self.driver_lock_state == "locked_known"
                    and self.last_match_ts is not None
                    and frame_ts - self.last_match_ts >= self.lock_lost_timeout_sec
                ):
                    if visible:
                        self._demote_to_guest(state, frame_ts, track_id=track_id)
                    else:
                        self.reset()
                        state["behaviors"] = []
                        state["behavior_observation"] = {"state": "unavailable"}
                        state["eye_gaze"] = None
        state.update(phase=self.phase, profile=self.profile, driver_lock_state=self.driver_lock_state,
                     driver_tracked=bool(visible))

        # 5. 先消费同帧遮挡修正后的结果。再执行综合风险判断。
        if self.fatigue_detector is not None:
            if is_module_enabled("decision", self.params):
                state["fatigue"] = self._run_step(
                    "fatigue", state["latency_ms"], lambda: self.fatigue_detector.evaluate(state)
                )
            else:
                self.fatigue_detector.reset()

        decision_result = None
        if self.decision is not None:
            if is_module_enabled("decision", self.params) and is_module_enabled("risk", self.params["decision"]):
                result = self._run_step("decision", state["latency_ms"], lambda: self.decision.evaluate(state))
                if result is not None:
                    decision_result = result
                    if result["session_changed"] and self.interaction is not None:
                        self.interaction.reset()
                    for key in ("risk_level", "active_events", "llm_summary"):
                        state[key] = result[key]
            else:
                self.decision.reset()

        # 6. 每帧同步，便于取消过期语音。仅提交任务，播放和合成都在后台。
        if self.driver_session is not None:
            self._run_step("driver_event", state["latency_ms"],
                           lambda: self.driver_session.prepare_event(state, decision_result))
        voice = None
        if self.interaction is not None:
            if is_module_enabled("interaction", self.params):
                user_id = _driver_id(state["profile"])
                voice = self._run_step("interaction", state["latency_ms"],
                                       lambda: self.interaction.sync_risk(state, user_id))
            else:
                self.interaction.reset()
        if state["llm_summary"] is not None:
            state["llm_summary"]["voice"] = voice
            state["llm_due"] = self.decision.should_send(state["llm_summary"])

        if self.driver_session is not None:
            self._run_step("driver_memory", state["latency_ms"],
                           lambda: self.driver_session.record_frame(state, voice))

        state["latency_ms"]["total"] = round(
            (time.perf_counter() - total_start) * 1000.0, 3
        )
        return state

    def start_driver_dialogue(self):
        """Opt in to one microphone and the existing VoiceManager playback queue."""
        if self.driver_session is None or self.interaction is None or not is_module_enabled("interaction", self.params):
            raise RuntimeError("驾驶员会话或语音管理未启用")
        if self.driver_dialogue is None:
            if self.interaction.get_dialogue_status()["bridge_bound"]:
                raise RuntimeError("已有对话服务，不能覆盖")
            from personalization.driver_dialogue import DriverDialogueBridge

            self.driver_dialogue = DriverDialogueBridge(self.driver_session)
            self.interaction.set_llm_bridge(self.driver_dialogue)
            self.driver_session.cancel_dialogue = self.interaction.cancel_dialogue
        return self.interaction.start_dialogue()

    def _reset_eye_tracker(self) -> None:
        reset = getattr(self.eye_tracker, "reset", None)
        if callable(reset):
            reset()

    def reset(self) -> None:
        """重置当前驾驶员会话状态。"""
        self._last_driver_id = None
        if self.driver_session is not None:
            self.driver_session.clear_driver()
        self._reset_identity()
        reset_head = getattr(self.head_tracker, "reset", None)
        if callable(reset_head):
            reset_head()
        reset_behavior = getattr(self.behavior_tracker, "reset", None)
        if callable(reset_behavior):
            reset_behavior()
        if self.fatigue_detector is not None:
            self.fatigue_detector.reset()
        if self.decision is not None:
            self.decision.reset()
        if self.interaction is not None:
            self.interaction.reset()

    def _reset_identity(self) -> None:
        """清除身份、候选人和上一个驾驶员的眼部观测。"""
        self.phase = "no_driver"
        self.profile = None
        self.driver_lock_state = "unlocked"
        self.last_seen_ts = None
        self.last_match_ts = None
        self._locked_frames = 0
        self._locked_track_id = None
        if self.identity_gate is not None:
            self.identity_gate.reset()
        self._last_occlusion_hint = None
        self._reset_eye_tracker()

    def close(self) -> None:
        """释放已初始化对象的资源。"""
        if self.driver_dialogue is not None:
            self.driver_session.revoke_cloud()
            self.driver_session.cancel_dialogue = None
            self.interaction.set_llm_bridge(None)
            self.driver_dialogue.close()
            self.driver_dialogue = None
        for obj in (
            self.head_tracker,
            self.eye_tracker,
            self.behavior_tracker,
            self.identity,
            self.fatigue_detector,
            self.decision,
            self.interaction,
        ):
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logger.exception("释放资源失败")
        if self._owns_driver_session:
            self._owns_driver_session = False
            self.driver_session.close()
            if self.driver_session.last_at is not None:
                self.driver_session.report()

    def __enter__(self) -> SmartDMSPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
