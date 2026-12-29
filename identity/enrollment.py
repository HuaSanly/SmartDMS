"""Single-driver enrollment. Keep all biometric samples in memory until Save."""
from statistics import median
from uuid import uuid4

from .contracts import Calibration, DriverProfile
from .settings import apply_settings


# Ordinary replies and follow-ups use the saved style. Safety prompts have their own library.
STYLES = {
    "neutral": ("简洁直接", "刚才检测到低头。需要我解释一下吗？"),
    "calm": ("平和", "刚才检测到低头。我们可以一起看看提醒的原因。"),
    "supportive": ("温和鼓励", "别着急，我会陪你一起看看刚才的提醒。"),
}


class Enrollment:
    def __init__(self, identity):
        self.identity = identity
        self.frame = None
        self.face = None
        self.reference = None
        self.calibration = Calibration()
        self.samples = []
        self.started = None
        self.last_time = None

    def inspect_frame(self, frame, *, existing=False, expected_user_id=None, target_profile=None):
        """Inspect a live frame for auto-countdown without mutating enrollment state."""
        observation = self.identity.encoder.analyze(frame)
        if observation.embedding is None:
            return observation.status, observation, None
        if target_profile is not None:
            return "ready", observation, None
        result = self.identity.recognize_observation(observation)
        if existing:
            if result.status != "matched" or result.profile is None:
                return "not_found", observation, result
            if expected_user_id and result.profile.user_id != expected_user_id:
                return "wrong_driver", observation, result
            return "ready", observation, result
        if result.status == "matched" and result.profile is not None:
            return "existing", observation, result
        if result.status not in ("empty_gallery", "low_similarity"):
            return "uncertain", observation, result
        return "ready", observation, result

    def capture(self, frame, *, existing=False, expected_user_id=None, target_profile=None):
        observation = self.identity.encoder.analyze(frame)
        if observation.embedding is None:
            raise ValueError("请让驾驶员单独入镜，正视前方并保持面部清晰。")
        if target_profile is not None:
            self.frame = frame.copy()
            first_face = observation.faces[0] if observation.faces else None
            self.face = first_face.copy() if hasattr(first_face, "copy") else None
            self.reference = observation.embedding
            self.reset_calibration()
            return target_profile
        result = self.identity.recognize_observation(observation)
        if existing and result.status != "matched":
            raise ValueError("未找到可确认的个人档案，请单独入镜后重试。")
        if existing and expected_user_id and (result.profile is None or result.profile.user_id != expected_user_id):
            raise ValueError("当前入镜者与所选档案不匹配，请本人正视镜头。")
        if not existing and result.status == "matched":
            raise ValueError("已找到你的档案，可以直接使用已有设置。")
        if not existing and result.status not in ("empty_gallery", "low_similarity"):
            raise ValueError("暂时无法确认身份，请重新拍摄。")
        self.frame = frame.copy()
        first_face = observation.faces[0] if observation.faces else None
        self.face = first_face.copy() if hasattr(first_face, "copy") else None
        self.reference = observation.embedding
        self.reset_calibration()
        return result.profile

    def reset_calibration(self):
        self.samples.clear()
        self.started = self.last_time = None
        self.calibration = Calibration()

    def observe(self, frame, timestamp, head, eyes):
        """Use a five-second window of stable, open-eye measurements from the same person."""
        if self.reference is None:
            raise ValueError("请先拍摄驾驶员照片。")
        if self.last_time is not None and (timestamp <= self.last_time or timestamp - self.last_time > .5):
            self.reset_calibration()
        self.last_time = timestamp
        if self.started is None:
            self.started = timestamp
        observation = self.identity.encoder.analyze(frame)
        if observation.embedding is None:
            self.reset_calibration()
            return 0.0
        if self.identity.encoder.cosine(self.reference, observation.embedding) < self.identity.threshold:
            self.frame = self.reference = None
            self.reset_calibration()
            raise ValueError("驾驶员已变化，请重新拍摄。")
        angles = head.get("euler_angles") or {}
        ear = eyes.get("ear_avg")
        if (head.get("detected") and not head.get("other_face_bboxes") and eyes.get("eyes_closed") is False
                and not eyes.get("eye_occluded") and ear is not None and .10 <= ear <= .60
                and all(abs(angles.get(axis, 180)) <= 35 for axis in ("pitch", "yaw", "roll"))):
            self.samples.append((timestamp, ear, angles["pitch"], angles["yaw"]))
        elapsed = timestamp - self.started
        if elapsed < 5:
            return elapsed / 5
        if len(self.samples) < 12 or self.samples[-1][0] - self.samples[0][0] < 4:
            self.reset_calibration()
            raise ValueError("有效样本不足，请保持自然坐姿重试，或跳过校准。")
        values = []
        for series, limit in zip(list(zip(*self.samples))[1:], (.025, 3, 3)):
            center = median(series)
            if median(abs(value - center) for value in series) > limit:
                self.reset_calibration()
                raise ValueError("坐姿变化较大，请重新校准或跳过。")
            values.append(round(float(center), 4))
        self.calibration = Calibration(ear_base=values[0], pitch_base=values[1], yaw_base=values[2],
                                       source="perception")
        return 1.0

    def save(self, name, style, assist, seat=None, temperature=None, *, learn=False,
             user_id=None, wake_words=None, photo=None, avatar=None):
        if self.frame is None:
            raise ValueError("请先拍摄驾驶员照片。")
        if style not in STYLES or type(assist) is not bool:
            raise ValueError("请选择有效的播报偏好。")
        name = name.strip()
        if len(name) > 24:
            raise ValueError("昵称最多 24 个字符。")
        if temperature is not None and not 16 <= temperature <= 30:
            raise ValueError("请输入 16 至 30 度的空调偏好。")
        extras = {"post_alert_assist": assist, "learn_baseline": learn}
        if wake_words:
            extras["wake_words"] = list(wake_words)
        if photo:
            extras["photo"] = str(photo)
        if avatar:
            extras["avatar"] = str(avatar)
        profile = DriverProfile(user_id or uuid4().hex, name or None, calibration=self.calibration,
                                extra_params=extras)
        profile = apply_settings(profile, {"voice_style": style, "seat_position_pct": seat,
                                           "cabin_temperature_c": temperature})
        if self.identity.recognize(self.frame).status not in ("empty_gallery", "low_similarity"):
            raise ValueError("该驾驶员已有档案，或身份无法确认。")
        self.identity.register(profile, [self.frame])
        self.frame = self.face = self.reference = None
        return profile
