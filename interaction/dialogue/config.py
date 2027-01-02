"""语音对话参数。路径相对于项目根目录。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from utils import resolve_path


@dataclass(frozen=True)
class DialogueConfig:
    enabled: bool = True
    kws_dir: str = "weights/kws"
    asr_dir: str = "weights/asr"
    wake_words: tuple[str, ...] = ("你好小安", "小安小安")
    microphone: int | None = None
    num_threads: int = 1
    keywords_score: float = 1.0
    keywords_threshold: float = 0.25
    block_ms: int = 40
    queue_size: int = 25
    preroll_sec: float = 0.8
    keyword_tail_sec: float = 0.10
    speech_timeout_sec: float = 5
    silence_sec: float = 0.8
    max_speech_sec: float = 15
    reply_timeout_sec: float = 20
    poll_sec: float = 0.1
    echo_guard_sec: float = 0.3
    styled_replies: bool = True
    emotion_enabled: bool = False
    emotion_dir: str = "weights/sensevoice"
    emotion_timeout_sec: float = 0.6
    early_endpoint: bool = False
    cloud_vad: bool = False
    continuous: bool = False

    def __post_init__(self):
        if type(self.emotion_enabled) is not bool or not isinstance(self.emotion_dir, str) or not self.emotion_dir.strip():
            raise ValueError("请检查 dialogue.emotion_enabled 和 emotion_dir")
        if type(self.continuous) is not bool:
            raise ValueError("dialogue.continuous 必须为布尔值")
        if type(self.cloud_vad) is not bool:
            raise ValueError("dialogue.cloud_vad 必须为布尔值")
        if type(self.early_endpoint) is not bool:
            raise ValueError("dialogue.early_endpoint 必须为布尔值")
        if type(self.styled_replies) is not bool:
            raise ValueError("dialogue.styled_replies 必须为布尔值")
        if type(self.enabled) is not bool or not isinstance(self.wake_words, (list, tuple)):
            raise ValueError("请检查 dialogue.enabled 和 wake_words")
        if self.microphone is not None and (type(self.microphone) is not int or self.microphone < 0):
            raise ValueError("麦克风 ID 应为非负整数或空值")
        for name in ("num_threads", "block_ms", "queue_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"dialogue.{name} 需要正整数")
        for name, value in vars(self).items():
            if name.endswith("_sec") or name.startswith("keywords_"):
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"dialogue.{name} 需要正数")
        if (self.keywords_threshold > 1 or self.block_ms > 200 or self.poll_sec >= self.reply_timeout_sec
                or self.max_speech_sec <= self.silence_sec):
            raise ValueError("请检查唤醒阈值、音频块长度和超时配置")


def model_files(directory: str, suffix: str) -> dict[str, str]:
    root = resolve_path(directory)
    paths: dict[str, Path] = {"tokens": root / "tokens.txt"}
    for key in ("encoder", "decoder", "joiner"):
        paths[key] = root / f"{key}-{suffix}.int8.onnx"
    for path in paths.values():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"缺少语音模型文件 {path}")
    return {key: str(path) for key, path in paths.items()}
