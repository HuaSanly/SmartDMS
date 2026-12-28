"""单轮流式中文 ASR。只在唤醒后创建识别流。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils import resolve_path
from ..driver_questions import normalize_voice_question
from .config import DialogueConfig, model_files


class StreamingASR:
    def __init__(self, cfg: DialogueConfig):
        root = resolve_path(cfg.asr_dir)
        if (root / "encoder.int8.onnx").is_file():
            # Official 2025 Chinese Zipformer uses a float decoder and INT8 encoder/joiner.
            files = {name: str(root / filename) for name, filename in (
                ("encoder", "encoder.int8.onnx"), ("decoder", "decoder.onnx"),
                ("joiner", "joiner.int8.onnx"), ("tokens", "tokens.txt"),
            )}
            for file in files.values():
                if not Path(file).is_file():
                    raise FileNotFoundError(file)
        else:
            files = model_files(cfg.asr_dir, "epoch-99-avg-1")
        import sherpa_onnx

        self.cfg = cfg
        self.model = sherpa_onnx.OnlineRecognizer.from_transducer(
            **files, provider="cpu", num_threads=cfg.num_threads, enable_endpoint_detection=True,
            rule1_min_trailing_silence=cfg.speech_timeout_sec,
            rule2_min_trailing_silence=cfg.silence_sec,
            rule3_min_utterance_length=cfg.max_speech_sec,
        )

    def start(self):
        self.stream = self.model.create_stream()
        self.samples = 0
        self.last_text = ""
        self.changed_at = 0

    def _decode(self):
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        return self.model.get_result(self.stream).strip()

    def accept(self, audio: np.ndarray, rate: int) -> tuple[str, bool]:
        self.stream.accept_waveform(rate, audio)
        self.samples += len(audio)
        text = self._decode()
        if self.cfg.early_endpoint:
            text = normalize_voice_question(text)
            if text != self.last_text:
                self.last_text, self.changed_at = text, self.samples
            # Only complete, supported questions qualify. Other speech uses the native endpoint.
            if (text.endswith(("基线是多少", "机线是多少", "机械是多少", "语音偏好是什么",
                               "播报偏好是什么", "状态怎么样", "最近有什么事件"))
                    and self.samples - self.changed_at >= rate * self.cfg.silence_sec):
                return text, True
        # 到达最大时长时冲刷模型尚未输出的最后一段语音。
        if self.samples >= rate * self.cfg.max_speech_sec:
            self.stream.accept_waveform(rate, np.zeros(round(rate * self.cfg.silence_sec), dtype=np.float32))
            self.stream.input_finished()
            return normalize_voice_question(self._decode()), True
        return text, self.model.is_endpoint(self.stream) or (
            not text and self.samples >= rate * self.cfg.speech_timeout_sec)
