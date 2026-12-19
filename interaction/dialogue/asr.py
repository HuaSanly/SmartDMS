"""单轮流式中文 ASR。只在唤醒后创建识别流。"""

from __future__ import annotations

import numpy as np

from .config import DialogueConfig, model_files


class StreamingASR:
    def __init__(self, cfg: DialogueConfig):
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

    def _decode(self):
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
        return self.model.get_result(self.stream).strip()

    def accept(self, audio: np.ndarray, rate: int) -> tuple[str, bool]:
        self.stream.accept_waveform(rate, audio)
        self.samples += len(audio)
        text = self._decode()
        # 到达最大时长时冲刷模型尚未输出的最后一段语音。
        if self.samples >= rate * self.cfg.max_speech_sec:
            self.stream.accept_waveform(rate, np.zeros(round(rate * self.cfg.silence_sec), dtype=np.float32))
            self.stream.input_finished()
            return self._decode(), True
        return text, self.model.is_endpoint(self.stream) or (
            not text and self.samples >= rate * self.cfg.speech_timeout_sec)
