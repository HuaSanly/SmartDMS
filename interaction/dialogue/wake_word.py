"""中文关键词匹配。只保留环形缓冲区中位于唤醒词之后的语音。"""

from __future__ import annotations

import re
import tempfile
from collections import deque
from pathlib import Path

import numpy as np

from .config import DialogueConfig, model_files


def check_words(words) -> tuple[str, ...]:
    if (not isinstance(words, (list, tuple)) or not words
            or any(not isinstance(w, str) or not re.fullmatch(r"[\u4e00-\u9fff]{2,16}", w) for w in words)):
        raise ValueError("请提供中文唤醒词列表，每个词 2～16 个汉字")
    return tuple(dict.fromkeys(words))


def encode_words(words, tokens: str) -> str:
    """按中文 KWS 模型要求将汉字转为声母、带调韵母和显示名。"""
    from pypinyin import Style, lazy_pinyin

    vocabulary = {line.split()[0] for line in Path(tokens).read_text(encoding="utf-8").splitlines() if line}
    lines = []
    for word in check_words(words):
        initials = lazy_pinyin(word, style=Style.INITIALS, strict=False)
        finals = lazy_pinyin(word, style=Style.FINALS_TONE, strict=False)
        phones = [p for pair in zip(initials, finals) for p in pair if p]
        if not phones or not vocabulary.issuperset(phones):
            raise ValueError(f"当前语音模型无法编码唤醒词 {word}")
        lines.append(" ".join(phones) + " @" + word)
    return "\n".join(lines) + "\n"


class WakeWordDetector:
    def __init__(self, cfg: DialogueConfig, words):
        files = model_files(cfg.kws_dir, "epoch-12-avg-2-chunk-16-left-64")
        keywords = encode_words(words, files["tokens"])
        import sherpa_onnx

        # Windows 上先关闭关键词文件再将路径交给推理库。
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keywords.txt"
            path.write_text(keywords, encoding="utf-8", newline="\n")
            self.model = sherpa_onnx.KeywordSpotter(
                **files, keywords_file=str(path), provider="cpu", num_threads=cfg.num_threads,
                keywords_score=cfg.keywords_score, keywords_threshold=cfg.keywords_threshold,
            )
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.stream = self.model.create_stream()
        self.samples = self.buffered = 0
        self.tail = deque()

    def accept(self, audio: np.ndarray, rate: int) -> tuple[str, np.ndarray] | None:
        self.tail.append(audio)
        self.samples += len(audio)
        self.buffered += len(audio)
        limit = int(rate * self.cfg.preroll_sec)
        while self.tail and self.buffered - len(self.tail[0]) >= limit:
            self.buffered -= len(self.tail.popleft())
        self.stream.accept_waveform(rate, audio)
        while self.model.is_ready(self.stream):
            self.model.decode_stream(self.stream)
            # sherpa-onnx 2.0.4 读取结果后即清空它，一次取得词和时间戳。
            result = self.model.keyword_spotter.get_result(self.stream)
            if result.keyword:
                last = result.timestamps[-1] if result.timestamps else self.samples / rate
                after = self.samples - round((last + self.cfg.keyword_tail_sec) * rate)
                keep = min(limit, max(0, after))
                tail = np.concatenate(self.tail)[-keep:] if keep else np.empty(0, dtype=np.float32)
                return result.keyword.strip(), tail
        return None
