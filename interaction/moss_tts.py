"""CPU streaming synthesis for post-trip reports using the official MOSS ONNX runtime."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event
from time import monotonic
import wave

import numpy as np

from utils import resolve_path
from .player import StreamingAudio


def _load_runtime(source):
    path = resolve_path(source) / "ort_cpu_runtime.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = spec_from_file_location("smartdms_moss_runtime", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class MossBackend:
    engine = "moss"
    description = "MOSS-TTS-Nano · CPU · 流式播报"

    def __init__(self, *, source="weights/tts/moss", model="weights/tts/moss/models",
                 prompt="weights/tts/moss/prompts", timeout_sec=15, threads=4):
        import sentencepiece

        self.timeout_sec = timeout_sec
        self.runtime = _load_runtime(source)
        self.model = self.runtime.OrtCpuRuntime(resolve_path(model), thread_count=threads, execution_provider="cpu")
        self.codec = self.model.codec_streaming_session
        config = self.model.codec_meta["codec_config"]
        self.rate, self.channels = config["sample_rate"], config["channels"]
        tokenizer = self.model.resolve_manifest_relative_path(self.model.manifest["model_files"]["tokenizer_model"])
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.prompts = {}
        for tone in ("calm", "reassuring", "warm"):
            self.prompts[tone] = self._encode_prompt(resolve_path(prompt) / f"{tone}.wav")
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moss-tts")
        self._closed = Event()

    def _encode_prompt(self, path: Path):
        from scipy.signal import resample_poly

        with wave.open(str(path), "rb") as source:
            if source.getnchannels() != 1 or source.getsampwidth() != 2:
                raise ValueError("MOSS 参考音色需要单声道 16 位 WAV")
            pcm = np.frombuffer(source.readframes(source.getnframes()), np.int16).astype(np.float32) / 32768
            if source.getframerate() != self.rate:
                pcm = resample_poly(pcm, self.rate, source.getframerate())
        encoder = self.model.sessions["codec_encode"]
        result = encoder.run(["audio_codes", "audio_code_lengths"], {
            "waveform": np.tile(pcm, (1, self.channels, 1)),
            "input_lengths": np.array([len(pcm)], dtype=np.int32),
        })
        return result[0][0, :int(result[1].reshape(-1)[0])].tolist()

    def synthesize(self, text, tone, rate, cancel):
        """Hand the first chunk to the playback queue while the model generates the rest."""
        chunks = Queue()
        stop = Event()
        prompt = self.prompts[{"supportive": "reassuring", "neutral": "calm"}.get(tone, tone)]
        playback_rate = round(self.rate * (1 + .04 * rate))
        started = monotonic()
        stream = StreamingAudio(chunks, playback_rate, self.channels, stop)
        future = self._worker.submit(self._generate, text, prompt, stream, cancel, started)

        def finish(result):
            stream.synthesis_ms = round((monotonic() - started) * 1000)
            chunks.put(result.exception() if not result.cancelled() else None)

        future.add_done_callback(finish)
        while not cancel.is_set() and not self._closed.is_set():
            if monotonic() - started >= self.timeout_sec:
                break
            try:
                first = chunks.get(timeout=.025)
            except Empty:
                continue
            if isinstance(first, Exception):
                raise RuntimeError("MOSS 合成失败") from first
            if first is None:
                break
            stream.first = first
            return stream
        stop.set()
        return None

    def _generate(self, text, prompt, stream, cancel, started):
        pending = []
        emitted = 0
        first_at = None

        def decode(force=False):
            nonlocal emitted, first_at
            if cancel.is_set() or self._closed.is_set() or stream.stop.is_set():
                raise RuntimeError("MOSS 合成已取消")
            if monotonic() - started > self.timeout_sec:
                raise TimeoutError("MOSS 合成超时")
            budget = self.runtime._resolve_stream_decode_frame_budget(emitted, stream.rate, first_at)
            if not pending or (not force and len(pending) < budget):
                return
            count = len(pending) if force else budget
            result = self.codec.run_frames(pending[:count])
            del pending[:count]
            if result is None or result[1] <= 0:
                return
            samples, length = result
            chunk = np.ascontiguousarray(samples[0, :, :length].T, dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise ValueError("MOSS 音频数据无效")
            if first_at is None:
                first_at = monotonic()
            emitted += length
            stream.chunks.put(chunk)

        def on_frame(frames, index, frame):
            pending.append(frame)
            decode()

        self.codec.reset()
        try:
            rows = self.model.build_voice_clone_request_rows(prompt, self.tokenizer.encode(text, out_type=int))
            self.model.generate_audio_frames(rows, on_frame=on_frame)
            decode(force=True)
        finally:
            self.codec.reset()

    def close(self):
        self._closed.set()
        self._worker.shutdown(wait=True, cancel_futures=True)
