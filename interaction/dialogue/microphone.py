"""单路麦克风。PortAudio 回调只复制单声道采样并尝试入队。"""

from __future__ import annotations

import queue
import threading

from .config import DialogueConfig


def list_microphones() -> list[dict]:
    import sounddevice as sd

    return [{"id": i, "name": info["name"], "sample_rate": int(info["default_samplerate"]),
             "host_api": sd.query_hostapis(info["hostapi"])["name"]}
            for i, info in enumerate(sd.query_devices()) if info["max_input_channels"] > 0]


class Microphone:
    def __init__(self, cfg: DialogueConfig, device: int | None):
        import sounddevice as sd

        self._queue = queue.Queue(maxsize=cfg.queue_size)
        self._overflow = threading.Event()
        self._accepting = False
        self.rate = 16000
        try:
            sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=self.rate)
        except sd.PortAudioError:
            # 部分 Windows 设备只支持原生采样率，sherpa 在流内重采样至 16 kHz。
            self.rate = int(sd.query_devices(device, "input")["default_samplerate"])
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate, dtype="float32",
                                     blocksize=round(self.rate * cfg.block_ms / 1000), callback=self._callback)
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            raise

    def _callback(self, data, frames, timing, status):
        if not self._accepting:
            return
        if status.input_overflow:
            self._overflow.set()
        try:
            self._queue.put_nowait(data[:, 0].copy())
        except queue.Full:
            self._overflow.set()

    def listen(self, enabled: bool):
        self._accepting = False
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._overflow.clear()
        self._accepting = enabled

    def read(self, timeout=0.02):
        if not self.stream.active:
            raise RuntimeError("麦克风已断开或停止")
        if self._overflow.is_set():
            raise BufferError("采集缓冲区溢出，已丢弃不完整的语音")
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._accepting = False
        self.stream.close()
