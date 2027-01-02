"""仅在播放线程访问 pygame 音频设备。"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from queue import Empty, Queue
from time import monotonic


@dataclass
class StreamingAudio:
    chunks: Queue
    rate: int
    channels: int
    stop: threading.Event
    first: object = None
    synthesis_ms: int | None = None
    underflows: int = 0
    playback_started: float | None = None

    def play(self, cancel):
        import sounddevice as sd

        try:
            with sd.OutputStream(samplerate=self.rate, channels=self.channels,
                                 dtype="float32", latency="low") as output:
                chunk = self.first
                while not cancel.is_set():
                    if isinstance(chunk, Exception):
                        raise RuntimeError("流式播报中断") from chunk
                    if chunk is None:
                        return
                    if self.playback_started is None:
                        self.playback_started = monotonic()
                    if output.write(chunk) and chunk is not self.first:
                        self.underflows += 1
                    while not cancel.is_set():
                        try:
                            chunk = self.chunks.get(timeout=.02)
                            break
                        except Empty:
                            continue
                output.abort()
        finally:
            self.stop.set()


class PygamePlayer:
    def __init__(self, *, buffer=512):
        self._buffer = buffer
        self._owns_mixer = False
        self._mixer = None

    def play(self, audio: bytes | StreamingAudio, cancel: threading.Event):
        if isinstance(audio, StreamingAudio):
            return audio.play(cancel)
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        from pygame import mixer

        self._mixer = mixer
        if not mixer.get_init():
            mixer.init(frequency=24000, size=-16, channels=1, buffer=self._buffer)
            self._owns_mixer = True
        sound = mixer.Sound(file=io.BytesIO(audio))
        if cancel.is_set():
            return
        channel = sound.play()
        if channel is None:
            raise RuntimeError("音频通道不可用")
        while channel.get_busy():
            if cancel.wait(0.02):
                channel.stop()
                return

    def close(self):
        if self._owns_mixer and self._mixer:
            self._mixer.quit()
