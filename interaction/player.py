"""仅在播放线程访问 pygame 音频设备。"""

from __future__ import annotations

import io
import os
import threading


class PygamePlayer:
    def __init__(self, *, buffer=512):
        self._buffer = buffer
        self._owns_mixer = False
        self._mixer = None

    def play(self, audio: bytes, cancel: threading.Event):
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
