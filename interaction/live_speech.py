"""Opt-in fixed-phrase Edge speech with bounded, session-aware local playback."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import ceil, isfinite
import re
from threading import Lock

from .generation import REMINDERS


class EdgeSynthesizer:
    def __init__(self, *, voice="zh-CN-XiaoxiaoNeural", timeout_sec=8, communicate=None):
        if not re.fullmatch(r"zh-CN-[A-Za-z]+Neural", voice):
            raise ValueError("Expected a zh-CN neural voice")
        if not isfinite(timeout_sec) or not .05 <= timeout_sec <= 30:
            raise ValueError("Invalid speech timeout")
        self.voices = {"warm": voice, "brief": "zh-CN-YunxiNeural", "default": voice}
        self.timeout_sec = timeout_sec
        if communicate is None:
            from edge_tts import Communicate
            communicate = Communicate
        self.communicate = communicate

    def synthesize(self, text, style="default"):
        if text not in REMINDERS.values():
            raise ValueError("Only approved reminder phrases can be synthesized")
        voice = self.voices.get(style, self.voices["default"])
        return asyncio.run(asyncio.wait_for(self._collect(text, voice), self.timeout_sec))

    async def _collect(self, text, voice):
        deadline = ceil(self.timeout_sec)
        request = self.communicate(text, voice, connect_timeout=deadline, receive_timeout=deadline, max_retries=0)
        audio = bytearray()
        async for chunk in request.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
                if len(audio) > 1024*1024:
                    raise ValueError("Speech response exceeded size limit")
        if not audio:
            raise ValueError("Speech service returned no audio")
        return bytes(audio)


class WindowsAudio:
    def __init__(self):
        self.channel = None

    def tone(self, level):
        import winsound
        sound = "SystemExclamation" if level == 1 else "SystemHand"
        winsound.PlaySound(sound, winsound.SND_ASYNC | winsound.SND_ALIAS)

    def play(self, mp3):
        from pygame import mixer
        if mixer.get_init() is None:
            mixer.init()
        sound = mixer.Sound(file=BytesIO(mp3))
        self.stop()
        channel = mixer.find_channel()
        if channel is None:
            raise RuntimeError("No playback channel available")
        channel.play(sound)
        self.channel = channel

    def stop(self):
        if self.channel is not None:
            self.channel.stop()
            self.channel = None


class CachedSpeechSink:
    """Play previously authorized fixed phrases from memory on the dispatch worker."""

    def __init__(self, clips, player):
        self.clips = dict(clips)
        self.player = player

    def tone(self, level):
        self.player.tone(level)

    def speak(self, text, voice_style):
        clip = self.clips.get((text, voice_style))
        if clip is None:
            clip = self.clips.get((text, "default"))
        if clip is None:
            self.tone(2)
            return "fallback_tone"
        self.player.play(clip)
        return "speech"

    def activate(self, session_id):
        self.player.stop()

    def close(self):
        self.player.stop()


class EdgeSpeechSink:
    """Enqueue one fixed phrase at a time. Drop late audio on a session change."""

    def __init__(self, synth: EdgeSynthesizer | None, player):
        self.synth = synth
        self.player = player
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smartdms-speech")
        self.pending = None
        self.epoch = 0
        self.closed = False

    def activate(self, session_id):
        with self.lock:
            self.epoch += 1
            self.player.stop()

    def tone(self, level):
        self.player.tone(level)

    def speak(self, text, voice_style):
        if text not in REMINDERS.values():
            raise ValueError("Refusing unapproved speech")
        with self.lock:
            if self.closed:
                raise RuntimeError("Speech sink is closed")
            if self.synth is None or (self.pending and not self.pending.done()):
                self.tone(2)
                return
            self.pending = self.executor.submit(self._play, self.epoch, text, voice_style)

    def _play(self, epoch, text, style):
        try:
            audio = self.synth.synthesize(text, style)
        except Exception:
            audio = None
        with self.lock:
            if self.closed or epoch != self.epoch:
                return
            if audio:
                try:
                    self.player.play(audio)
                    return
                except Exception:
                    pass
            self.tone(2)

    def close(self):
        try:
            with self.lock:
                self.closed = True
                self.player.stop()
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
