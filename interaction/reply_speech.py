"""Offline Chinese prosody for ordinary driver replies."""
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave
from xml.sax.saxutils import escape

from utils import get_logger

from .windows_tts import windows_wav

logger = get_logger(__name__)


@dataclass(frozen=True)
class Prosody:
    rate: int
    pitch: str
    volume: int
    pause_ms: int


NEUTRAL = Prosody(0, "medium", 90, 160)
ANSWER_PROSODY = {
    "reassuring": Prosody(-2, "medium", 84, 310),
    "calm": Prosody(0, "low", 92, 90),
    "supportive": Prosody(-3, "low", 76, 460),
    "warm": Prosody(2, "high", 93, 130),
}
MAC_PITCH = {"reassuring": (-1, 0), "calm": (-1, -3), "supportive": (-1, 3), "warm": (3, 7)}
SAMPLE_RATE = 24_000
SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?])\s*(?=\S)")


def _ssml_body(text, style):
    pause = f'<break time="{style.pause_ms}ms"/>'
    phrases = pause.join(escape(part) for part in SENTENCE_BOUNDARY.split(text))
    return f'<prosody pitch="{style.pitch}">{phrases}</prosody>'


def mac_reply_wav(text, voice=None, rate=0, *, tone="neutral"):
    """Render local Mandarin speech in the playback queue's WAV format."""
    style = ANSWER_PROSODY.get(tone, NEUTRAL)
    offset = max(-10, min(10, rate + style.rate))
    with TemporaryDirectory() as temporary:
        output = Path(temporary) / "reply.wav"
        command = ["/usr/bin/say", "-v", voice or "Tingting", "-o", str(output), "--data-format=LEI16@24000"]
        if offset:
            command.extend(["-r", str(180 + 12 * offset)])
        # Treat model text as plain speech, even if it contains macOS speech commands.
        text = text.replace("[[", "［［").replace("]]", "］］")
        if tone in ANSWER_PROSODY:
            text = f"[[slnc {style.pause_ms}]]".join(SENTENCE_BOUNDARY.split(text))
            pitch, variation = MAC_PITCH[tone]
            volume = min(1.0, (style.volume / NEUTRAL.volume) ** .5)
            text = f"[[pbas {pitch:+d}]][[pmod {variation:+d}]][[volm {volume:.2f}]]" + text
        subprocess.run(command, input=text.encode("utf-8"), check=True, timeout=10)
        audio = output.read_bytes()
        with wave.open(io.BytesIO(audio)) as wav:
            if not wav.getnframes():
                raise RuntimeError("macOS 未生成有效语音，请检查本机中文音色。")
        return audio


def reply_wav(text: str, *, tone="neutral", voice=None, rate=0) -> bytes:
    """Render a 24 kHz mono WAV locally. The caller owns queuing and playback."""
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
        raise ValueError("普通回答需要 1～500 字")
    if type(rate) is not int or not -10 <= rate <= 10:
        raise ValueError("语速需要 -10～10 的整数")
    if sys.platform == "darwin":
        return mac_reply_wav(text.strip(), voice, rate, tone=tone)
    if sys.platform != "win32":
        raise RuntimeError("情绪语音需要 Windows 和已安装的中文音色")
    style = ANSWER_PROSODY.get(tone, NEUTRAL) if isinstance(tone, str) else NEUTRAL
    request = {"body": _ssml_body(text.strip(), style), "voice": voice,
               "rate": max(-10, min(10, rate + style.rate)), "volume": style.volume}
    windows_powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    powershell = which("pwsh.exe") or str(windows_powershell)
    script = Path(__file__).with_suffix(".ps1")
    try:
        completed = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-File", str(script)],
            input=json.dumps(request).encode("ascii"), capture_output=True, check=True, timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("离线中文回答合成失败，请检查 Windows 中文音色及 PowerShell 脚本可用性") from error
    pcm = completed.stdout
    if not pcm or len(pcm) % 2:
        raise RuntimeError("Windows 语音返回了无效的音频数据")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()


def styled_reply_tts(tone, *, voice=None, rate=0, backend=None, cancel=None):
    """Leave absent, neutral and unsupported tones on the existing dialogue TTS path."""
    if not isinstance(tone, str) or (tone not in ANSWER_PROSODY and not (tone == "neutral" and (rate or backend))):
        return None

    def synthesize(text):
        if backend is not None:
            try:
                audio = backend.synthesize(text, tone, rate, cancel)
                if audio:
                    return audio
            except (OSError, ValueError, RuntimeError, EOFError, wave.Error):
                if getattr(backend, "engine", None) == "moss":
                    raise
                logger.warning("报告语音模型不可用，切回系统音色")
            if cancel.is_set():
                return b""
            if getattr(backend, "engine", None) == "moss":
                raise RuntimeError("MOSS 未生成可播放的语音")
        try:
            return reply_wav(text, tone=tone, voice=voice, rate=rate)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            logger.warning("离线情绪语音不可用，使用普通语音合成")
            if sys.platform == "darwin":
                return mac_reply_wav(text, voice, rate)
            return windows_wav(text, voice, rate)

    return synthesize
