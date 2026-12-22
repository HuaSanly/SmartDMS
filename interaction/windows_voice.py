"""Local desktop Chinese speech and bounded push-to-talk recording."""
from base64 import b64encode
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import wave

from .driver_questions import QUESTIONS, question_intent

SAMPLE_RATE = 16000
MAX_SECONDS = 8
MIN_CONFIDENCE = 0.45
MIN_DICTATION_CONFIDENCE = 0.40


def pcm_wave(samples):
    output = BytesIO()
    with wave.open(output, "wb") as out:
        out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        out.writeframes(samples)
    return output.getvalue()


class WindowsSpeech:
    def _run(self, mode, wav_file, text_file, style="default"):
        powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        task = Path(__file__).with_name("windows_speech.ps1")
        command = ("& {\n" + task.read_text(encoding="utf-8")
                   + "\n} -Mode $env:SMARTDMS_VOICE_MODE -Wave $env:SMARTDMS_VOICE_WAVE"
                     " -InputText $env:SMARTDMS_VOICE_TEXT -Style $env:SMARTDMS_VOICE_STYLE")
        env = dict(os.environ, SMARTDMS_VOICE_MODE=mode, SMARTDMS_VOICE_WAVE=str(wav_file),
                   SMARTDMS_VOICE_TEXT=str(text_file), SMARTDMS_VOICE_STYLE=style)
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-EncodedCommand",
             b64encode(command.encode("utf-16-le")).decode("ascii")], env=env,
            capture_output=True, encoding="utf-8", errors="replace", timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode:
            raise RuntimeError(f"Local Windows speech {mode} failed")
        return result.stdout

    def recognize(self, wav_bytes):
        with TemporaryDirectory(prefix="smartdms-stt-") as directory:
            source = Path(directory) / "question.wav"
            grammar = Path(directory) / "phrases.txt"
            source.write_bytes(wav_bytes)
            grammar.write_text("\n".join(QUESTIONS), encoding="utf-8")
            result = json.loads(self._run("recognize", source, grammar))
            text, confidence = result["text"], result["confidence"]
            if text in QUESTIONS and confidence >= MIN_CONFIDENCE:
                return text, confidence
            try:
                result = json.loads(self._run("dictation", source, grammar))
            except (RuntimeError, subprocess.TimeoutExpired):
                # Some Windows Chinese language packs install command recognition only.
                return "", confidence
            text, confidence = result["text"], result["confidence"]
            if text and confidence >= MIN_DICTATION_CONFIDENCE and question_intent(text):
                return text, confidence
            return "", confidence

    def synthesize(self, text, style="default"):
        if not 0 < len(text) <= 550:
            raise ValueError("Spoken text must contain between 1 and 550 characters")
        with TemporaryDirectory(prefix="smartdms-tts-") as directory:
            output = Path(directory) / "answer.wav"
            source = Path(directory) / "text.txt"
            source.write_text(text, encoding="utf-8")
            self._run("synthesize", output, source, style)
            return output.read_bytes()


class Microphone:
    def __init__(self, device=None):
        self.device = device
        self.stream = None
        self.data = bytearray()
        self.lock = Lock()

    def start(self):
        import sounddevice as sd

        if self.stream is not None:
            raise RuntimeError("Microphone is already recording")
        self.data.clear()

        def record(indata, frames, info, status):
            with self.lock:
                left = SAMPLE_RATE * MAX_SECONDS * 2 - len(self.data)
                self.data.extend(bytes(indata)[:left])

        stream = sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                   device=self.device, callback=record)
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.stream = stream

    def stop(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            stream.close()
        with self.lock:
            return pcm_wave(bytes(self.data)) if len(self.data) >= SAMPLE_RATE // 2 else None
