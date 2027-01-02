"""Optional local model process for report replies. The main environment stays lightweight."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import wave

from utils import get_logger, resolve_path

logger = get_logger(__name__)

_RUNTIMES = {"indextts2": "index"}


class LocalReplyBackend:
    """One model per review session. A late reply can never be reused by the next turn."""

    def __init__(self, engine, python, source, model, prompt, *, timeout_sec=2.0):
        if engine not in _RUNTIMES or not 0 < timeout_sec <= 60:
            raise ValueError("请检查报告语音后端和超时配置")
        self.engine = engine
        self.device = None
        self.prompt_name = Path(prompt).name
        self.timeout_sec = timeout_sec
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-tts")
        self._process = None
        self._pending = None
        self._ready = False
        # Preserve the venv's executable symlink so Python locates its own pyvenv.cfg.
        executable = Path(python).expanduser()
        self._command = [
            str(resolve_path(executable.parent) / executable.name),
            str(Path(__file__).with_name("tts_worker.py")),
            engine, str(resolve_path(source)), str(resolve_path(model)), str(resolve_path(prompt)),
        ]

    def start(self):
        if self._process is not None:
            return
        env = {key: os.environ[key] for key in ("PATH", "HOME", "SYSTEMROOT", "TEMP", "TMPDIR", "TMP",
                                                "USERPROFILE", "APPDATA", "LOCALAPPDATA", "CUDA_VISIBLE_DEVICES")
               if key in os.environ}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1",
                   PYTORCH_ENABLE_MPS_FALLBACK="1", OMP_NUM_THREADS="6")
        self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, env=env)
        self._pending = self._io.submit(self._process.stdout.readline, 256)

    def wait_ready(self, timeout):
        """Finish loading before the report session opens its microphone."""
        if self._ready:
            return True
        line = self._pending.result(timeout=timeout) if self._pending is not None else b""
        if not line.startswith(b"READY ") or not line.endswith(b"\n"):
            raise ValueError("语音模型初始化失败")
        self.device = line[6:-1].decode("utf-8")
        if not self.device:
            raise ValueError("语音模型未报告计算设备")
        self._pending = None
        self._ready = True
        return True

    @property
    def description(self):
        return f"{self.engine} · {self.prompt_name} · {self.device}"

    def _exchange(self, request):
        proc = self._process
        proc.stdin.write(json.dumps(request, ensure_ascii=False).encode("utf-8") + b"\n")
        proc.stdin.flush()
        header = proc.stdout.read(4)
        if len(header) != 4:
            raise ValueError("语音进程已退出")
        size, = struct.unpack(">I", header)
        if not 0 < size <= 5_000_000:
            raise ValueError("无效音频长度")
        data = proc.stdout.read(size)
        if len(data) != size:
            raise ValueError("音频数据不完整")
        with wave.open(io.BytesIO(data)) as wav:
            frames = wav.getnframes()
            if ((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000)
                    or not frames or len(wav.readframes(frames)) != 2 * frames):
                raise ValueError("无效的语音格式")
        return data

    def synthesize(self, text, tone, rate, cancel):
        if self._process is None or cancel.is_set():
            return None
        if self._pending is not None:
            if not self._pending.done():
                return None
            if self._ready:
                self._pending.result()
                self._pending = None
            else:
                self.wait_ready(timeout=0)
        self._pending = self._io.submit(self._exchange, {"text": text, "tone": tone, "rate": rate})
        deadline = time.monotonic() + self.timeout_sec
        while not cancel.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                audio = self._pending.result(timeout=min(.025, remaining))
            except TimeoutError:
                continue
            self._pending = None
            return audio
        return None

    def close(self):
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        self._io.shutdown(wait=True, cancel_futures=True)
        if proc is not None:
            proc.stdin.close()
            proc.stdout.close()
            self._process = None


def open_review_backend(config, stack):
    """Models load in the background. Missing or unavailable models use the system voice."""
    if not config or config.get("engine", "system") == "system":
        return None
    if config.get("engine") == "moss":
        from .moss_tts import MossBackend

        try:
            backend = MossBackend(**{key: value for key, value in config.items() if key != "engine"})
        except Exception as error:
            raise RuntimeError(f"MOSS 启动失败，请检查本地依赖、模型和参考音频。{error}") from error
        stack.callback(backend.close)
        return backend
    try:
        engine = config["engine"]
        runtime = _RUNTIMES[engine]
        defaults = {
            "python": f"weights/tts/{runtime}-env/" + ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"),
            "source": f"weights/tts/{runtime}",
            "model": f"weights/{engine}",
        }
        backend = LocalReplyBackend(**{**defaults, **config})
        stack.callback(backend.close)
        backend.start()
        print("正在加载报告语音模型，请稍候。", flush=True)
        backend.wait_ready(timeout=30)
        return backend
    except (KeyError, OSError, TypeError, ValueError, TimeoutError):
        logger.warning("报告语音模型无法启动，使用系统音色")
        return None
