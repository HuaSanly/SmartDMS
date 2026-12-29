"""语音库按版本写入，全部音频校验成功后一次性发布目录索引。"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping
from urllib.parse import urlsplit
from uuid import uuid4

from utils import resolve_path

from .reply_speech import mac_reply_wav
from .windows_tts import windows_wav

IDS = tuple(f"{group}{i:02d}" for group, n in zip("ABCDEFG", (10, 5, 5, 5, 3, 3, 1))
            for i in range(1, n + 1))
DEFAULT_TEXTS = Path(__file__).with_name("default_texts.json")
MAX_BYTES = 2_000_000

# 基础动作校验只用于筛掉明显错位的文案，不能替代人工试听和安全审阅。
_ACTIONS = {
    "A05": ("睁", "前"), "A07": ("抬头", "前"), "A06": ("前", "安全", "停", "休息"),
    "D01": ("烟",), "D02": ("烟",), "D03": ("水|饮",), "D04": ("食|吃",),
    "D05": ("操作|驾驶|前方",), "E03": ("停止|不要|请勿|冷静",),
    "F01": ("手机", "前", "安全", "停", "休息"), "F02": ("前", "安全", "停", "休息"),
    "A": ("安全", "停", "休息"), "B": ("手机|电话|通话",),
    "C": ("前|道路|路况|注意力",), "E": ("驾驶|干扰",),
    "F": ("安全", "停", "休息"), "G": ("注意|安全|专心",),
}


def default_texts() -> dict[str, str]:
    """读取固定参考文案，不依赖外部服务或提示词文件。"""
    return parse_texts(DEFAULT_TEXTS.read_text(encoding="utf-8"))


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("语音编号重复")
    return dict(pairs)


def parse_texts(data: str | Mapping) -> dict[str, str]:
    """接受上层提供的成品文案 JSON 字符串或字典，严格核对编号和文本格式。"""
    texts = json.loads(data, object_pairs_hook=_unique) if isinstance(data, str) else dict(data)
    if not isinstance(texts, dict) or set(texts) != set(IDS):
        raise ValueError("文案必须完整包含 32 个固定编号")
    for key, text in texts.items():
        if (not isinstance(text, str) or not 1 <= len(text.strip()) <= 80
                or not re.fullmatch(r"[\u3400-\u9fff，。！？、,.!? ]+", text)
                or not re.search(r"[\u3400-\u9fff]", text)):
            raise ValueError(f"{key} 需要简短的中文纯文本文案")
        actions = _ACTIONS.get(key, _ACTIONS.get(key[0], ()))
        if (any(not re.search(action, text) for action in actions)
                or re.search("急刹|就地停车|原地停车|立即刹车|请闭眼|加速行驶", text)):
            raise ValueError(f"{key} 提醒动作与场景不符，请人工复核")
    return texts


def validate_wav(data: bytes) -> float:
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ValueError("音频为空或过大")
    try:
        with wave.open(io.BytesIO(data)) as f:
            length = f.getnframes()
            if ((f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 24000)
                    or not 2400 <= length <= 24000 * 15):
                raise ValueError("需要 0.1～15 秒、24 kHz、单声道、16 位 PCM WAV")
            pcm = f.readframes(length)
            if len(pcm) != length * 2 or not any(pcm):
                raise ValueError("音频被截断或全静音")
            return round(length / 24000, 3)
    except (wave.Error, EOFError) as exc:
        raise ValueError("WAV 格式无效") from exc


def _audio(source, hosts):
    if isinstance(source, bytes):
        return source
    if isinstance(source, str) and "://" in source:
        import httpx

        url = urlsplit(source)
        if (url.scheme != "https" or not url.hostname or url.hostname not in hosts
                or url.username is not None or url.port not in (None, 443)):
            raise ValueError("音频 URL 必须使用允许的 HTTPS 域名")
        data = bytearray()
        with httpx.stream("GET", source, follow_redirects=False, timeout=10) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(65536):
                data.extend(chunk)
                if len(data) > MAX_BYTES:
                    raise ValueError("音频文件过大")
        return bytes(data)
    with Path(source).open("rb") as f:
        return f.read(MAX_BYTES + 1)


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", value):
        raise ValueError("语音库 ID 仅支持小写字母、数字、下划线和短横线")
    if re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", value):
        raise ValueError("语音库 ID 不能使用 Windows 保留设备名")
    return value


class VoiceLibrary:
    """单进程语音库管理。合成、下载和校验不占用播放锁。"""

    def __init__(self, root="interaction/voice_library", allowed_hosts=()):
        self.root = resolve_path(root).resolve()
        self.hosts = frozenset(allowed_hosts)
        self._lock = threading.RLock()
        self.index = self.root / "index.json"
        data = json.loads(self.index.read_text(encoding="utf-8")) if self.index.is_file() else {"versions": {}}
        if (not isinstance(data, dict) or not isinstance(data.get("versions"), dict)
                or not isinstance(data.get("users", {}), dict)):
            raise ValueError("语音库索引格式无效")
        self._versions = {_name(k): _name(v) for k, v in data.get("versions", {}).items()}
        self._selected = _name(data.get("selected", "default"))
        self._users = {k: _name(v) for k, v in data.get("users", {}).items()}

    def _save(self, versions, selected, users):
        data = {"versions": versions, "selected": selected, "users": users}
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, encoding="utf-8", delete=False) as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(f.name, self.index)
        self._versions, self._selected, self._users = versions, selected, users

    def _path(self, name, version):
        path = (self.root / _name(name) / _name(version)).resolve()
        if path != self.root / name / version:
            raise ValueError("语音库路径超出目录")
        return path

    def install(self, name: str, *, texts=None, audio: Mapping | None = None,
                tts: Callable[[str], bytes] | None = None, voice=None, rate=0,
                update=False, title=None, bootstrap=False, cancelled=None) -> dict:
        """调用方负责审阅文案和音频的语义。默认库仅允许由项目文案首次生成。"""
        name = _name(name)
        if name == "default":
            if not bootstrap or update or audio is not None or tts is not None or texts is not None:
                raise ValueError("默认语音库受保护")
            texts = default_texts()
        with self._lock:
            original = self._versions.get(name)
            if (original is not None) != update:
                raise ValueError("新建时库必须不存在，更新时库必须已存在")
        if audio is not None and tts is not None:
            raise ValueError("请在导入音频和合成语音中选择一种方式")
        if audio is not None and set(audio) != set(IDS):
            raise ValueError("需要 32 条完整音频")
        if audio is None and texts is None:
            raise ValueError("请提供文案或音频")
        texts = parse_texts(texts) if texts is not None else {}
        version = uuid4().hex
        dest = self._path(name, version)
        local_tts = mac_reply_wav if sys.platform == "darwin" else windows_wav
        default_voice = "Tingting" if sys.platform == "darwin" else "windows-auto-zh"
        manifest = {"id": name, "title": title or name, "version": version,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "voice": (voice or default_voice) if audio is None and tts is None else "external",
                    "rate": rate if audio is None and tts is None else None, "clips": {}}
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            for key in IDS:
                if cancelled and cancelled.is_set():
                    raise RuntimeError("语音库任务已取消")
                if audio is not None:
                    data = _audio(audio[key], self.hosts)
                elif tts:
                    data = tts(texts[key])
                else:
                    data = local_tts(texts[key], voice, rate)
                seconds = validate_wav(data)
                (Path(staging) / f"{key}.wav").write_bytes(data)
                manifest["clips"][key] = {"text": texts.get(key), "seconds": seconds,
                                           "sha256": hashlib.sha256(data).hexdigest()}
            (Path(staging) / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            with self._lock:
                if self._versions.get(name) != original:
                    raise RuntimeError("语音库版本已变化")
                os.replace(staging, dest)
                self._save({**self._versions, name: version}, self._selected, self._users)
        return manifest

    def list_voice_libraries(self):
        with self._lock:
            return sorted(self._versions)

    def get_voice_library_info(self, name: str) -> dict:
        """读取已发布版本的元数据及每条音频的编号、文案、时长、校验值。"""
        with self._lock:
            if name not in self._versions:
                raise ValueError("指定的语音库未安装")
            folder = self._path(name, self._versions[name])
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    def get_current_library(self, user_id=None):
        with self._lock:
            name = self._users.get(str(user_id), self._selected) if user_id is not None else self._selected
            return name if name in self._versions else None

    def select_voice_library(self, name, user_id=None):
        with self._lock:
            if name not in self._versions:
                raise ValueError("指定的语音库未安装")
            if user_id is None:
                self._save(self._versions, name, self._users)
            else:
                self._save(self._versions, self._selected, {**self._users, str(user_id): name})

    def restore_default_library(self, user_id=None):
        self.select_voice_library("default", user_id)

    def delete_voice_library(self, name):
        with self._lock:
            if name == "default" or name == self._selected or name in self._users.values():
                raise ValueError("不能删除默认库或仍在使用的语音库")
            versions = dict(self._versions)
            versions.pop(name)
            self._save(versions, self._selected, self._users)
            # 只清理本模块创建的编号文件，保留同目录下其他用户文件。
            for folder in (self.root / _name(name)).iterdir():
                if not re.fullmatch("[0-9a-f]{32}", folder.name) or folder.is_symlink():
                    continue
                folder = self._path(name, folder.name)
                for filename in ["manifest.json", *(f"{key}.wav" for key in IDS)]:
                    (folder / filename).unlink(missing_ok=True)
                if not any(folder.iterdir()):
                    folder.rmdir()

    def resolve_clip(self, key, user_id=None, *, preview=None):
        """提醒可回退到默认同编号或 G01。试听只读取指定库，避免用户听到错误版本。"""
        if key not in IDS:
            raise ValueError("语音编号无效")
        with self._lock:
            selected = self.get_current_library(user_id) if preview is None else preview
            versions = self._versions
        choices = [(selected, key)]
        if preview is None:
            choices.extend([("default", key), ("default", "G01")])
        for name, code in dict.fromkeys(choices):
            if name not in versions:
                continue
            try:
                folder = self._path(name, versions[name])
                manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                data = _audio(folder / f"{code}.wav", ())
                if hashlib.sha256(data).hexdigest() == manifest["clips"][code]["sha256"]:
                    validate_wav(data)
                    return name, code, data
            except (OSError, ValueError, KeyError, TypeError):
                continue
        if preview is not None:
            raise FileNotFoundError(f"无法试听语音库 {preview} 的 {key}，请检查该音频")
        raise FileNotFoundError(f"没有可用的本地语音 {key}，请先安装默认库或导入完整的语音库")
