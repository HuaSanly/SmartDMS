"""单播放线程。主循环只提交或撤销任务，不等待设备、网络、合成或磁盘。"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from utils import get_logger

from .dialogue.llm_bridge import LLMBridge
from .dialogue.manager import DialogueManager
from .dialogue.microphone import list_microphones
from .library import IDS, VoiceLibrary, default_texts
from .player import PygamePlayer, StreamingAudio
from .reply_speech import mac_reply_wav
from .reply_tone import TONE_OPENINGS
from .windows_tts import list_windows_voices, windows_wav

logger = get_logger(__name__)

COOLDOWNS = {"eyes": 5, "nod": 8, "interference": 10, "conflict": 10, "severe": 20,
             "fatigue": 60, "phone": 15, "call": 20, "distraction": 10,
             "smoking": 30, "eating": 30, "drinking": 30, "general": 15}

_FOLLOW_UP = {
    "phone": "刚才检测到用手机。有急事可以安全停车后再处理。",
    "call": "刚才检测到通话。需要继续的话，请先安全停车。",
    "distraction": "刚才有些分心。别着急，留意前方路况。",
    "eyes": "刚才检测到闭眼。困了请安全停车休息。",
    "nod": "刚才检测到低头闭眼。困了请安全停车休息。",
    "fatigue": "刚才有疲劳迹象。困了请安全停车休息。",
    "severe": "刚才有疲劳迹象。请尽快安全停车休息。",
    "fatigue_and_phone": "刚才检测到疲劳和使用手机。请找安全地点停车休息，再处理手机上的事情。",
    "fatigue_and_distraction": "刚才检测到疲劳和分心。请留意前方路况，找安全地点停车休息。",
}


@dataclass
class _FollowUp:
    event_id: str
    category: str
    user: Any
    kind: str
    played: bool = False
    sent: bool = False
    awaiting_answer: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)


def _reply_key(request_id: Any) -> str:
    """同一时钟刻度内可收到多条回复，仅按调用方提供的编号去重。"""
    return str(request_id) if request_id is not None else f"reply-{uuid4().hex}"


@dataclass
class _Job:
    source: str
    code: str
    priority: int
    expires: float
    category: str
    user: Any = None
    audio: bytes | str | Path | StreamingAudio | None = None
    managed: bool = False
    preview: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    event_id: str | None = None
    playback_id: str | None = None

    def status(self, state):
        result = {"id": self.code, "source": self.source, "library": None, "status": state}
        if self.event_id is not None:
            result.update(event_id=self.event_id, playback_id=self.playback_id)
        return result


class VoiceManager:
    """一个进程内使用一个管理器。音频库更新和个性化合成由独立的后台任务完成。"""

    def __init__(self, config: Mapping[str, Any] | None = None, *, player=None, library=None,
                 clock=time.monotonic, reply_tts=None):
        cfg = dict(config or {})
        self.library = library or VoiceLibrary(cfg.get("library_root", "interaction/voice_library"),
                                               cfg.get("allowed_audio_hosts", ()))
        self.cooldowns = {**COOLDOWNS, **(cfg.get("cooldown_sec") or {})}
        self.capacity = int(cfg.get("queue_size", 12))
        self.local_ttl = float(cfg.get("local_ttl_sec", 3))
        self.llm_ttl = float(cfg.get("llm_ttl_sec", 20))
        self.retry_sec = float(cfg.get("retry_sec", 2))
        self.voice = cfg.get("tts_voice")
        self.rate = cfg.get("tts_rate", 0)
        self.reply_tts = reply_tts
        if (self.capacity < 1 or any(not isfinite(t) or t <= 0
                for t in (self.local_ttl, self.llm_ttl, self.retry_sec, *self.cooldowns.values()))):
            raise ValueError("语音队列和时长参数必须为正值")
        self._player = player or PygamePlayer()
        self._clock = clock
        self._cv = threading.Condition()
        self._jobs: list[_Job] = []
        self._current: _Job | None = None
        self._status = None
        self._completed = deque()
        self._last_job = None
        self._continuous = None
        self._last: dict[str, tuple[float, int]] = {}
        self._failed_at: dict[str, float] = {}
        self._danger = False
        self._assist_enabled = cfg.get("post_alert_assist") is True
        self._assist = None
        self._preparing: set[tuple[int, str]] = set()
        self._generation = 0
        self._closed = threading.Event()
        self._reply_outcome = None
        try:
            self.dialogue = DialogueManager(self, cfg.get("dialogue"))
        except (ValueError, TypeError) as error:
            logger.warning("语音对话配置无效，已关闭对话，保留本地提醒。%s", error)
            self.dialogue = DialogueManager(self, {"enabled": False})
            self.dialogue.data.update(state="ERROR", last_error=str(error))
        if library is None and not self.library.list_voice_libraries():
            logger.warning("本地语音库为空，请生成默认库或导入 32 条 WAV。风险判断继续运行")
        self._work = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dms-prepare")
        self._thread = threading.Thread(target=self._run, name="dms-playback", daemon=True)
        self._thread.start()

    def _enqueue(self, job):
        """调用方持有条件锁。相同优先级先进先出，满队列时先淘汰最低优先级。"""
        if self._closed.is_set() or (job.source != "local" and self._danger):
            return False
        now = self._clock()
        self._jobs = [x for x in self._jobs if x.expires > now and not x.cancel.is_set()]
        current = self._current
        if any(x and not x.cancel.is_set() and x.source == job.source and x.category == job.category
               and x.priority <= job.priority for x in [current, *self._jobs]):
            return False
        self._jobs = [x for x in self._jobs if (x.source, x.category) != (job.source, job.category)]
        if len(self._jobs) >= self.capacity:
            if self._jobs[-1].priority <= job.priority:
                return False
            self._jobs.pop()
        self._jobs.append(job)
        self._jobs.sort(key=lambda x: x.priority)
        if current and job.source == "local" and job.priority < current.priority:
            current.cancel.set()
        self._cv.notify()
        return True

    def play_local_voice(self, voice_id, *, category=None, priority=5, user_id=None,
                         repeat_id=None, managed=False, event_id=None):
        if voice_id not in IDS or (repeat_id is not None and repeat_id not in IDS):
            raise ValueError("未知语音编号")
        category = category or voice_id
        with self._cv:
            now = self._clock()
            last = self._last.get(category)
            code = voice_id
            if last and priority >= last[1]:
                if now - last[0] < self.cooldowns.get(category, self.cooldowns["general"]):
                    return False
                if not managed or self._continuous == category:
                    code = repeat_id or voice_id
            if now - self._failed_at.get(code, float("-inf")) < self.retry_sec:
                return False
            return self._enqueue(_Job("local", code, priority, now + self.local_ttl, category,
                                      user=user_id, managed=managed, event_id=event_id,
                                      playback_id=uuid4().hex if event_id else None))

    def preview_voice(self, name: str, voice_id: str) -> bool:
        """试听指定库中的一条音频，不切换语音库，不影响正式提醒冷却。"""
        if voice_id not in IDS or not name:
            raise ValueError("请指定语音库和正确的语音编号")
        with self._cv:
            if self._danger:
                return False
            self.stop_preview()
            return self._enqueue(_Job("preview", voice_id, 8, self._clock() + self.local_ttl,
                                      "preview", preview=name))

    def stop_preview(self) -> None:
        """仅停止试听，不能中止驾驶提醒。"""
        with self._cv:
            self._jobs = [job for job in self._jobs if job.source != "preview"]
            if self._current and self._current.source == "preview":
                self._current.cancel.set()

    def play_llm_voice(self, audio, *, request_id=None, driving=False):
        """输入已合成的音频字节或可信本地路径。普通聊天排在驾驶相关对话之后。"""
        if not isinstance(audio, (bytes, str, Path)):
            raise TypeError("LLM 语音需提供音频字节或文件路径")
        with self._cv:
            key = _reply_key(request_id)
            return self._enqueue(_Job("llm", key, 9 if driving else 10, self._clock() + self.llm_ttl,
                                      key, audio=audio))

    def play_llm_text(self, text, *, tts=None, request_id=None, driving=False, cancel_event=None):
        """后台合成单条对话，换人、超时或进入危险状态时丢弃过期回答。"""
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
            raise ValueError("需要 1～500 字的对话文本")

        cancel = cancel_event or threading.Event()

        def prepare():
            with self._cv:
                if cancel.is_set() or self._danger or self._generation != generation or self._clock() >= deadline:
                    return False
            track = getattr(self._player, "synthesis_timing", None)
            if track:
                track("start")
            audio = tts(text) if tts else windows_wav(text, self.voice, self.rate)
            if track:
                track("ready")
            with self._cv:
                if cancel.is_set() or generation != self._generation or self._clock() >= deadline:
                    return False
                if cancel is self.dialogue.cancelled:
                    self._reply_outcome = None
                return self._enqueue(_Job("llm", key, 9 if driving else 10, deadline, key,
                                          audio=audio, cancel=cancel))

        def release(_):
            with self._cv:
                self._preparing.discard(pending)

        with self._cv:
            generation = self._generation
            deadline = self._clock() + self.llm_ttl
            key = _reply_key(request_id)
            pending = (generation, key)
            if (self._danger or self._closed.is_set() or pending in self._preparing
                    or len(self._preparing) >= self.capacity):
                rejected = Future()
                rejected.set_result(False)
                return rejected
            self._preparing.add(pending)
            future = self._work.submit(prepare)
            future.add_done_callback(release)
            return future

    def _clear_assist(self):
        if self._assist is not None:
            self._assist.cancel.set()
            self._assist = None

    def _follow_up(self, state, user_id):
        """Called under the playback lock, once per frame after the risk update."""
        risk = state.get("risk_level")
        events = state.get("active_events") or []
        pending = self._assist
        if pending and (pending.user != user_id or risk not in (0, 1, 2) or
                        (pending.sent and risk != 0)):
            self._clear_assist()
            pending = None
        if risk in (1, 2) and events:
            event = events[0]
            category = event.get("category")
            key = event.get("archive_event_id")
            if pending and (pending.category != category or (key and pending.event_id != key)):
                self._clear_assist()
                pending = None
            if risk == 2 and event.get("voice_id") and pending is None:
                self._assist = _FollowUp(key or uuid4().hex, category, user_id, event.get("type", category))
        if risk == 0 and pending and pending.played and not pending.sent:
            pending.sent = True
            text = _FOLLOW_UP.get(pending.kind) or _FOLLOW_UP.get(
                pending.category, "刚才有一条驾驶风险提醒。请继续留意前方路况。")
            profile = state.get("profile")
            style = profile.get("dialogue_style", profile.get("voice_style")) if isinstance(profile, Mapping) else None
            if style in ("calm", "supportive", "reassuring"):
                text = TONE_OPENINGS[style] + text
            if self.dialogue.bridge is not None and self.dialogue.data["state"] in ("IDLE", "PAUSED", "RESETTING"):
                text += "要我解释吗？"
                pending.awaiting_answer = True
            self.play_llm_text(text, request_id="assist-" + pending.event_id, driving=True,
                               cancel_event=pending.cancel, tts=mac_reply_wav if sys.platform == "darwin" else None)

    def follow_up_question(self, text):
        with self._cv:
            pending = self._assist
            if (pending and pending.awaiting_answer and self._last_job
                    and self._last_job.cancel is pending.cancel and not pending.cancel.is_set()):
                pending.awaiting_answer = False
                if text.strip(" 。！？,.!?") in ("好", "好的", "要", "需要", "可以", "说说吧", "解释一下", "为什么"):
                    return "刚才为什么提醒我"
            return text

    def sync_risk(self, state, user_id=None):
        """每帧调用，包括无事件帧。只接收当前最高优先级的本地危险提示。"""
        danger = state.get("risk_level") == 2
        events = state.get("active_events") or []
        event = events[0] if danger and events else None
        category = event["category"] if event else None
        with self._cv:
            if danger and not self._danger:
                self._generation += 1
                if self._current and self._current.source != "local":
                    self._current.cancel.set()
            self._danger = danger
            self.dialogue.sync(danger, user_id)
            profile = state.get("profile")
            preferences = profile.get("extra_params") if isinstance(profile, Mapping) else None
            if not isinstance(preferences, Mapping):
                preferences = {}
            if self._assist_enabled and preferences.get("post_alert_assist", True):
                self._follow_up(state, user_id)
            elif self._assist is not None:
                self._clear_assist()
            cached = (state.get("behavior_observation") or {}).get("cached", False)
            keep_cached = cached and danger and category is None and bool(
                (state.get("llm_summary") or {}).get("behaviors"))
            self._jobs = [x for x in self._jobs if not (danger and x.source != "local")
                          and (not x.managed or x.category == category or keep_cached)]
            if self._current and self._current.managed and self._current.category != category and not keep_cached:
                if not self._status or self._status["status"] != "playing":
                    self._current.cancel.set()
            if (self._last_job and self._last_job.managed and not self._current and not keep_cached
                    and self._last_job.category != category):
                self._status = None
            if event and event.get("voice_id"):
                event_id = event.get("archive_event_id")
                if self._assist is not None:
                    event_id = self._assist.event_id
                self.play_local_voice(event["voice_id"], category=category, priority=event["priority"],
                                      repeat_id=event.get("repeat_id"), user_id=user_id, managed=True, event_id=event_id)
            if not keep_cached:
                self._continuous = category
            # 已播完的提醒只上报一次，事件消失或下一条入队都不能覆盖它。
            if self._completed:
                status = self._completed.popleft()
                if self._status is status:
                    self._status = {**status, "status": "cooldown"}
                return status
            status = self.get_playback_status()
            if status and status["source"] == "preview":
                return None
            if status and status["status"] in ("played", "failed") and not self._last_job.managed:
                self._status = None
            return status

    def _run(self):
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._jobs or self._closed.is_set())
                    if self._closed.is_set():
                        return
                    job = self._jobs.pop(0)
                    if job.cancel.is_set() or job.expires <= self._clock():
                        continue
                    self._current = job
                    self._status = job.status("queued")
                status = job.status("playing")
                try:
                    if job.source == "preview":
                        status["library"] = job.preview
                        _, _, audio = self.library.resolve_clip(job.code, preview=job.preview)
                    elif job.source == "local":
                        name, actual, audio = self.library.resolve_clip(job.code, job.user)
                        status.update(library=name, id=actual)
                    else:
                        audio = job.audio if isinstance(job.audio, (bytes, StreamingAudio)) else Path(job.audio).read_bytes()
                    with self._cv:
                        if job.cancel.is_set() or self._clock() >= job.expires:
                            continue
                        self._status = status.copy()
                        self.dialogue.output_started()
                    self._player.play(audio, job.cancel)
                    status["status"] = "played"
                except Exception:
                    logger.exception("语音 %s 播放失败", job.code)
                    status["status"] = "failed"
                finally:
                    with self._cv:
                        self._current = None
                        if self.dialogue.playing:
                            self.dialogue.output_finished()
                        if job.cancel is self.dialogue.cancelled:
                            self._reply_outcome = status["status"]
                        if not job.cancel.is_set() and status["status"] != "playing":
                            self._status = status
                            job.audio = None
                            self._last_job = job
                            if job.source == "local":
                                if status["status"] == "played":
                                    if job.managed:
                                        self._completed.append(status)
                                        if self._assist and self._assist.event_id == job.event_id:
                                            self._assist.played = True
                                    self._last[job.category] = (self._clock(), job.priority)
                                    self._failed_at.pop(job.code, None)
                                else:
                                    self._failed_at[job.code] = self._clock()
                        else:
                            self._status = None
                        self._cv.notify_all()
        finally:
            self._player.close()

    def _has_reply(self, cancel):
        return any(job and job.cancel is cancel for job in (self._current, *self._jobs))

    def set_llm_bridge(self, bridge: LLMBridge | None):
        self.dialogue.set_bridge(bridge)

    def start_dialogue(self) -> Future:
        return self.dialogue.start()

    def stop_dialogue(self) -> Future:
        return self.dialogue.stop()

    def cancel_dialogue(self):
        self.dialogue.cancel(active_only=True)

    def set_wake_words(self, words):
        self.dialogue.set_words(words)

    def list_microphones(self) -> Future:
        return self._work.submit(list_microphones)

    def select_microphone(self, device_id):
        self.dialogue.select_device(device_id)

    def get_dialogue_status(self):
        return self.dialogue.status()

    def get_partial_text(self):
        return self.dialogue.status()["partial_text"]

    def get_final_text(self):
        return self.dialogue.status()["final_text"]

    def get_reply_text(self):
        return self.dialogue.status()["reply_text"]

    def get_playback_status(self):
        with self._cv:
            if self._jobs and (not self._current or self._current.cancel.is_set()):
                job = self._jobs[0]
                return job.status("queued")
            return self._status.copy() if self._status else None

    def finish_playing_reply(self, timeout: float = 10.0) -> str | None:
        """Wait only for the current ordinary reply at shutdown, never for queued work."""
        with self._cv:
            job = self._current
            if not job or job.source != "llm" or not self._status or self._status["status"] != "playing":
                return None
            if not self._cv.wait_for(lambda: self._current is not job, timeout):
                job.cancel.set()
                return "timeout"
            if self._last_job is not job or not self._status:
                return "cancelled"
            return self._status["status"]

    def stop_voice(self):
        with self._cv:
            self._clear_assist()
            self.dialogue.cancel()
            self._generation += 1
            self._jobs.clear()
            self._completed.clear()
            if self._current:
                self._current.cancel.set()
            self._status = self._last_job = None
            self._cv.notify_all()

    def reset(self):
        with self._cv:
            self.stop_voice()
            self._last.clear()
            self._failed_at.clear()
            self._continuous = None
            self._danger = False
            self.dialogue.sync(False, None)

    def list_system_voices(self) -> Future:
        """后台枚举 Windows 音色，UI 可用返回的 id 创建语音库。"""
        return self._work.submit(list_windows_voices)

    def _install(self, name, update, *, texts=None, audio=None, tts=None, voice=None, rate=None,
                 title=None, bootstrap=False):
        if isinstance(audio, (str, Path)):
            folder = Path(audio)
            if not folder.is_dir():
                raise ValueError("请选择包含 32 条 WAV 的目录")
            audio = {key: folder / f"{key}.wav" for key in IDS}
        if not bootstrap and not update and texts is None and audio is None:
            texts = default_texts()
        return self.library.install(
            name, update=update, texts=texts, audio=audio, tts=tts, title=title,
            voice=self.voice if voice is None else voice, rate=self.rate if rate is None else rate,
            bootstrap=bootstrap, cancelled=self._closed,
        )

    def create_default_library(self, *, voice=None, rate=None) -> Future:
        """首次安装受保护的默认库。"""
        return self._work.submit(self._install, "default", False, bootstrap=True,
                                 voice=voice, rate=rate, title="默认普通话")

    def create_voice_library(self, name: str, *, texts=None, voice=None, rate=None,
                             title=None, tts=None, audio=None) -> Future:
        """新建自定义库。省略文案时使用项目的固定 32 条参考文案。"""
        return self._work.submit(self._install, name, False, texts=texts, voice=voice,
                                 rate=rate, title=title, tts=tts, audio=audio)

    def update_voice_library(self, name: str, *, texts=None, voice=None, rate=None,
                             title=None, tts=None, audio=None) -> Future:
        """用外部成品文案或音频更新已有自定义库。"""
        return self._work.submit(self._install, name, True, texts=texts, voice=voice,
                                 rate=rate, title=title, tts=tts, audio=audio)

    def import_voice_library(self, name: str, source: str | Path | Mapping, *,
                             update=False, title=None, texts=None) -> Future:
        """从文件夹或 32 个编号到音频的映射导入，跳过语音合成。"""
        if not isinstance(source, (str, Path, Mapping)) or not source:
            raise ValueError("请选择 WAV 目录或提供完整的音频映射")
        return self._work.submit(self._install, name, update, audio=source, title=title, texts=texts)

    def get_voice_library_info(self, name: str) -> Future:
        return self._work.submit(self.library.get_voice_library_info, name)

    def list_voice_libraries(self):
        return self.library.list_voice_libraries()

    def select_voice_library(self, name, user_id=None):
        self.library.select_voice_library(name, user_id)

    def get_current_library(self, user_id=None):
        return self.library.get_current_library(user_id)

    def restore_default_library(self, user_id=None):
        self.library.restore_default_library(user_id)

    def delete_voice_library(self, name):
        self.library.delete_voice_library(name)

    def close(self):
        with self._cv:
            self._closed.set()
            self.reset()
        self.dialogue.close()
        self._thread.join(timeout=3)
        self._work.shutdown(wait=True, cancel_futures=True)
