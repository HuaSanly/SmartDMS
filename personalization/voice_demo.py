"""Small, focus-scoped push-to-talk window for the recorded SmartDMS trip."""
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from interaction.generation import REMINDERS
from interaction.deepseek import DeepSeekSpeech
from interaction.driver_questions import answer_question
from interaction.live_speech import CachedSpeechSink, WindowsAudio
from interaction.voice_turn import PriorityReminders, VoiceTurns
from interaction.windows_voice import MAX_SECONDS, Microphone, WindowsSpeech
from .context import build_context


class VoiceDemo:
    def __init__(self, device=None, *, cloud=None, cloud_asr=False):
        self.speech = WindowsSpeech()
        self.risk_audio = WindowsAudio()
        question_speech = DeepSeekSpeech(cloud.client, self.speech) if cloud_asr else self.speech
        self.turns = VoiceTurns(question_speech, WindowsAudio(), risk_playing=self.risk_playing,
                                answer=cloud.answer if cloud else answer_question)
        self.privacy_text = ("松开后将本次录音发给 DeepSeek 转写，再发送问题文字与状态摘要。回答在本机播报。" if cloud_asr else
                             "本机转写。将问题文字与相关状态摘要发给 DeepSeek。" if cloud else
                             "本机转写与回答。")
        self.mic = Microphone(device)
        self.events = SimpleQueue()
        self.exit = Event()
        self.token = None
        self.started = 0
        self.held = False
        self.last_sync = None

    def risk_playing(self):
        channel = self.risk_audio.channel
        return channel is not None and channel.get_busy()

    def audio_sink(self, clips, voice_style):
        for phrase in REMINDERS.values():
            if (phrase, voice_style) not in clips and (phrase, "default") not in clips:
                try:
                    clips[(phrase, voice_style)] = self.speech.synthesize(phrase, voice_style)
                except Exception:
                    self.events.put(("status", "中文语音初始化失败，风险提醒将使用提示音。"))
                    break
        return PriorityReminders(self.turns, CachedSpeechSink(clips, self.risk_audio))

    def sync(self, memory, state, *, final=False):
        snap = memory.snapshot
        prior = self.last_sync
        key = (snap.session.session_id, snap.risk_level)
        if final or prior is None or key != prior[0] or snap.frame.timestamp - prior[1] >= .25:
            current = build_context(memory)
            metadata = state.get("driver_information")
            self.turns.update(snap.session.session_id, snap.risk_level, context=current,
                              upstream=metadata if isinstance(metadata, dict) else None,
                              style=snap.profile.voice_style if snap.profile else "default")
            self.last_sync = key, snap.frame.timestamp
            label = {0: "正常", 1: "一级预警", 2: "二级干预"}.get(snap.risk_level, "未知")
            identity = "已验证" if snap.profile else "匿名"
            self.events.put(("frame", f"帧 {snap.frame.frame_id}　身份 {identity}　上游风险 {label}"))

    def finished(self):
        self.events.put(("frame", "录像已结束 · 可依据最后一帧和已记录历史继续提问"))
        self.exit.wait()

    def show(self, run_trip):
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        root.title("SmartDMS 本地语音问答")
        root.minsize(620, 295)
        panel = ttk.Frame(root, padding=20)
        panel.pack(fill="both", expand=True)
        frame_label = tk.StringVar(value="正在准备录像和本地语音")
        status = tk.StringVar(value="等待当前驾驶状态")
        transcript = tk.StringVar(value="")
        ttk.Label(panel, textvariable=frame_label).pack(anchor="w")
        ttk.Label(panel, textvariable=status, wraplength=560).pack(anchor="w", pady=8)
        ttk.Label(panel, text=self.privacy_text, wraplength=560).pack(anchor="w")
        button = ttk.Button(panel, text="按住空格或鼠标说话，松开发送", takefocus=False)
        button.pack(anchor="w", pady=10)
        ttk.Label(panel, text="试问：当前风险状态　刚才为什么提醒　查看驾驶历史　上游有什么提示",
                  wraplength=560).pack(anchor="w")
        ttk.Label(panel, textvariable=transcript, wraplength=560).pack(anchor="w", pady=15)

        def press(_event):
            if self.held:
                return "break"
            self.held = True
            token = self.turns.begin()
            if token is None:
                status.set("请等待驾驶状态、风险提醒或上一轮问答结束。")
                return "break"
            try:
                self.mic.start()
            except Exception:
                status.set("无法打开麦克风，请检查输入设备和 Windows 麦克风权限。")
                return "break"
            self.token, self.started = token, monotonic()
            transcript.set("")
            status.set("录音中，松开发送，最长八秒。")
            return "break"

        def stop(send):
            token, self.token = self.token, None
            if token is None:
                return
            wav = self.mic.stop()
            if send and wav and self.turns.submit(token, wav):
                status.set("正在本地识别和生成语音回答。")
            elif send and not wav:
                status.set("录音太短，请重试。")

        def release(_event):
            self.held = False
            stop(True)
            return "break"

        def focus_out(_event):
            self.held = False
            stop(False)

        errors = []

        def run():
            try:
                run_trip(self)
            except Exception as error:
                errors.append(error)
                self.events.put(("status", f"回放失败（{type(error).__name__}）。详情见终端。"))

        def poll():
            if self.token is not None:
                if not self.turns.valid(self.token):
                    stop(False)
                elif monotonic() - self.started >= MAX_SECONDS:
                    stop(True)
            for queue in (self.events, self.turns.messages):
                while True:
                    try:
                        kind, value = queue.get_nowait()
                    except Empty:
                        break
                    if kind == "frame":
                        frame_label.set(value)
                    elif kind in ("transcript", "answer"):
                        question, answer = value
                        transcript.set(f"识别：{question}\n回答：{answer}")
                        status.set("已交接中文语音。" if kind == "answer" else "正在合成中文语音。")
                    else:
                        if kind == "reset":
                            transcript.set("")
                        status.set(value)
            root.after(60, poll)

        def close():
            stop(False)
            self.exit.set()
            root.destroy()

        root.bind("<KeyPress-space>", press)
        root.bind("<KeyRelease-space>", release)
        root.bind("<FocusOut>", focus_out)
        button.bind("<ButtonPress-1>", press)
        button.bind("<ButtonRelease-1>", release)
        root.protocol("WM_DELETE_WINDOW", close)
        root.focus_set()
        worker = Thread(target=run, name="smartdms-video")
        worker.start()
        root.after(60, poll)
        try:
            root.mainloop()
        finally:
            self.exit.set()
            worker.join()
            self.turns.close()
        if errors:
            raise errors[0]
