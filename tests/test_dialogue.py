"""本地语音对话回归。无麦克风、无音频外放、无网络。"""

from __future__ import annotations

import importlib.util
import queue
import threading
import time
import unittest
import wave
from unittest.mock import Mock, patch

import numpy as np

from interaction import VoiceManager
from interaction.dialogue.config import DialogueConfig
from interaction.dialogue.microphone import Microphone
from interaction.dialogue.wake_word import check_words
from utils import load_params, resolve_path


class AudioInput:
    rate = 16000

    def __init__(self, cfg, device):
        self.device = device
        self.blocks = queue.Queue()
        self.accepting = self.closed = False

    def listen(self, enabled):
        self.accepting = enabled

    def read(self):
        try:
            return self.blocks.get(timeout=.005)
        except queue.Empty:
            return None

    def close(self):
        self.closed = True


class Detector:
    def __init__(self, cfg, words):
        self.words = words

    def reset(self):
        pass

    def accept(self, audio, rate):
        if audio == "wake":
            return self.words[0], []


class ASR:
    def __init__(self, cfg):
        pass

    def start(self):
        pass

    def accept(self, audio, rate):
        return audio


class Bridge:
    def __init__(self):
        self.requests, self.cancelled = [], []
        self.polls = 0
        self.reply = None

    def submit_text(self, request):
        self.requests.append(request)
        return request["request_id"]

    def poll_reply(self, request_id):
        self.polls += 1
        if self.reply is None:
            return {"request_id": request_id, "status": "pending"}
        return {"request_id": request_id, **self.reply}

    def cancel_request(self, request_id):
        self.cancelled.append(request_id)


class Player:
    def __init__(self):
        self.starts = queue.Queue()
        self.release = threading.Event()

    def play(self, data, cancel):
        self.starts.put(data)
        while not self.release.wait(.002):
            if cancel.is_set():
                return

    def close(self):
        self.release.set()


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.inputs = []

        def create_mic(cfg, device):
            self.inputs.append(AudioInput(cfg, device))
            return self.inputs[-1]

        for name, value in (("WakeWordDetector", Detector), ("StreamingASR", ASR),
                            ("Microphone", create_mic)):
            p = patch(f"interaction.dialogue.manager.{name}", value)
            p.start()
            self.addCleanup(p.stop)
        self.synth = Mock(return_value=b"answer")
        p = patch("interaction.voice_manager.windows_wav", self.synth)
        p.start()
        self.addCleanup(p.stop)
        lib = Mock()
        lib.resolve_clip.return_value = ("default", "A05", b"warning")
        self.player = Player()
        self.bridge = Bridge()
        self.manager = VoiceManager({"dialogue": {"echo_guard_sec": .04, "poll_sec": .01,
                                                 "reply_timeout_sec": .45}},
                                    player=self.player, library=lib)
        self.addCleanup(self.manager.close)
        self.manager.sync_risk({"risk_level": 0}, "driver")
        self.manager.set_llm_bridge(self.bridge)
        self.assertEqual(self.manager.get_dialogue_status()["state"], "STOPPED")
        self.assertFalse(self.inputs)
        self.manager.start_dialogue().result(2)

    def wait(self, test, timeout=2):
        end = time.monotonic() + timeout
        while not test():
            if time.monotonic() >= end:
                self.fail(f"对话状态未到达预期 {self.manager.get_dialogue_status()}")
            time.sleep(.002)

    def state(self, value):
        self.wait(lambda: self.manager.get_dialogue_status()["state"] == value)

    def feed(self, *blocks):
        for block in blocks:
            self.inputs[-1].blocks.put(block)

    def ask(self):
        self.feed("wake", ("我现在", False), ("我现在累不累", True))
        self.state("WAITING_LLM")
        return self.bridge.requests[-1]

    def danger(self):
        self.manager.sync_risk({"risk_level": 2, "active_events": [
            {"voice_id": "A05", "category": "eyes", "priority": 1, "repeat_id": None}]}, "driver")

    def test_emotion_is_local_to_the_turn_and_self_report_takes_priority(self):
        from dataclasses import replace

        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = replace(self.manager.dialogue.cfg, emotion_enabled=True)
        with (patch("interaction.dialogue.manager.load_model", return_value=object()),
              patch("interaction.dialogue.manager.infer_emotion", return_value="happy") as infer,
              patch.object(ASR, "accept", side_effect=[("报告", True), ("我有点紧张，为什么提醒我？", True)])):
            self.manager.start_dialogue().result(2)
            self.state("IDLE")
            self.feed("wake", np.zeros(16000, dtype=np.float32))
            self.state("WAITING_LLM")
            self.assertEqual(self.bridge.requests[-1]["emotion"], "happy")
            self.assertEqual(infer.call_args.args[1][0].size, 16000)
            self.manager.cancel_dialogue()
            self.state("IDLE")
            self.assertIsNone(self.manager.get_dialogue_status()["emotion"])
            self.feed("wake", np.zeros(16000, dtype=np.float32))
            self.state("WAITING_LLM")
            self.assertEqual(self.bridge.requests[-1]["emotion"], "anxious")
            self.assertEqual(set(self.bridge.requests[-1]), {"request_id", "user_id", "text", "emotion"})

    def test_slow_emotion_does_not_delay_or_contaminate_next_turn(self):
        from dataclasses import replace

        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def slow(*args):
            started.set()
            release.wait(2)
            return "happy"

        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = replace(self.manager.dialogue.cfg, emotion_enabled=True,
                                            emotion_timeout_sec=.08)
        with (patch("interaction.dialogue.manager.load_model", return_value=object()),
              patch("interaction.dialogue.manager.infer_emotion", side_effect=slow) as infer,
              patch.object(ASR, "accept", return_value=("报告", True))):
            self.manager.start_dialogue().result(2)
            self.state("IDLE")
            self.feed("wake", np.zeros(16000, dtype=np.float32))
            self.assertTrue(started.wait(1))
            self.state("WAITING_LLM")
            self.assertNotIn("emotion", self.bridge.requests[-1])
            self.manager.cancel_dialogue()
            self.state("IDLE")
            self.feed("wake", np.zeros(16000, dtype=np.float32))
            self.state("WAITING_LLM")
            self.assertEqual(len(self.bridge.requests), 2)
            self.assertNotIn("emotion", self.bridge.requests[-1])
            infer.assert_called_once()
            release.set()
            self.wait(self.manager.dialogue._emotion_inflight.done)
            self.assertIsNone(self.manager.get_dialogue_status()["emotion"])

    def test_emotion_analysis_is_cancelled_by_switch_or_playback(self):
        from dataclasses import replace

        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = replace(self.manager.dialogue.cfg, emotion_enabled=True)
        with (patch("interaction.dialogue.manager.load_model", return_value=object()),
              patch("interaction.dialogue.manager.infer_emotion") as infer,
              patch.object(ASR, "accept", return_value=("报告", True))):
            self.manager.start_dialogue().result(2)
            for action in ("switch", "playback", "danger"):
                with self.subTest(action=action):
                    release = threading.Event()
                    self.addCleanup(release.set)

                    def delayed(*args):
                        release.wait(2)
                        return "sad"

                    infer.side_effect = delayed
                    self.state("IDLE")
                    self.feed("wake", np.zeros(16000, dtype=np.float32))
                    self.state("ANALYZING")
                    if action == "switch":
                        self.manager.sync_risk({"risk_level": 0}, "other")
                    elif action == "playback":
                        self.manager.play_llm_voice(b"other audio")
                    else:
                        self.danger()
                    if action != "switch":
                        expected = b"warning" if action == "danger" else b"other audio"
                        self.assertEqual(self.player.starts.get(timeout=1), expected)
                        self.state("PAUSED")
                    release.set()
                    self.wait(self.manager.dialogue._emotion_inflight.done)
                    self.assertFalse(self.bridge.requests)
                    self.assertIsNone(self.manager.get_dialogue_status()["emotion"])
                    self.player.release.set()
                    self.state("PAUSED" if action == "danger" else "IDLE")
                    self.player.release.clear()

    def test_wake_tail_does_not_submit_before_the_question(self):
        self.feed("wake", ("我小安", True), ("我的个人基线是多少", True))
        self.state("WAITING_LLM")
        self.assertEqual([r["text"] for r in self.bridge.requests], ["我的个人基线是多少"])

    def test_wake_tail_retry_is_bounded(self):
        self.feed("wake", ("小安", True), ("小安", True))
        self.state("WAITING_LLM")
        self.assertEqual([r["text"] for r in self.bridge.requests], ["小安"])

    def test_cloud_vad_does_not_count_buffered_wake_tail_as_speech(self):
        from dataclasses import replace
        from concurrent.futures import Future

        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = replace(self.manager.dialogue.cfg, cloud_vad=True)
        tail = np.full(12800, .2, dtype=np.float32)
        sent = []

        def schedule(blocks, rate):
            sent.append(len(blocks))
            result = Future()
            result.set_result("我最近开车怎么样")
            return result

        self.bridge.transcription_for = lambda user, cancelled: schedule
        with (patch.object(Detector, "accept", return_value=("你好小安", tail)),
              patch("webrtcvad.Vad.is_speech", side_effect=lambda frame, rate: any(frame))):
            self.manager.start_dialogue().result(2)
            self.feed("wake", np.zeros(12800, dtype=np.float32), tail, np.zeros(12800, dtype=np.float32))
            self.state("WAITING_LLM")
            self.assertEqual(sent, [4])
            self.assertEqual(self.bridge.requests[0]["text"], "我最近开车怎么样")

    def test_one_turn_from_partial_to_playback(self):
        self.feed("noise", "wake", ("我", False))
        self.wait(lambda: self.manager.get_partial_text() == "我")
        self.assertEqual(self.bridge.requests, [])
        self.feed(("我现在累不累", True))
        self.state("WAITING_LLM")
        self.assertEqual(len(self.bridge.requests), 1)
        request = self.bridge.requests[0]
        self.assertEqual(request, {"request_id": request["request_id"], "user_id": "driver", "text": "我现在累不累"})
        self.bridge.reply = {"status": "completed", "request_id": "old", "text": "过期回复"}
        self.wait(lambda: self.bridge.polls >= 3)
        self.synth.assert_not_called()
        self.bridge.reply = {"status": "completed", "text": "请注意休息"}
        self.assertEqual(self.player.starts.get(timeout=2), b"answer")
        self.state("SPEAKING")
        self.assertFalse(self.inputs[-1].accepting)
        self.synth.assert_called_once_with("请注意休息", None, 0)
        self.player.release.set()
        self.state("IDLE")
        self.assertEqual(self.manager.get_reply_text(), "请注意休息")
        self.assertEqual(self.manager.get_final_text(), "我现在累不累")
        self.assertTrue(self.inputs[-1].accepting)

    def test_styled_reply_uses_local_prosody_and_remains_preemptible(self):
        self.ask()
        with patch("interaction.reply_speech.reply_wav", return_value=b"warm reply") as styled:
            self.bridge.reply = {"status": "completed", "text": "我们一起看看。", "tone": "warm"}
            self.assertEqual(self.player.starts.get(timeout=2), b"warm reply")
            styled.assert_called_once_with("我们一起看看。", tone="warm", voice=None, rate=0)
        self.synth.assert_not_called()
        self.danger()
        self.assertEqual(self.player.starts.get(timeout=1), b"warning")
        self.state("PAUSED")

    def test_report_backend_cancellation_preserves_risk_priority(self):
        started = threading.Event()
        backend = Mock()

        def slow_synthesis(text, tone, rate, cancel):
            started.set()
            cancel.wait(2)
            return b"late reply"

        backend.synthesize.side_effect = slow_synthesis
        self.manager.dialogue.reply_backend = backend
        self.ask()
        self.bridge.reply = {"status": "completed", "text": "我们一起看看。", "tone": "supportive", "rate": -2}
        self.assertTrue(started.wait(1))
        self.danger()
        self.assertEqual(self.player.starts.get(timeout=1), b"warning")
        self.state("PAUSED")
        text, tone, rate, cancelled = backend.synthesize.call_args.args
        self.assertEqual((text, tone, rate), ("我们一起看看。", "supportive", -2))
        self.assertTrue(cancelled.is_set())
        self.assertTrue(self.player.starts.empty())
        self.synth.assert_not_called()

    def test_plain_reply_mode_preserves_risk_priority(self):
        self.manager.stop_dialogue().result(2)
        self.manager.dialogue.cfg = DialogueConfig(styled_replies=False)
        self.manager.start_dialogue().result(2)
        self.ask()
        with patch("interaction.reply_speech.reply_wav") as styled:
            self.bridge.reply = {"status": "completed", "text": "我们一起看看。", "tone": "warm"}
            self.assertEqual(self.player.starts.get(timeout=2), b"answer")
            styled.assert_not_called()
        self.synth.assert_called_once_with("我们一起看看。", None, 0)
        self.danger()
        self.assertEqual(self.player.starts.get(timeout=1), b"warning")

    def test_timeout_cancels_request(self):
        request = self.ask()
        self.state("IDLE")
        self.assertEqual(self.manager.get_dialogue_status()["last_error"], "reply_timeout")
        self.assertEqual(self.bridge.cancelled, [request["request_id"]])
        self.synth.assert_not_called()

    def test_cancel_and_switch_driver(self):
        first = self.ask()
        self.manager.cancel_dialogue()
        self.state("IDLE")
        second = self.ask()
        self.manager.sync_risk({"risk_level": 0}, "other")
        self.state("IDLE")
        self.assertEqual(self.bridge.cancelled, [first["request_id"], second["request_id"]])
        self.assertEqual(self.manager.get_final_text(), "")

    def test_interruption_during_polling(self):
        request = self.ask()
        self.danger()
        self.state("PAUSED")
        self.bridge.reply = {"status": "completed", "text": "迟到的回复"}
        self.assertEqual(self.bridge.cancelled, [request["request_id"]])
        self.assertEqual(self.player.starts.get(timeout=1), b"warning")
        self.player.release.set()
        self.manager.sync_risk({"risk_level": 1}, "driver")
        self.state("IDLE")
        self.synth.assert_not_called()

    def test_cancel_while_synthesizing_does_not_play_later(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.synth.side_effect = lambda *args: release.wait(1) and b"late"
        self.ask()
        self.bridge.reply = {"status": "completed", "text": "回答"}
        self.state("SYNTHESIZING")
        self.manager.cancel_dialogue()
        release.set()
        self.state("IDLE")
        self.wait(lambda: not self.manager._preparing)
        self.assertTrue(self.player.starts.empty())

    def test_danger_preempts_playback(self):
        self.ask()
        self.bridge.reply = {"status": "completed", "text": "普通对话"}
        self.assertEqual(self.player.starts.get(timeout=1), b"answer")
        self.danger()
        self.assertEqual(self.player.starts.get(timeout=1), b"warning")
        self.state("PAUSED")

    def test_timeout_during_synthesis_and_late_completion(self):
        self.manager.llm_ttl = .08
        release = threading.Event()
        self.addCleanup(release.set)
        self.synth.side_effect = lambda *args: release.wait(2) and b"late"
        self.ask()
        self.bridge.reply = {"status": "completed", "text": "回答"}
        self.wait(lambda: self.manager.get_dialogue_status()["last_error"] == "synthesis_timeout")
        release.set()
        self.wait(lambda: not self.manager._preparing)
        self.assertTrue(self.player.starts.empty())

    def test_unrelated_playback_pauses_capture_until_echo_guard_expires(self):
        self.manager.play_llm_voice(b"audio")
        self.assertEqual(self.player.starts.get(timeout=2), b"audio")
        self.state("PAUSED")
        self.assertFalse(self.inputs[-1].accepting)
        self.player.release.set()
        self.state("IDLE")
        self.assertTrue(self.inputs[-1].accepting)

    def test_stop_restart_and_reconfigure(self):
        self.manager.set_wake_words(["智能助手"])
        self.manager.select_microphone(3)
        self.wait(lambda: self.inputs[-1].device == 3)
        self.assertTrue(self.inputs[0].closed)
        self.feed("wake")
        self.state("LISTENING")
        self.assertEqual(self.manager.get_dialogue_status()["keyword"], "智能助手")
        self.manager.stop_dialogue().result(2)
        self.assertTrue(self.inputs[-1].closed)
        self.manager.start_dialogue().result(2)
        self.state("IDLE")
        self.assertEqual(len(self.inputs), 3)

    def test_no_bridge_no_speech_and_urgent_alert(self):
        self.manager.set_llm_bridge(None)
        self.feed("wake", ("", True))
        self.wait(lambda: self.manager.get_dialogue_status()["last_error"] == "speech_timeout")
        self.feed("wake", ("仅供界面读取", True))
        self.wait(lambda: self.manager.get_dialogue_status()["last_error"] == "bridge_not_bound")
        self.assertEqual(self.manager.get_final_text(), "仅供界面读取")
        self.feed("wake")
        self.state("LISTENING")
        self.danger()
        self.state("PAUSED")
        self.assertFalse(self.bridge.requests)

    def test_failed_reply_and_tts_failure_are_recoverable(self):
        self.ask()
        self.bridge.reply = {"status": "failed"}
        self.wait(lambda: self.manager.get_dialogue_status()["last_error"] == "reply_failed")
        self.bridge.reply = None
        self.ask()
        self.synth.side_effect = RuntimeError("unavailable")
        self.bridge.reply = {"status": "completed", "text": "测试"}
        self.wait(lambda: self.manager.get_dialogue_status()["last_error"] == "synthesis_failed")
        self.state("IDLE")


class InputTests(unittest.TestCase):
    def test_speech_emotion_only_uses_voiced_utterances(self):
        from interaction.dialogue.emotion import infer_emotion

        model = Mock()
        stream = model.create_stream.return_value
        stream.result.event = "<|Speech|>"
        stream.result.emotion = "<|SAD|>"
        self.assertIsNone(infer_emotion(model, [np.zeros(16000, dtype=np.float32)], 16000))
        model.decode_stream.assert_not_called()
        with patch("webrtcvad.Vad.is_speech", return_value=True):
            self.assertIsNone(infer_emotion(model, [np.zeros(8000, dtype=np.float32)], 16000))
            self.assertEqual(infer_emotion(model, [np.zeros(48000, dtype=np.float32)], 48000), "sad")
            rate, audio = stream.accept_waveform.call_args.args
            self.assertEqual((rate, audio.size), (16000, 16000))
            stream.result.emotion = "<|FEARFUL|>"
            self.assertEqual(infer_emotion(model, [audio], rate), "fearful")
            stream.result.emotion = "<|EMO_UNKNOWN|>"
            self.assertIsNone(infer_emotion(model, [audio], rate))
            stream.result.emotion = "<|HAPPY|>"
            stream.result.event = "<|BGM|>"
            self.assertIsNone(infer_emotion(model, [audio], rate))

    def test_voice_corrections_are_limited_to_complete_questions(self):
        from interaction.driver_questions import normalize_voice_question

        self.assertEqual(normalize_voice_question("我的个人机现事多少"), "我的个人基线是多少")
        self.assertEqual(normalize_voice_question("小安我的个人基限是多少"), "我的个人基线是多少")
        self.assertEqual(normalize_voice_question("我的个人基限是多少"), "我的个人基线是多少")
        self.assertEqual(normalize_voice_question("个人基限设置"), "个人基限设置")
        self.assertEqual(normalize_voice_question("我的个人期限是多少"), "我的个人期限是多少")
        self.assertEqual(normalize_voice_question("个人机现事多少次"), "个人机现事多少次")
        self.assertEqual(normalize_voice_question("我的语音片偏好是什么"), "我的语音偏好是什么")
        self.assertEqual(normalize_voice_question("语音片偏好设置"), "语音片偏好设置")

    def test_parameters(self):
        cfg = load_params()["interaction"]["dialogue"]
        cfg["wake_words"] = tuple(cfg["wake_words"])
        self.assertEqual(DialogueConfig(**cfg), DialogueConfig())
        self.assertFalse(load_params()["interaction"]["review_emotion_enabled"])
        with self.assertRaises(ValueError):
            DialogueConfig(emotion_timeout_sec=0)
        self.assertFalse(DialogueConfig().emotion_enabled)
        with self.assertRaises(ValueError):
            DialogueConfig(emotion_enabled="false")
        for words in ("你好", [], ["***"], ["你好\n"]):
            with self.assertRaises(ValueError):
                check_words(words)
        with self.assertRaises(ValueError):
            DialogueConfig(poll_sec=0)

    def test_no_device_or_models_required_without_start(self):
        manager = VoiceManager({"dialogue": {"enabled": False}}, library=Mock(), player=Player())
        self.addCleanup(manager.close)
        with self.assertRaises(RuntimeError):
            manager.start_dialogue()
        manager = VoiceManager({"dialogue": {"asr_dir": "weights/no-such-dir"}}, library=Mock(), player=Player())
        self.addCleanup(manager.close)
        with patch("interaction.dialogue.manager.logger.exception"), self.assertRaises(FileNotFoundError):
            manager.start_dialogue().result(2)
        self.assertEqual(manager.get_dialogue_status()["state"], "ERROR")
        self.assertTrue(manager.play_llm_voice(b"works"))

    def test_invalid_dialogue_parameters_do_not_disable_local_alerts(self):
        lib, player = Mock(), Player()
        lib.resolve_clip.return_value = ("default", "A05", b"warning")
        with patch("interaction.voice_manager.logger.warning"):
            manager = VoiceManager({"dialogue": {"wake_words": []}}, library=lib, player=player)
        self.addCleanup(manager.close)
        self.assertEqual(manager.get_dialogue_status()["state"], "ERROR")
        manager.play_local_voice("A05")
        self.assertEqual(player.starts.get(timeout=1), b"warning")

    def test_audio_callback_and_fallback_sample_rate(self):
        sd = Mock()
        sd.PortAudioError = OSError
        sd.check_input_settings.side_effect = OSError
        sd.query_devices.return_value = {"default_samplerate": 48000}
        with patch.dict("sys.modules", {"sounddevice": sd}):
            mic = Microphone(DialogueConfig(queue_size=1), 5)
            self.addCleanup(mic.close)
            self.assertEqual(mic.rate, 48000)
            block = np.ones((120, 1), dtype=np.float32)
            callback = sd.InputStream.call_args.kwargs["callback"]
            status = Mock(input_overflow=False)
            mic.listen(True)
            callback(block, 120, None, status)
            block.fill(0)
            self.assertEqual(mic.read()[0], 1)
            callback(block, 120, None, status)
            callback(block, 120, None, status)
            with self.assertRaises(BufferError):
                mic.read()
            mic.listen(False)
            callback(block, 120, None, status)
            self.assertIsNone(mic.read(.001))

    def test_real_models_and_streaming_bridge(self):
        cfg = load_params()["interaction"]
        path = resolve_path(cfg["dialogue"]["kws_dir"]) / "test_wavs/5.wav"
        if not path.is_file() or not importlib.util.find_spec("sherpa_onnx"):
            self.skipTest("缺少本地模型样本或 sherpa-onnx")
        mic = AudioInput(None, None)
        with wave.open(str(path)) as w:
            mic.rate = w.getframerate()
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        bridge, player = Bridge(), Player()
        bridge.reply = {"status": "completed", "text": "收到"}
        manager = VoiceManager(cfg, library=Mock(), player=player)
        self.addCleanup(manager.close)
        manager.set_wake_words(["周望军"])
        manager.set_llm_bridge(bridge)
        with (patch("interaction.dialogue.manager.Microphone", return_value=mic),
              patch("interaction.voice_manager.windows_wav", return_value=b"audio")):
            manager.start_dialogue().result(12)
            data = np.append(samples, np.zeros(mic.rate * 2, dtype="float32"))
            for i in range(0, len(data), 640):
                mic.blocks.put(data[i:i + 640])
            self.assertEqual(player.starts.get(timeout=10), b"audio")
            self.assertEqual(len(bridge.requests), 1)
            self.assertIn("落实", bridge.requests[0]["text"])
            self.assertNotIn("周望军", bridge.requests[0]["text"])
            manager.stop_dialogue().result(2)
            self.assertTrue(mic.closed)


if __name__ == "__main__":
    unittest.main()
