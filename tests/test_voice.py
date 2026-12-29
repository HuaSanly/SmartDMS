"""临时语音库、可控播放设备与单调时钟，不使用真实扬声器或网络。"""

from __future__ import annotations

import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from decision import RiskDecision
from interaction import VoiceLibrary, VoiceManager
from interaction.library import IDS, default_texts, parse_texts, validate_wav
from interaction.voice_manager import COOLDOWNS
from interaction.windows_tts import list_windows_voices, windows_wav
from utils import load_params


def wav(value=7):
    output = io.BytesIO()
    with wave.open(output, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        f.writeframes(bytes([value, 0]) * 4800)
    return output.getvalue()


def risk(code="A05", category="eyes", priority=1, repeat=None):
    return {"risk_level": 2, "active_events": [
        {"voice_id": code, "category": category, "priority": priority, "repeat_id": repeat}]}


class Player:
    def __init__(self):
        self.started = queue.Queue()
        self.finish = threading.Event()
        self.stopped = threading.Event()
        self.threads = set()
        self.closed = False

    def play(self, audio, cancel):
        self.threads.add(threading.get_ident())
        self.started.put(audio)
        while not self.finish.wait(.005):
            if cancel.is_set():
                self.stopped.set()
                return

    def close(self):
        self.closed = True


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = VoiceLibrary(self.root)
        self.audio = dict.fromkeys(IDS, wav())
        with (patch("interaction.library.sys.platform", "win32"),
              patch("interaction.library.windows_wav", return_value=wav())):
            self.lib.install("default", bootstrap=True)

    def test_mac_default_library_uses_local_mandarin_speech(self):
        library = VoiceLibrary(self.root / "mac")
        with (patch("interaction.library.sys.platform", "darwin"),
              patch("interaction.library.mac_reply_wav", return_value=wav()) as synthesize):
            library.install("default", bootstrap=True)
        self.assertEqual(synthesize.call_count, 32)
        self.assertEqual(library.get_voice_library_info("default")["voice"], "Tingting")

    def test_default_texts_and_validation(self):
        self.assertEqual(len(parse_texts(default_texts())), 32)
        self.assertEqual(validate_wav(wav()), .2)
        for value in (wav()[:-50], b"bad", wav(0)):
            with self.assertRaises(ValueError):
                validate_wav(value)
        for data in ('{"A01":"一","A01":"二"}', {}, {**default_texts(), "A05": ""}, {**default_texts(), "A05": "请放下手机"}):
            with self.assertRaises(ValueError):
                parse_texts(data)
        for name in ("../evil", "default", "../../", "bad/name", "con", "aux", "lpt1"):
            with self.assertRaises(ValueError):
                self.lib.install(name, audio=self.audio)
        with self.assertRaises(ValueError):
            self.lib.install("untrusted", audio=dict.fromkeys(IDS, "https://example.invalid/1.wav"))

    def test_atomic_install_and_corrupt_update_preserves_previous_version(self):
        self.lib.install("demo", audio=self.audio)
        self.lib.select_voice_library("demo")
        old_index = self.lib.index.read_bytes()
        for bad in ({"A01": wav()}, {**self.audio, "G01": wav()[:-100]}):
            with self.assertRaises(ValueError):
                self.lib.install("demo", audio=bad, update=True)
            self.assertEqual(self.lib.index.read_bytes(), old_index)
            self.assertEqual(self.lib.resolve_clip("G01"), ("demo", "G01", wav()))
        self.lib.install("demo", audio=dict.fromkeys(IDS, wav(8)), update=True)
        self.assertEqual(self.lib.resolve_clip("G01"), ("demo", "G01", wav(8)))

    def test_per_user_selection_and_fallback(self):
        self.lib.install("other", audio=self.audio)
        self.lib.select_voice_library("other", user_id="1")
        lib = VoiceLibrary(self.root)
        self.assertEqual(lib.get_current_library("1"), "other")
        self.assertEqual(lib.get_current_library("2"), "default")
        with self.assertRaises(ValueError):
            lib.delete_voice_library("other")
        next(self.root.glob("other/*/A05.wav")).write_bytes(wav(9))
        self.assertEqual(lib.resolve_clip("A05", "1")[:2], ("default", "A05"))
        next(self.root.glob("default/*/A05.wav")).write_bytes(b"broken")
        self.assertEqual(lib.resolve_clip("A05", "1")[:2], ("default", "G01"))
        lib.restore_default_library("1")
        lib.delete_voice_library("other")
        self.assertEqual(lib.list_voice_libraries(), ["default"])
        with self.assertRaises(ValueError):
            lib.delete_voice_library("default")

    def test_broken_index_does_not_stop_decision(self):
        from pipeline import SmartDMSPipeline

        self.lib.index.write_text('{"versions":[]}', encoding="utf-8")
        params = {"interaction": {"enabled": True, "library_root": self.root},
                  "decision": load_params()["decision"]}
        with patch("pipeline.logger.warning"), SmartDMSPipeline(params) as pipe:
            self.assertIsNone(pipe.interaction)
            self.assertEqual(pipe.process_frame(None, 0, 0)["llm_summary"]["quality"], "unavailable")

    def test_remote_audio_import_and_failed_upgrade(self):
        lib = VoiceLibrary(self.root, ["voice.example"])
        sources = {key: f"https://voice.example/{key}.wav" for key in IDS}
        with patch("httpx.stream") as stream:
            response = stream.return_value.__enter__.return_value
            response.iter_bytes.return_value = [wav()]
            lib.install("remote", audio=sources)
            self.assertEqual(stream.call_count, 32)
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])
            lib.select_voice_library("remote")
            response.raise_for_status.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                lib.install("remote", audio=sources, update=True)
            self.assertEqual(lib.resolve_clip("A05"), ("remote", "A05", wav()))

    def test_external_texts_and_background_update(self):
        player = Player()
        manager = VoiceManager(library=self.lib, player=player)
        self.addCleanup(manager.close)
        texts = json.dumps({**default_texts(), "A05": "请睁眼，看前方！"})
        result = manager.create_voice_library("custom", texts=texts, tts=lambda text: wav(2)).result(4)
        self.assertEqual(result["clips"]["A05"]["text"], "请睁眼，看前方！")
        self.assertEqual(manager.get_current_library(), "default")
        manager.select_voice_library("custom")
        progress = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        def slow_tts(text):
            progress.set()
            release.wait(3)
            return wav(3)
        future = manager.update_voice_library("custom", texts=default_texts(), tts=slow_tts)
        self.assertTrue(progress.wait(1))
        manager.play_local_voice("C02")
        self.assertEqual(player.started.get(timeout=1), wav(2))
        self.assertFalse(future.done())
        release.set()
        future.result(4)
        self.assertEqual(self.lib.resolve_clip("C02")[-1], wav(3))

    def test_ui_import_preview_and_switch(self):
        player = Player()
        manager = VoiceManager(library=self.lib, player=player)
        self.addCleanup(manager.close)
        folder = self.root / "自定义提醒"
        folder.mkdir()
        for key in IDS:
            (folder / f"{key}.wav").write_bytes(wav(4))
        with patch("interaction.library.windows_wav", side_effect=AssertionError):
            manager.import_voice_library("new", folder, title="普通话").result(4)
            info = manager.get_voice_library_info("new").result(2)
            self.assertEqual(info["title"], "普通话")
            self.assertEqual(set(info["clips"]), set(IDS))
            self.assertEqual(manager.list_voice_libraries(), ["default", "new"])
            self.assertTrue(manager.preview_voice("new", "A05"))
            self.assertEqual(player.started.get(timeout=1), wav(4))
            self.assertEqual(manager.get_current_library(), "default")
            self.assertIsNone(manager.sync_risk({"risk_level": 0}))
            manager.sync_risk(risk())
            self.assertTrue(player.stopped.wait(1))
            self.assertEqual(player.started.get(timeout=1), wav())
            self.assertFalse(manager.preview_voice("new", "F01"))
            manager.stop_preview()
            self.assertEqual(manager.get_playback_status()["id"], "A05")
            manager.select_voice_library("new", user_id="driver")
            self.assertEqual(manager.get_current_library("driver"), "new")
            manager.import_voice_library("new", dict.fromkeys(IDS, wav(8)), update=True).result(4)
            self.assertEqual(self.lib.resolve_clip("A05", "driver")[-1], wav(8))
            (folder / "F01.wav").unlink()
            with self.assertRaises(FileNotFoundError):
                manager.import_voice_library("new", folder, update=True).result(4)
            self.assertEqual(self.lib.resolve_clip("A05", "driver")[-1], wav(8))

    def test_preview_does_not_hide_damaged_clip_with_fallback(self):
        self.lib.install("custom", audio=self.audio)
        self.lib.select_voice_library("custom")
        next(self.root.glob("custom/*/A05.wav")).write_bytes(b"broken")
        with self.assertRaises(FileNotFoundError):
            self.lib.resolve_clip("A05", preview="custom")
        self.assertEqual(self.lib.resolve_clip("A05")[:2], ("default", "A05"))

    def test_first_install_and_custom_text_creation(self):
        library = VoiceLibrary(self.root / "empty")
        manager = VoiceManager(library=library, player=Player())
        self.addCleanup(manager.close)
        self.assertIsNone(manager.get_current_library())
        with (patch("interaction.library.sys.platform", "win32"),
              patch("interaction.library.windows_wav", return_value=wav()) as synthesize):
            manager.create_default_library().result(4)
            self.assertEqual(synthesize.call_count, 32)
            self.assertEqual(manager.get_current_library(), "default")
            manager.create_voice_library("soft", voice="zh-test", rate=-2).result(4)
            synthesize.assert_called_with(default_texts()["G01"], "zh-test", -2)
            self.assertEqual(manager.get_current_library(), "default")
            with self.assertRaises(ValueError):
                manager.create_default_library().result(4)


class WindowsSpeechTests(unittest.TestCase):
    def test_windows_voice_selection_and_memory_stream(self):
        com = Mock()
        com.com_error = RuntimeError
        client, speaker, stream = Mock(), Mock(), Mock()
        en, zh = Mock(Id="en"), Mock(Id="zh")
        en.GetAttribute.return_value, zh.GetAttribute.return_value = "409", "804;404"
        en.GetDescription.return_value, zh.GetDescription.return_value = "English", "中文"
        speaker.GetVoices.return_value.Count = 2
        speaker.GetVoices.return_value.Item.side_effect = [en, zh].__getitem__
        client.Dispatch.side_effect = {"SAPI.SpVoice": speaker, "SAPI.SpMemoryStream": stream}.__getitem__
        stream.GetData.return_value = bytes([3, 0]) * 4800
        with (patch("interaction.windows_tts.sys.platform", "win32"),
              patch.dict(sys.modules, {"pythoncom": com, "win32com": Mock(), "win32com.client": client})):
            self.assertEqual(list_windows_voices()[1], {"id": "zh", "name": "中文", "language": "zh_CN"})
            result = windows_wav("请注意前方", rate=-1)
            self.assertEqual(validate_wav(result), .2)
            self.assertIs(speaker.Voice, zh)
            self.assertEqual(speaker.Rate, -1)
            self.assertIs(speaker.AudioOutputStream, stream)
            self.assertFalse(speaker.AllowAudioOutputFormatChangesOnNextSet)
            self.assertEqual(stream.Format.Type, 26)
            speaker.Speak.assert_called_once_with("请注意前方", 16)
            with self.assertRaises(ValueError):
                windows_wav("你好", voice="missing")
            with self.assertRaises(ValueError):
                windows_wav("你好", rate=11)
            self.assertEqual(com.CoUninitialize.call_count, 3)

    def test_non_windows_import_and_injected_synthesis(self):
        with patch("interaction.windows_tts.sys.platform", "darwin"):
            self.assertEqual(list_windows_voices(), [])
            with self.assertRaisesRegex(RuntimeError, "Windows"):
                windows_wav("你好")
            with tempfile.TemporaryDirectory() as d:
                manager = VoiceManager(library=VoiceLibrary(d), player=Player())
                try:
                    self.assertEqual(manager.list_system_voices().result(2), [])
                    manager.create_voice_library("personal", tts=lambda text: wav(5)).result(4)
                    manager.select_voice_library("personal")
                    self.assertEqual(manager.get_current_library(), "personal")
                finally:
                    manager.close()

    @unittest.skipUnless(sys.platform == "win32", "Windows SAPI 实机测试")
    def test_native_windows_chinese_speech(self):
        if not any(v["language"].startswith("zh_") for v in list_windows_voices()):
            self.skipTest("本机没有中文 SAPI 音色")
        self.assertGreater(validate_wav(windows_wav(default_texts()["A05"])), 0.1)


class StubLibrary:
    def resolve_clip(self, key, user):
        return "test", key, key.encode()


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0
        self.p = Player()
        self.m = VoiceManager(library=StubLibrary(), player=self.p, clock=lambda: self.clock)
        self.addCleanup(self.m.close)

    def started(self):
        return self.p.started.get(timeout=1)

    def test_post_alert_requires_completed_playback_and_zero_risk(self):
        self.m._assist_enabled = True
        alert = risk("B01", "phone", 4)
        alert["active_events"][0]["archive_event_id"] = "phone-1"
        with (patch("interaction.voice_manager.mac_reply_wav", side_effect=lambda text: text.encode()),
              patch("interaction.voice_manager.windows_wav", side_effect=lambda text, *args: text.encode())):
            self.m.sync_risk(alert, "A")
            self.assertEqual(self.started(), b"B01")
            self.m.sync_risk({"risk_level": 0}, "A")
            self.assertTrue(self.p.started.empty())
            self.wait_played()
            self.m.sync_risk({"risk_level": 1}, "A")
            self.assertTrue(self.p.started.empty())
            self.m.sync_risk({"risk_level": 0}, "A")
            self.assertIn("停车后再处理", self.started().decode())
            self.wait_played()
            self.m.sync_risk({"risk_level": 0}, "A")
            self.assertTrue(self.p.started.empty())

    def test_post_alert_cancelled_on_driver_change_or_unknown_risk(self):
        self.m._assist_enabled = True
        for level, user in ((0, "B"), (None, "A")):
            self.m.reset()
            self.m.sync_risk(risk(), "A")
            self.assertEqual(self.started(), b"A05")
            self.wait_played()
            self.m.sync_risk({"risk_level": level}, user)
            self.m.sync_risk({"risk_level": 0}, user)
            self.assertTrue(self.p.started.empty())

    def test_profile_can_disable_assistance_without_muting_warning(self):
        self.m._assist_enabled = True
        profile = {"extra_params": {"post_alert_assist": False}}
        self.m.sync_risk({**risk(), "profile": profile}, "A")
        self.assertEqual(self.started(), b"A05")
        self.wait_played()
        self.m.sync_risk({"risk_level": 0, "profile": profile}, "A")
        self.assertTrue(self.p.started.empty())
        self.assertIsNone(self.m._assist)

    def test_new_danger_preempts_post_alert_assist(self):
        self.m._assist_enabled = True
        with (patch("interaction.voice_manager.mac_reply_wav", return_value=b"assist"),
              patch("interaction.voice_manager.windows_wav", return_value=b"assist")):
            self.m.sync_risk(risk(), "A")
            self.assertEqual(self.started(), b"A05")
            self.wait_played()
            self.p.finish.clear()
            self.m.sync_risk({"risk_level": 0}, "A")
            self.assertEqual(self.started(), b"assist")
            self.m.sync_risk(risk("B01", "phone", 4), "A")
            self.assertTrue(self.p.stopped.wait(1))
            self.assertEqual(self.started(), b"B01")

    def test_failed_warning_never_starts_post_alert_assist(self):
        self.m._assist_enabled = True
        with patch.object(self.m.library, "resolve_clip", side_effect=OSError("missing")):
            with self.assertLogs("smart_dms.interaction.voice_manager", level="ERROR"):
                self.m.sync_risk(risk(), "A")
                with self.m._cv:
                    self.assertTrue(self.m._cv.wait_for(
                        lambda: (self.m.get_playback_status() or {}).get("status") == "failed", 1))
        self.m.sync_risk({"risk_level": 0}, "A")
        self.assertTrue(self.p.started.empty())

    def wait_played(self):
        self.p.finish.set()
        for _ in range(300):
            status = self.m.get_playback_status()
            if status and status["status"] == "played":
                return
            time.sleep(.005)
        self.fail("播放未完成")

    @patch("interaction.voice_manager.time.monotonic_ns", return_value=42)
    def test_serial_priority_and_nonblocking_submit(self, _clock_tick):
        self.assertEqual(COOLDOWNS, load_params()["interaction"]["cooldown_sec"])
        self.m.play_llm_voice(b"first")
        self.assertEqual(self.started(), b"first")
        self.m.play_llm_voice(b"chat")
        self.m.play_llm_voice(b"driving", driving=True)
        self.assertTrue(self.p.started.empty())
        self.p.finish.set()
        self.assertEqual(self.started(), b"driving")
        self.assertEqual(self.started(), b"chat")
        self.assertEqual(len(self.p.threads), 1)
        self.assertNotIn(threading.get_ident(), self.p.threads)

    def test_finish_playing_reply_at_stream_end(self):
        self.assertIsNone(self.m.finish_playing_reply())
        self.m.play_llm_voice(b"answer")
        self.assertEqual(self.started(), b"answer")
        release = threading.Timer(.05, self.p.finish.set)
        release.start()
        self.addCleanup(release.cancel)
        self.assertEqual(self.m.finish_playing_reply(timeout=1), "played")
        self.assertIsNone(self.m.finish_playing_reply())

    def test_finish_playing_reply_is_bounded_and_skips_risk(self):
        self.m.play_llm_voice(b"answer")
        self.started()
        self.assertEqual(self.m.finish_playing_reply(timeout=0), "timeout")
        self.assertTrue(self.p.stopped.wait(1))
        self.m.sync_risk(risk())
        self.assertEqual(self.started(), b"A05")
        self.assertIsNone(self.m.finish_playing_reply(timeout=0))
        self.wait_played()

    def test_distinct_replies_within_one_clock_tick(self):
        with patch("interaction.voice_manager.time.monotonic_ns", return_value=42):
            self.assertTrue(self.m.play_llm_voice(b"first"))
            self.assertEqual(self.started(), b"first")
            self.assertTrue(self.m.play_llm_voice(b"second"))
            self.assertTrue(self.m.play_llm_text("第三条", tts=lambda _: b"third").result(1))
            self.assertTrue(self.m.play_llm_voice(b"fourth", request_id="custom"))
            self.assertFalse(self.m.play_llm_voice(b"duplicate", request_id="custom"))
        self.p.finish.set()
        self.assertEqual([self.started() for _ in range(3)], [b"second", b"third", b"fourth"])

    def test_critical_preempts_discards_chat_and_deduplicates(self):
        self.m.play_llm_voice(b"current")
        self.started()
        self.m.play_llm_voice(b"stale")
        for _ in range(100):
            self.m.sync_risk(risk())
        self.assertTrue(self.p.stopped.wait(1))
        self.assertEqual(self.started(), b"A05")
        self.assertFalse(self.m.play_llm_voice(b"busy"))
        self.wait_played()
        self.assertEqual(self.m.sync_risk(risk())["status"], "played")
        self.assertEqual(self.m.sync_risk(risk())["status"], "cooldown")
        self.assertTrue(self.p.started.empty())
        self.m.sync_risk({"risk_level": 0})
        self.assertTrue(self.m.play_llm_voice(b"ok"))
        self.assertEqual(self.started(), b"ok")

    def test_reopen_before_playback_finishes_reports_completion_once(self):
        decision = RiskDecision()
        self.m.sync_risk(risk())
        self.assertEqual(self.started(), b"A05")

        def frame(t):
            state = decision.evaluate({"timestamp": t, "fatigue": {"fatigue_level": 3, "trigger_type": "hold"}})
            self.assertEqual((state["risk_level"], state["active_events"]), (2, []))
            summary = state["llm_summary"]
            summary["voice"] = self.m.sync_risk(state)
            return summary["voice"], decision.should_send(summary)

        self.assertEqual(frame(1)[0]["status"], "playing")
        self.wait_played()
        status, due = frame(1.1)
        self.assertEqual(status, {"source": "local", "library": "test", "id": "A05", "status": "played"})
        self.assertTrue(due)
        self.assertEqual(frame(1.2), (None, False))
        self.assertTrue(self.p.started.empty())

    def test_completed_alert_survives_category_change_but_not_reset(self):
        self.m.sync_risk(risk())
        self.assertEqual(self.started(), b"A05")
        self.wait_played()
        status = self.m.sync_risk(risk("B01", "phone", 4))
        self.assertEqual((status["id"], status["status"]), ("A05", "played"))
        self.assertEqual(self.started(), b"B01")
        self.wait_played()
        self.m.reset()
        self.assertIsNone(self.m.sync_risk({"risk_level": 0}))

    def test_cooldown_and_repeat_across_voice_ids(self):
        event = risk("B01", "phone", 4, "B02")
        self.m.sync_risk(event)
        self.assertEqual(self.started(), b"B01")
        self.wait_played()
        self.clock = 14.99
        self.assertFalse(self.m.play_local_voice("B03", category="phone", priority=4))
        self.clock = 15
        self.m.sync_risk(event)
        self.assertEqual(self.started(), b"B02")
        self.wait_played()
        self.m.reset()
        self.m.sync_risk(event)
        self.assertEqual(self.started(), b"B01")

    def test_cancel_obsolete_warning_and_expire_queue(self):
        self.m.play_local_voice("A05", priority=1)
        self.started()
        self.m.sync_risk(risk("B04", "call", 4))
        self.m.sync_risk({"risk_level": 1, "active_events": []})
        self.m.play_llm_voice(b"expired")
        self.clock = 21
        self.m.play_llm_voice(b"valid")
        self.p.finish.set()
        self.assertEqual(self.started(), b"valid")
        self.assertTrue(self.p.started.empty())

    def test_pending_tts_is_invalidated_on_driver_change(self):
        release = threading.Event()
        self.addCleanup(release.set)
        def tts(text):
            release.wait(1)
            return b"stale"
        future = self.m.play_llm_text("测试", tts=tts)
        self.m.reset()
        release.set()
        self.assertFalse(future.result(2))
        self.assertTrue(self.p.started.empty())

    def test_busy_tts_deduplicates_and_rejects_dangerous_period(self):
        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def busy(text):
            started.set()
            release.wait(2)
            return b"late"

        first = self.m.play_llm_text("测试", tts=busy, request_id="a")
        self.assertTrue(started.wait(1))
        self.assertFalse(self.m.play_llm_text("重复", tts=busy, request_id="a").result(.1))
        self.m.sync_risk(risk())
        self.assertFalse(self.m.play_llm_text("危险期间", tts=busy).result(.1))
        self.assertEqual(self.started(), b"A05")
        self.m.sync_risk({"risk_level": 1})
        release.set()
        self.assertFalse(first.result(1))

    @patch("interaction.voice_manager.time.monotonic_ns", return_value=42)
    def test_synthesis_and_waiting_share_one_expiration_time(self, _clock_tick):
        self.m.play_llm_voice(b"first")
        self.started()

        def slow(text):
            self.clock = 18
            return b"late"

        self.assertTrue(self.m.play_llm_text("待播放", tts=slow).result(1))
        self.clock = 21
        self.m.play_llm_voice(b"current")
        self.p.finish.set()
        self.assertEqual(self.started(), b"current")

    def test_temporary_failure_is_retried_before_normal_cooldown(self):
        with (patch("interaction.voice_manager.logger.exception"),
              patch.object(self.p, "play", side_effect=OSError("offline"))):
            self.m.sync_risk(risk())
            for _ in range(200):
                if self.m.get_playback_status()["status"] == "failed":
                    break
                time.sleep(.005)
            self.assertEqual(self.m.get_playback_status()["status"], "failed")
        self.clock = 1
        self.assertEqual(self.m.sync_risk(risk())["status"], "failed")
        self.clock = 2
        self.m.sync_risk(risk())
        self.assertEqual(self.started(), b"A05")

    def test_close_cancels_and_releases_device(self):
        self.m.play_llm_voice(b"playing")
        self.started()
        self.m.close()
        self.assertTrue(self.p.stopped.is_set())
        self.assertTrue(self.p.closed)
        self.assertFalse(self.m.play_llm_voice(b"new"))


if __name__ == "__main__":
    unittest.main()
