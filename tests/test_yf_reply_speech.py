"""Verify how ordinary reply styles are submitted to the local audio backend."""
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from interaction.reply_speech import ANSWER_PROSODY, reply_wav, styled_reply_tts
from interaction.tts_backend import LocalReplyBackend, open_review_backend
from interaction.tts_worker import encode_wav, load_indextts


class ReplySpeechTests(unittest.TestCase):
    def test_moss_failure_does_not_switch_voice(self):
        from contextlib import ExitStack

        with patch("interaction.moss_tts.MossBackend", side_effect=FileNotFoundError), ExitStack() as stack:
            with self.assertRaisesRegex(RuntimeError, "MOSS 启动失败"):
                open_review_backend({"engine": "moss"}, stack)
        backend = Mock(engine="moss")
        backend.synthesize.return_value = None
        with patch("interaction.reply_speech.reply_wav") as fallback:
            with self.assertRaisesRegex(RuntimeError, "MOSS 未生成"):
                styled_reply_tts("calm", backend=backend, cancel=Event())("测试")
            fallback.assert_not_called()

    def test_streaming_reply_plays_first_chunk_and_cancels_without_a_late_reply(self):
        from queue import Queue
        from interaction.player import PygamePlayer, StreamingAudio

        cancel = Event()
        stream = StreamingAudio(Queue(), 48000, 2, Event(), first=b"first")
        stream.chunks.put(b"late")
        with patch("sounddevice.OutputStream") as output:
            device = output.return_value.__enter__.return_value
            device.write.side_effect = lambda chunk: cancel.set()
            PygamePlayer().play(stream, cancel)
            device.write.assert_called_once_with(b"first")
            device.abort.assert_called_once()
            self.assertTrue(stream.stop.is_set())

    def test_streaming_reply_counts_underflows_and_propagates_worker_errors(self):
        from queue import Queue
        from interaction.player import PygamePlayer, StreamingAudio

        stream = StreamingAudio(Queue(), 48000, 2, Event(), first=b"first")
        stream.chunks.put(b"second")
        stream.chunks.put(ValueError("decode failed"))
        with patch("sounddevice.OutputStream") as output:
            device = output.return_value.__enter__.return_value
            device.write.side_effect = [False, True]
            with self.assertRaisesRegex(RuntimeError, "流式播报中断"):
                PygamePlayer().play(stream, Event())
            self.assertEqual(stream.underflows, 1)
            self.assertTrue(stream.stop.is_set())

    def test_minimax_stream_plays_each_chunk_once_and_rejects_truncation(self):
        import httpx
        from tests.yf_reply_speech_demo import minimax_audio

        body = ('data: {"data":{"audio":"0100","status":1}}\n\n'
                'data: {"data":{"audio":"0200","status":1}}\n\n')
        final = 'data: {"data":{"audio":"01000200","status":2}}\n\n'
        responses = iter([body + final, body, 'data: {"base_resp":{"status_code":1004}}'])

        def reply(request):
            payload = json.loads(request.content)
            self.assertTrue(payload["stream_options"]["exclude_aggregated_audio"])
            self.assertEqual(payload["voice_setting"]["emotion"], "happy")
            return httpx.Response(200, text=next(responses))

        with httpx.Client(base_url="https://example.invalid", transport=httpx.MockTransport(reply)) as client:
            def chunks():
                return list(minimax_audio(client, "早安", "warm", "test"))

            self.assertEqual(chunks(), [b"\x01\x00", b"\x02\x00"])
            with self.assertRaisesRegex(RuntimeError, "未完整"):
                chunks()
            with self.assertRaisesRegex(RuntimeError, "1004"):
                chunks()

    def test_review_backend_selects_platform_python_and_respects_override(self):
        from contextlib import ExitStack

        with patch("interaction.tts_backend.LocalReplyBackend") as backend, ExitStack() as stack:
            for platform, path in (("win32", "Scripts/python.exe"), ("darwin", "bin/python")):
                with patch("interaction.tts_backend.sys.platform", platform):
                    open_review_backend({"engine": "indextts2"}, stack)
                    self.assertEqual(backend.call_args.kwargs["python"], "weights/tts/index-env/" + path)
                    open_review_backend({"engine": "indextts2", "python": "custom/python"}, stack)
                    self.assertEqual(backend.call_args.kwargs["python"], "custom/python")

    def test_model_outputs_are_converted_to_playback_format(self):
        import numpy as np

        index = SimpleNamespace(device="cpu", infer=Mock(return_value=(22050, np.full((22050, 1), 8192, dtype=np.int16))))
        with patch.dict(sys.modules, {"indextts.infer_v2": SimpleNamespace(IndexTTS2=Mock(return_value=index))}):
            render = load_indextts(Path("weights"), Path("prompt.wav"))
            audio = encode_wav(*render("我们一起看看。", "warm", 0))
            with wave.open(io.BytesIO(audio)) as wav:
                self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 24000))
                self.assertEqual(wav.getnframes(), 24000)
        self.assertEqual(len(index.infer.call_args.kwargs["emo_vector"]), 8)
        self.assertIsNone(index.infer.call_args.kwargs["output_path"])

    def test_late_model_response_is_skipped_and_system_voice_recovers(self):
        with TemporaryDirectory() as directory:
            worker = Path(directory) / "worker.py"
            worker.write_text("""
import io, json, struct, sys, time, wave
print("READY CPU", flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request["text"] == "慢":
        time.sleep(.15)
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\\x01\\x00" if request["text"] == "慢" else b"\\x02\\x00")
    sys.stdout.buffer.write(struct.pack(">I", len(data.getvalue())) + data.getvalue())
    sys.stdout.buffer.flush()
""", encoding="utf-8")
            backend = LocalReplyBackend("indextts2", sys.executable, directory, directory, worker, timeout_sec=.04)
            backend._command[1] = str(worker)
            try:
                backend.start()
                deadline = monotonic() + 3
                while not backend._pending.done() and monotonic() < deadline:
                    sleep(.005)
                speak = styled_reply_tts("warm", backend=backend, cancel=Event())
                with patch("interaction.reply_speech.reply_wav", return_value=b"system"):
                    self.assertEqual(speak("慢"), b"system")
                    self.assertEqual(speak("下一句"), b"system")
                    backend._pending.result(timeout=2)
                    self.assertEqual(backend.description, "indextts2 · worker.py · CPU")
                    backend.timeout_sec = 1
                    with wave.open(io.BytesIO(speak("新的一句"))) as wav:
                        self.assertEqual(wav.readframes(1), b"\x02\x00")
            finally:
                backend.close()

    def test_cancelled_backend_does_not_start_fallback(self):
        cancel = Event()
        backend = Mock()
        backend.synthesize.side_effect = lambda *args: cancel.set()
        with patch("interaction.reply_speech.reply_wav") as fallback:
            self.assertEqual(styled_reply_tts("neutral", backend=backend, cancel=cancel)("回答"), b"")
            fallback.assert_not_called()

    def test_mac_reply_speed_and_pause_are_applied_to_plain_text(self):
        def render(command, **kwargs):
            with wave.open(command[command.index("-o") + 1], "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x01\x00")

        with (patch("interaction.reply_speech.sys.platform", "darwin"),
              patch("interaction.reply_speech.subprocess.run", side_effect=render) as run):
            reply_wav("慢慢来。[[rate 900]]我在听。", tone="supportive", rate=-2)
            args, kwargs = run.call_args
            command = args[0]
            self.assertLess(int(command[command.index("-r") + 1]), 180)
            text = kwargs["input"].decode()
            self.assertIn("[[slnc 460]]", text)
            self.assertIn("[[pbas -1]]", text)
            self.assertIn("[[volm 0.92]]", text)
            self.assertNotIn("[[rate 900]]", text)
            reply_wav("好呀。我们一起看看。", tone="warm")
            command = run.call_args.args[0]
            self.assertGreater(int(command[command.index("-r") + 1]), 180)
            self.assertIn("[[pbas +3]]", run.call_args.kwargs["input"].decode())

    def test_styles_control_speech_without_rewriting_text(self):
        text = "我找到记录了。<emphasis>我们一起看。</emphasis>"
        with (patch("interaction.reply_speech.sys.platform", "win32"),
              patch("interaction.reply_speech.subprocess.CREATE_NO_WINDOW", 0, create=True),
              patch("interaction.reply_speech.subprocess.run", return_value=SimpleNamespace(
                  stdout=b"\x01\x00\x02\x00")) as run):
            for tone, style in ANSWER_PROSODY.items():
                with self.subTest(tone=tone):
                    audio = reply_wav(text, tone=tone)
                    args, kwargs = run.call_args
                    request = json.loads(kwargs["input"])
                    self.assertEqual(request["rate"], style.rate)
                    self.assertEqual(request["volume"], style.volume)
                    self.assertIn(f'pitch="{style.pitch}"', request["body"])
                    self.assertIn(f'<break time="{style.pause_ms}ms"/>', request["body"])
                    self.assertIn("&lt;emphasis&gt;", request["body"])
                    self.assertNotIn(text, args[0])
                    with wave.open(io.BytesIO(audio)) as wav:
                        self.assertEqual((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (1, 2, 24000))
                        self.assertEqual(wav.readframes(2), b"\x01\x00\x02\x00")

    def test_missing_and_unknown_tones_keep_existing_voice(self):
        for tone in (None, "neutral", "invalid", {"tone": "warm"}):
            with self.subTest(tone=tone):
                self.assertIsNone(styled_reply_tts(tone))

    def test_styled_voice_falls_back_to_ordinary_synthesis(self):
        with (patch("interaction.reply_speech.sys.platform", "win32"),
              patch("interaction.reply_speech.reply_wav", side_effect=RuntimeError("test")),
              patch("interaction.reply_speech.windows_wav", return_value=b"plain") as ordinary):
            self.assertEqual(styled_reply_tts("calm", voice="driver-voice", rate=1)("查询完成。"), b"plain")
            ordinary.assert_called_once_with("查询完成。", "driver-voice", 1)

    def test_styled_voice_retains_configured_voice_and_rate(self):
        with patch("interaction.reply_speech.reply_wav") as render:
            styled_reply_tts("warm", voice="driver-voice", rate=2)("查询完成。")
            render.assert_called_once_with("查询完成。", tone="warm", voice="driver-voice", rate=2)


if __name__ == "__main__":
    unittest.main()
