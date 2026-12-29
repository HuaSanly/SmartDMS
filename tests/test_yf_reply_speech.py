"""Verify how ordinary reply styles are submitted to the local audio backend."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from interaction.reply_speech import ANSWER_PROSODY, reply_wav, styled_reply_tts


class ReplySpeechTests(unittest.TestCase):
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
            self.assertNotIn("[[rate 900]]", text)
            reply_wav("好呀。我们一起看看。", tone="warm")
            command = run.call_args.args[0]
            self.assertGreater(int(command[command.index("-r") + 1]), 180)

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
