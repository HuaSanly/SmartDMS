"""Windows 离线语音合成。只返回音频，不直接访问扬声器。"""

from __future__ import annotations

import io
import locale
import sys
import wave

# SAPI SpeechAudioFormatType、SpeechVoiceSpeakFlags
_PCM_24KHZ_16BIT_MONO = 26
_PLAIN_TEXT = 16


def _with_sapi(operation):
    """每个后台线程独立初始化 COM，不跨线程传递语音对象。"""
    if sys.platform != "win32":
        raise RuntimeError("系统语音合成需要 Windows。也可直接导入 WAV 或传入 Python tts 函数")
    try:
        import pythoncom
        from win32com.client import Dispatch
    except ImportError as error:
        raise RuntimeError("Windows 离线合成缺少 pywin32，请检查项目依赖") from error

    pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
    try:
        return operation(Dispatch)
    except pythoncom.com_error as error:
        raise RuntimeError(f"Windows 语音服务不可用，请检查已安装的 SAPI 音色。{error}") from error
    finally:
        pythoncom.CoUninitialize()


def _voices(speaker):
    tokens = speaker.GetVoices()
    for i in range(tokens.Count):
        token = tokens.Item(i)
        # SAPI 的语言属性为分号分隔的十六进制 LCID。
        language_id = token.GetAttribute("Language").split(";")[0]
        try:
            language = locale.windows_locale.get(int(language_id, 16), language_id)
        except ValueError:
            language = language_id
        yield token, {"id": token.Id, "name": token.GetDescription(), "language": language}


def list_windows_voices() -> list[dict[str, str]]:
    """供 UI 展示已安装音色。非 Windows 上仍可使用音频导入和自定义合成。"""
    if sys.platform != "win32":
        return []
    return _with_sapi(lambda dispatch: [info for _, info in _voices(dispatch("SAPI.SpVoice"))])


def _select_voice(speaker, voice):
    chinese = []
    for token, info in _voices(speaker):
        if voice and voice in (info["id"], info["name"]):
            return token
        if info["language"] == "zh_CN":
            chinese.insert(0, token)
        elif info["language"].startswith("zh_"):
            chinese.append(token)
    if voice:
        raise ValueError("指定的 Windows 音色不可用，请重新选择已安装的音色")
    if not chinese:
        raise RuntimeError("没有找到可用的中文 SAPI 音色，请安装中文语音或直接导入 WAV")
    return chinese[0]


def windows_wav(text: str, voice: str | None = None, rate: int = 0) -> bytes:
    """将普通文本合成为 24 kHz、16 位单声道 PCM WAV，由播放队列统一播放。"""
    if type(rate) is not int or not -10 <= rate <= 10:
        raise ValueError("Windows 语速需要 -10～10 的整数")

    def synthesize(dispatch):
        speaker = dispatch("SAPI.SpVoice")
        speaker.Voice = _select_voice(speaker, voice)
        speaker.Rate = rate
        stream = dispatch("SAPI.SpMemoryStream")
        stream.Format.Type = _PCM_24KHZ_16BIT_MONO
        speaker.AllowAudioOutputFormatChangesOnNextSet = False
        speaker.AudioOutputStream = stream
        speaker.Speak(text, _PLAIN_TEXT)
        pcm = bytes(stream.GetData())
        if not pcm or len(pcm) % 2:
            raise ValueError("Windows 语音服务返回了无效的 PCM 数据")
        return pcm

    pcm = _with_sapi(synthesize)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()
