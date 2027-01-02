"""Create an offline, same-sentence listening comparison for four reply tones."""
import argparse
import io
import json
import os
from pathlib import Path
from time import monotonic
import wave

from dotenv import dotenv_values
import httpx

from interaction.reply_speech import SAMPLE_RATE, reply_wav
from interaction.reply_tone import EMOTION_TONES
from utils.config import DEFAULT_ENV_PATH


SENTENCE = "我找到这次驾驶记录了。我们一起看看。"
COMPARISON = (
    ("calm", "有的，报告里有一次疲劳提醒。"),
    ("reassuring", "先别着急，我们一起看看提醒的原因。"),
    ("warm", "早安，今天想聊点什么？"),
)
LABELS = {
    "anxious": "紧张时。安抚。",
    "frustrated": "烦躁时。平和。",
    "sad": "难过时。温和。",
    "happy": "开心时。轻快。",
}


def pcm(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        return wav.readframes(wav.getnframes())


def make_demo(directory, *, voice=None):
    directory.mkdir(parents=True, exist_ok=False)
    segments = []
    offset = 0
    pause = b"\0\0" * (SAMPLE_RATE // 2)
    comparison = directory / "smartdms_reply_tone_demo.wav"
    with wave.open(str(comparison), "wb") as mix:
        mix.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for emotion, label in LABELS.items():
            tone = EMOTION_TONES[emotion]
            audio = reply_wav(SENTENCE, tone=tone, voice=voice)
            path = directory / f"{emotion}_{tone}.wav"
            path.write_bytes(audio)
            spoken_label = pcm(reply_wav(label, voice=voice))
            spoken_answer = pcm(audio)
            mix.writeframes(spoken_label + pause + spoken_answer + pause)
            start = offset + len(spoken_label + pause) / (2 * SAMPLE_RATE)
            duration = len(spoken_answer) / (2 * SAMPLE_RATE)
            segments.append({"emotion": emotion, "tone": tone, "file": path.name,
                             "sample_start_sec": round(start, 3), "sample_duration_sec": round(duration, 3)})
            offset = start + duration + .5
    (directory / "demo_timeline.json").write_text(
        json.dumps({"sentence": SENTENCE, "voice": voice, "segments": segments},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return comparison


def minimax_audio(client, text, tone, voice):
    """Stream raw PCM. The final event may contain a duplicate of the entire recording."""
    settings = {"voice_id": voice, "emotion": "happy" if tone == "warm" else "calm",
                "speed": 0.92 if tone == "reassuring" else 1.0}
    payload = {"model": "speech-2.8-turbo", "text": text, "stream": True,
               "stream_options": {"exclude_aggregated_audio": True}, "voice_setting": settings,
               "audio_setting": {"format": "pcm", "sample_rate": SAMPLE_RATE, "channel": 1}}
    with client.stream("POST", "/v1/t2a_v2", json=payload) as response:
        response.raise_for_status()
        received = False
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            event = json.loads(line[5:])
            code = event.get("base_resp", {}).get("status_code", 0)
            if code:
                raise RuntimeError(f"MiniMax 返回错误码 {code}")
            data = event.get("data") or {}
            if data.get("status") == 2 and received:
                return
            if data.get("audio"):
                chunk = bytes.fromhex(data["audio"])
                if len(chunk) % 2:
                    raise ValueError("PCM 分片长度无效")
                received = True
                yield chunk
            if data.get("status") == 2 and received:
                return
        raise RuntimeError("MiniMax 音频未完整返回")


def compare_minimax(directory, voice):
    import sounddevice as sd

    key = os.getenv("MINIMAX_API_KEY") or dotenv_values(DEFAULT_ENV_PATH, interpolate=False).get("MINIMAX_API_KEY")
    if not key or not key.strip():
        raise ValueError("请在本机 .env 中填写 MINIMAX_API_KEY")
    directory.mkdir(parents=True, exist_ok=False)
    with httpx.Client(base_url="https://api.minimax.cn", headers={"Authorization": "Bearer " + key.strip()},
                      timeout=15, trust_env=False) as client:
        for tone, text in COMPARISON:
            audio = bytearray()
            underflows = 0
            with sd.RawOutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16") as output:
                started = monotonic()
                for chunk in minimax_audio(client, text, tone, voice):
                    if not audio:
                        first = monotonic() - started
                    audio.extend(chunk)
                    underflow = output.write(chunk)
                    if len(audio) > len(chunk) and underflow:
                        underflows += 1
                elapsed = monotonic() - started
            with wave.open(str(directory / f"minimax-{tone}.wav"), "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(audio)
            print(f"{tone} 首段 {first:.3f} 秒，接收和播放提交 {elapsed:.3f} 秒，"
                  f"播放缓冲耗尽 {underflows} 次", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice")
    parser.add_argument("--minimax", action="store_true", help="仅发送三句固定测试文本，流式播报并记录耗时")
    args = parser.parse_args()
    if args.minimax:
        compare_minimax(args.out, args.voice or "male-qn-qingse")
    else:
        print(make_demo(args.out, voice=args.voice))
