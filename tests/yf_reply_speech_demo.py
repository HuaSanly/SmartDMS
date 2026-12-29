"""Create an offline, same-sentence listening comparison for four reply tones."""
import argparse
import io
import json
from pathlib import Path
import wave

from interaction.reply_speech import SAMPLE_RATE, reply_wav
from interaction.reply_tone import EMOTION_TONES


SENTENCE = "我找到这次驾驶记录了。我们一起看看。"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--voice")
    args = parser.parse_args()
    print(make_demo(args.out, voice=args.voice))
