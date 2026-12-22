"""Explicit live smoke commands. Only fixed synthetic inputs are sent."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

from .generation import InteractionText, REMINDERS


def smoke_llm():
    from dotenv import dotenv_values
    from .live_provider import LLMConfig, OpenAICompatibleProvider

    local = dotenv_values(Path(__file__).resolve().parents[1]/".env", interpolate=False)
    names = ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY")
    config = LLMConfig(*(os.environ.get(name) or local.get(name) or "" for name in names))
    text = InteractionText(OpenAICompatibleProvider(config))
    # Static fixture. Never load recordings, driver databases or perception observations here.
    result = text.report({"schema_version":1, "provenance":"synthetic", "risk_level":0,
                          "current":{"eyes":{"validity":"valid","value":{"ear":.30}}},
                          "recent":{"ear":{"n":3,"median":.30,"last_minus_first":0}}})
    print(json.dumps({"input":"synthetic_fixture","source":result.source,"selection":result.selection}))
    return 0 if result.source == "provider_selection" else 1


def smoke_tts(out):
    from .live_speech import EdgeSynthesizer

    if out.exists():
        raise FileExistsError("Choose a new MP3 output path")
    start = perf_counter()
    audio = EdgeSynthesizer(timeout_sec=12).synthesize(REMINDERS["attention"])
    elapsed = perf_counter()-start
    # Decode on a dummy device to verify bytes without changing system audio.
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    from pygame import mixer
    mixer.init()
    try:
        seconds = mixer.Sound(file=BytesIO(audio)).get_length()
    finally:
        mixer.quit()
    if seconds <= 0:
        raise ValueError("Speech decoded with zero duration")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        stream.write(audio)
    print(json.dumps({"input":"fixed_attention_phrase", "bytes":len(audio), "duration_sec":round(seconds,3),
                      "request_sec":round(elapsed,3), "decode":"pygame_dummy", "output":str(out)}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("llm")
    tts = modes.add_parser("tts")
    tts.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        return smoke_llm() if args.mode == "llm" else smoke_tts(args.out)
    except Exception as error:
        print(json.dumps({"mode":args.mode, "error_type":type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
