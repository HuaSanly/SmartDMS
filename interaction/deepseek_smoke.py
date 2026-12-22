"""Explicit DeepSeek live check. Only static simulated inputs may be sent."""
import argparse
from getpass import getpass
import json
from pathlib import Path
from time import perf_counter

from .deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from .windows_voice import WindowsSpeech


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", action="store_true", help="Also send one locally synthesized fixed phrase")
    parser.add_argument("--prompt-key", action="store_true", help="Read a one-time key without echoing it")
    parser.add_argument("--out", type=Path, help="Save sanitized smoke results to a new JSON file")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("--out must be a new file")
    key = getpass("DeepSeek API key (hidden): ").strip() if args.prompt_key else local_api_key()
    if not key:
        parser.error("Set DEEPSEEK_API_KEY locally")
    client = DeepSeekClient(key)
    result = {"source": "synthetic"}

    def check(name, run):
        started = perf_counter()
        try:
            result[name] = {"text": run(), "elapsed_sec": round(perf_counter() - started, 3)}
        except Exception as error:
            result[name] = {"error_type": type(error).__name__,
                            "status": getattr(getattr(error, "response", None), "status_code", None)}

    check("chat", lambda: client.complete(
        "用简短中文复述这个合成测试状态。", {"risk_level": 0, "source": "synthetic"}))
    if "text" in result["chat"]:
        def trip_summary():
            summary = DeepSeekAnswers(client).report({
            "risk_source": "模拟事件", "duration_sec": 8.0, "unique_detected_events": 1,
            "events_by_peak_level": {1: 1}, "observed_response_count": 0,
            "delivery": {"handoff_count": 1, "failed_count": 0},
            })
            if not summary:
                raise ValueError("Missing simulated trip summary")
            return summary

        check("report", trip_summary)
        if args.asr:
            sentence = "刚才为什么提醒我"
            result["asr_expected"] = sentence

            def transcribe():
                audio = WindowsSpeech().synthesize(sentence)
                started = perf_counter()
                try:
                    return client.transcribe(audio)
                finally:
                    result["asr_request_sec"] = round(perf_counter() - started, 3)

            check("asr", transcribe)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return int(any("error_type" in outcome for outcome in result.values() if isinstance(outcome, dict)))


if __name__ == "__main__":
    raise SystemExit(main())
