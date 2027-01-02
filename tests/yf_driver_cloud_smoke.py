"""Optional real DeepSeek test with simulated observations and real yf Decision."""
import argparse
from pathlib import Path

from decision import RiskDecision
from identity import DriverProfile
from identity.service import IdentityResult
from interaction.deepseek import DeepSeekAnswers, DeepSeekClient, local_api_key
from interaction.reply_tone import EMOTION_TONES
from personalization.yf_session import YfDriverSession


def run(folder, *, emotion=None, voice=False):
    key = local_api_key()
    if not key:
        raise ValueError("Set DEEPSEEK_API_KEY locally")
    folder.mkdir(parents=True, exist_ok=False)
    decision = RiskDecision()
    subject = DriverProfile("synthetic-driver")
    session = YfDriverSession(folder, lambda active: IdentityResult("matched", subject, (), 1, 0)
                              if active else IdentityResult("no_face", None, (), 0, 0), source="synthetic",
                              cloud=DeepSeekAnswers(DeepSeekClient(key)))
    try:
        for index in range(52):
            now = index * .25
            phase, profile = session.identify(voice or index != 50, now)
            fatigue = 1 if 1 <= index <= 3 else 0
            state = {"timestamp": now, "frame_id": index+1, "phase": phase, "profile": profile,
                     "fatigue": {"fatigue_level": fatigue, "quality": {"data_valid": True}},
                     "behaviors": [], "behavior_observation": {"state": "observed"}}
            result = decision.evaluate(state)
            state.update(result)
            session.prepare_event(state, result)
            session.record_frame(state, None)
        assert state["risk_level"] == 0
        if not voice:
            assert session.authorize_questions(subject.user_id)
            answer = session.answer("请说明我上一段模拟驾驶中的疲劳风险事件。", emotion=emotion)
    finally:
        session.close()
    if voice:
        from personalization.driver_dialogue import run_report_voice
        from utils import load_params

        report = session.report()
        print("模拟驾驶报告已生成，正在启动语音复盘。", flush=True)
        run_report_voice(session, load_params()["interaction"])
        return report
    report = session.report((answer,), playback="无语音播放，测试合成感知输入")
    session.share_report(session.preview_report(subject.user_id))
    assert report["unique_detected_events"] == 1
    assert answer["source"] == "deepseek" and report["deepseek_summary"], report
    assert answer["tone"] == EMOTION_TONES.get(emotion, "neutral"), answer
    print("PASS: real DeepSeek answer and summary using synthetic data")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--emotion", choices=EMOTION_TONES)
    parser.add_argument("--voice", action="store_true", help="用模拟驾驶报告启动真实语音复盘")
    args = parser.parse_args()
    run(args.out, emotion=args.emotion, voice=args.voice)
