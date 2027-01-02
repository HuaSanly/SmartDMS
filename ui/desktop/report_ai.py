"""按需生成单次行程总结。云端只接收统计与去标识的事件摘要。"""

import asyncio
from datetime import datetime
import json
import os
from pathlib import Path

from dotenv import dotenv_values
import httpx


SECTIONS = {"overview": "总体评价", "insights": "风险与疲劳洞察", "advice": "驾驶改进建议"}


def configuration():
    try:
        values = dotenv_values(Path(__file__).resolve().parents[2] / ".env", interpolate=False)
    except (OSError, ValueError):
        values = {}

    def setting(name):
        value = (os.getenv(name) or values.get(name) or "").strip()
        if (".invalid" in value.lower() or value.lower().startswith(("your-", "your_", "<"))
                or any(c.isspace() for c in value)):
            return ""
        return value

    key, url, model = (setting("LLM_" + name) for name in ("API_KEY", "BASE_URL", "MODEL"))
    if key and url.startswith(("https://", "http://")) and model:
        endpoint = url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        return key, endpoint, model
    key = setting("DEEPSEEK_API_KEY")
    if key:
        return key, "https://api.deepseek.com/chat/completions", setting("DEEPSEEK_MODEL") or "deepseek-chat"


def summary(data):
    saved = data.get("ai_report")
    if isinstance(saved, dict) and all(isinstance(saved.get(k), str) and saved[k].strip() for k in SECTIONS):
        return saved
    legacy = data.get("deepseek_summary")
    if isinstance(legacy, str) and legacy.strip():
        return {"source": "cloud", "model": "DeepSeek", "overview": legacy}


def local_summary(trip):
    stats = trip["stats"]
    overview = f"行程时长 {trip['duration']}，共记录 {trip['count']} 次风险事件，其中高危 {trip['severe']} 次。"
    insights = [f"{label} {count} 次" for label, count in trip["labels"].items()]
    tips = []
    types = trip["types"]
    if any("phone" in t for t in types):
        tips.append("出发前设置好导航并开启免打扰，需操作手机时先安全停车。")
    if any(t in types for t in ("distraction", "head_down", "gaze_off_road", "head_turn")):
        tips.append("提前调整中控和后视镜，检查仪表后及时看回前方。")
    if trip["focus"] is not None:
        insights.append(f"有效视线中有 {trip['focus']:.1%} 指向道路前方")
        if trip["focus"] < .8:
            tips.append("减少连续低头和长时间侧视，把车内操作拆成短操作。")
    if trip["fatigue"] != "—":
        insights.append(f"最高疲劳等级为{trip['fatigue']}")
    else:
        insights.append("有效疲劳数据不足，无法评估疲劳程度")
    if stats.get("max_score") is not None:
        insights.append(f"疲劳评分峰值 {stats['max_score']:g}")
    if trip["fatigue"] in ("轻度", "中度", "重度") or "fatigue" in types or "eyes_closed" in types:
        tips.append("出现困意或持续闭眼时，尽快在安全地点停车休息，恢复清醒后再出发。")
    if trip["seconds"] >= 7200:
        tips.append("本次行程超过两小时，长途出发前可规划中途休息点。")
    if not tips:
        tips.append("下次出发前检查坐姿与摄像头视野，行驶中保持安全车距，定时休息。")
    return dict(source="local", overview=overview, insights="；".join(insights) + "。", advice="\n".join(tips))


async def _request(url, key, payload, cancelled):
    async with httpx.AsyncClient(timeout=25, trust_env=False) as client:
        request = asyncio.create_task(client.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload))
        try:
            while not cancelled.is_set():
                done, _ = await asyncio.wait([request], timeout=.1)
                if done:
                    return request.result()
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)


def generate_summary(trip, cancelled):
    result = None
    config = configuration()
    if config and not cancelled.is_set():
        key, url, model = config
        fields = ("duration_sec", "perception_frames", "risk_frames", "risk_quality", "fatigue_levels",
                  "fatigue_modes", "fatigue_stats", "max_valid_eye_seconds", "gaze_stats", "delivery",
                  "event_counts_by_type", "events_by_peak_level", "unique_detected_events")
        facts = {k: trip["data"][k] for k in fields if k in trip["data"]}
        facts["events"] = trip["details"]
        try:
            instruction = ("仅根据行程统计撰写中文复盘，缺测项不得推断。返回 JSON 对象，"
                           "以下三个键的值均为非空中文段落：" + json.dumps(SECTIONS, ensure_ascii=False))
            payload = {"model": model, "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": instruction},
                                    {"role": "user", "content": json.dumps(facts, ensure_ascii=False)}]}
            response = asyncio.run(asyncio.wait_for(_request(url, key, payload, cancelled), timeout=30))
            if cancelled.is_set():
                return
            response.raise_for_status()
            content = json.loads(response.json()["choices"][0]["message"]["content"])
            if all(isinstance(content[k], str) and content[k].strip() for k in SECTIONS):
                result = {k: content[k].strip() for k in SECTIONS}
                result.update(source="cloud", model=model)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, OSError, RecursionError, asyncio.TimeoutError):
            pass
    if not cancelled.is_set():
        result = result or local_summary(trip)
        result["generated_at"] = datetime.now().isoformat(timespec="seconds")
        return result
