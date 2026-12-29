"""本机报告的兼容读取、阅读页和 A4 导出共用的文档排版。"""

from collections import Counter
from datetime import datetime
from html import escape
import json
import os
from math import isfinite

from PyQt6.QtCore import QIODevice, QMarginsF, QSaveFile
from PyQt6.QtGui import QFont, QFontDatabase, QPageSize, QPdfWriter, QTextDocument

from interaction.driver_questions import OBSERVATIONS, explain_basis

from .report_ai import SECTIONS, summary
from .session import LABELS
from .theme import palette


def basis_text(event):
    try:
        return explain_basis(event)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return "这条记录的触发依据不完整。"


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _number(value):
    if type(value) in (int, float) and 0 <= value < 1e15 and isfinite(value):
        return value


def _counts(value):
    return {str(k): v for k, v in _mapping(value).items() if type(v) is int and 0 <= v < 10**15}


def _stamp(value, default):
    try:
        return datetime.fromtimestamp(value if _number(value) is not None else default)
    except (OSError, ValueError, OverflowError):
        return datetime.fromtimestamp(max(0, min(default, 253402214400)))


def _duration(value):
    if value is None:
        return "—"
    minutes, seconds = divmod(round(value), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def _label(key):
    return OBSERVATIONS.get(key, LABELS.get(key, key))


def read_trip(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
        raise ValueError("报告缺少事件列表")
    names = _mapping(data.get("driver_names"))
    owners = set(_mapping(data.get("profile_frames"))) | set(names)
    events, details = [], []
    for i, row in enumerate(data["episodes"], 1):
        if not isinstance(row, dict) or not isinstance(row.get("type"), str):
            raise ValueError("事件格式无效")
        owner = row.get("user_id")
        if isinstance(owner, str) and owner:
            owners.add(owner)
        level = int(_number(row.get("peak_level", row.get("level"))) or 0)
        start, end = _number(row.get("start_sec")), _number(row.get("end_sec"))
        duration = _number(row.get("duration_sec"))
        if start is not None and end is not None and end >= start:
            duration = end - start
        event = dict(row, level=level, report_number=int(_number(row.get("report_number")) or i))
        events.append(event)
        details.append(dict(number=event["report_number"], start_sec=start, duration_sec=duration,
                            title=_label(row["type"]), level=level, basis=basis_text(event)))
    drivers = {key: str(names.get(key) or key) for key in sorted(owners)}
    driver = "、".join(dict.fromkeys(drivers.values())) or "访客/匿名"
    types = _counts(data.get("event_counts_by_type")) or Counter(e["type"] for e in events)
    labels = Counter()
    for key, count in types.items():
        labels[_label(key)] += count
    counts = _counts(data.get("events_by_peak_level")) or Counter(str(e["level"]) for e in events)
    severe = max(sum(n for k, n in counts.items() if k in ("2", "3")), sum(e["level"] >= 2 for e in events))
    reported = data.get("unique_detected_events")
    total = max(len(events), sum(types.values()), sum(counts.values()), int(_number(reported) or 0))
    risk = 2 if severe else 1 if total else 0
    seconds = _number(data.get("duration_sec"))
    modified = path.stat().st_mtime
    if not data.get("started_at") and not data.get("ended_at"):
        modified = _number(_mapping(data.get("ai_report")).get("original_mtime")) or modified
    start = _stamp(data.get("started_at"), modified - (seconds or 0))
    end = _stamp(data.get("ended_at"), modified)
    if seconds is None and data.get("started_at") and data.get("ended_at") and end >= start:
        seconds = (end - start).total_seconds()
    stats = {k: _number(v) for k, v in _mapping(data.get("fatigue_stats")).items() if k != "level_frames"}
    levels = _counts(_mapping(data.get("fatigue_stats")).get("level_frames")) or _counts(data.get("fatigue_levels"))
    levels = {k: v for k, v in levels.items() if k in ("0", "1", "2", "3") and v}
    fatigue = ("正常", "轻度", "中度", "重度")[int(max(levels))] if levels else "—"
    gaze = _counts(data.get("gaze_stats"))
    focus = None
    if gaze.get("valid_frames") and "road_ahead_frames" in gaze:
        focus = gaze["road_ahead_frames"] / gaze["valid_frames"]
        if focus > 1:
            focus = None
    delivery = _counts(data.get("delivery"))
    saved = summary(data)
    status = "待生成总结" if not saved else "本地已总结" if saved.get("source") == "local" else "AI 已总结"
    source = str(data.get("risk_source") or data.get("risk_evidence") or "—")
    title = start.strftime("%Y-%m-%d %H:%M:%S")
    trip_id = str(data.get("trip_id") or path.parent.name)
    if not data.get("risk_source"):
        source = {"synthetic": "模拟感知输入", "perception": "本地感知"}.get(source, source)
    return dict(id=trip_id, data=data, start=start, end=end, title=title, drivers=drivers, driver=driver,
                source=source, duration=_duration(seconds), seconds=seconds or 0, count=total, severe=severe,
                risk=risk, events=events, labels=labels, types=types, details=details, stats=stats,
                fatigue=fatigue, levels=levels, focus=focus, status=status, saved=saved,
                played=delivery.get("handoff_count"), failed=delivery.get("failed_count"),
                search=" ".join([title, path.parent.name, trip_id, driver, *drivers, *types, *labels]).casefold())


def _text(value):
    return escape(str(value if value is not None else "—")).replace("\n", "<br>")


def _value(value, fmt=".1f", suffix=""):
    return f"{value:{fmt}}{suffix}" if value is not None else "—"


def _pill(text, tone="idle"):
    fg, bg = palette().colors(tone)
    if len(bg) == 9:
        bg = "#eef2f4"
    return f'<span style="background-color:{bg};color:{fg}">&nbsp;{_text(text)}&nbsp;</span>'


def _grid(pairs):
    cells = [f'<td width="33%" bgcolor="#f3f7f8"><span style="color:#52646b">{title}</span>'
             f'<br><b style="font-size:12pt">{_text(value)}</b></td>' for title, value in pairs]
    return '<table width="100%" cellspacing="4" cellpadding="10">' + "".join(
        "<tr>" + "".join(cells[i:i + 3]) + "</tr>" for i in range(0, len(cells), 3)) + "</table>"


def _distribution(title, frames, labels, colors):
    counts = [frames.get(str(i), 0) for i in range(len(labels))]
    total = sum(counts)
    if not total:
        return f"<p>{title}　—</p>"
    bar = "".join(f'<td width="{n / total:.3%}" bgcolor="{color}"></td>'
                  for n, color in zip(counts, colors) if n)
    legend = "　".join(f"{label} {n / total:.1%}" for n, label in zip(counts, labels))
    return (f"<p><b>{title}</b>　{legend}</p>"
            f'<table width="100%" cellpadding="4" cellspacing="0"><tr>{bar}</tr></table>')


def _events(trip):
    if not trip["details"]:
        text = "本次行程驾驶平稳，未记录风险事件" if not trip["count"] else "该报告缺少逐条事件明细"
        return f'<p style="color:#52646b">{text}</p>'
    pills = "　".join(_pill(f"{name} ×{count}") for name, count in trip["labels"].items())
    rows = []
    for e in trip["details"]:
        badge = _pill("高危", "danger") if e["level"] >= 2 else _pill("预警", "warning")
        values = (e["number"], _duration(e["start_sec"]), _text(e["title"]), badge,
                  _value(e["duration_sec"], ".1f", " 秒"), _text(e["basis"]))
        cells = "".join(f'<td width="{width}%">{value}</td>' for width, value in zip((6, 15, 15, 11, 12, 41), values))
        rows.append(f'<tr bgcolor="#f5f8f9">{cells}</tr>')
    heading = "".join(f"<th>{t}</th>" for t in ("序", "行程时间", "事件", "级别", "持续", "触发依据"))
    return (f'<p>{pills}</p><table width="100%" cellpadding="6" cellspacing="2">'
            f'<thead><tr bgcolor="#dcefee">{heading}</tr></thead>{"".join(rows)}</table>')


def document_html(trip):
    data, stats = trip["data"], trip["stats"]
    risk = trip["risk"]
    grade = ("优秀", "需关注", "高风险")[risk]
    if not risk:
        if trip["fatigue"] in ("中度", "重度"):
            grade, risk = "需关注", 1
        elif trip["fatigue"] != "正常" or trip["focus"] is None or trip["focus"] < .9:
            grade = "良好"
    badge = _pill(grade, ("normal", "warning", "danger")[risk])
    end = trip["end"].strftime("%Y-%m-%d %H:%M:%S")
    metadata = f"{trip['title']} 至 {end}　·　{trip['duration']}　·　{trip['driver']}　·　{trip['source']}"
    kpis = _grid([
        ("行程时长", trip["duration"]), ("风险事件总数", trip["count"]), ("高危事件数", trip["severe"]),
        ("疲劳评分 · 均值 / 峰值", _value(stats.get("avg_score")) + " / " + _value(stats.get("max_score"))),
        ("视线专注占比", _value(trip["focus"], ".1%")),
        ("语音播报 · 完成 / 失败", f"{_text(trip['played'])} / {_text(trip['failed'])}"),
    ])
    colors = ("#007a82", "#e6ba58", "#e38749", "#c94552")
    fatigue = _distribution("疲劳等级", trip["levels"], ("正常", "轻度", "中度", "重度"), colors)
    risk_bar = _distribution("风险状态", _counts(data.get("risk_frames")), ("正常", "预警", "危险"),
                             (colors[0], colors[1], colors[3]))
    frames = sum(_counts(data.get("risk_frames")).values())
    valid = stats.get("valid_frames", sum(trip["levels"].values()) or None)
    observed = stats.get("valid_eye_seconds")
    observation = ("眼部有效观测累计", _value(observed, ".1f", " 秒"))
    if observed is None:
        observation = ("眼部有效观测 · 窗口峰值", _value(_number(data.get("max_valid_eye_seconds")), ".1f", " 秒"))
    ratio = valid / frames if frames and valid is not None and valid <= frames else None
    gaze = _counts(data.get("gaze_stats"))
    eyes = _grid([
        ("PERCLOS · 平均 / 峰值", _value(stats.get("avg_perclos"), ".1%") + " / " +
         _value(stats.get("max_perclos"), ".1%")),
        ("平均眨眼率", _value(stats.get("avg_blink_rate"), ".1f", " 次/分")),
        ("最长连续闭眼", _value(stats.get("max_eye_closure_sec"), ".2f", " 秒")),
        observation,
        ("疲劳有效帧占比", _value(ratio, ".1%")), ("视线有效帧", gaze.get("valid_frames")),
    ])
    saved = trip["saved"]
    if saved:
        source = "本地规则生成" if saved.get("source") == "local" else "AI 生成 · " + str(saved.get("model") or "—")
        stamp = str(saved.get("generated_at") or "").replace("T", " ")
        review = f"<p>{_pill(source)}　{_text(stamp)}</p>" + "".join(
            f"<h3>{title}</h3><p>{_text(saved[k])}</p>" for k, title in SECTIONS.items() if saved.get(k))
    else:
        review = "<p>尚未生成总结。生成后将自动保存至本地行程报告。</p>"
    return f"""<style>
        body {{color:#1a292e; font-family:'Microsoft YaHei UI'; font-size:10pt}}
        h1 {{font-size:19pt}} h2 {{color:{palette().accent}; font-size:14pt; margin-top:26px}}
        h3 {{font-size:11pt; margin-bottom:3px}} p {{line-height:145%}}
        td, th {{font-size:10pt; vertical-align:middle}}
        </style><body><h1>行程安全复盘报告　{badge}</h1>
        <p>{_text(metadata)}<br>行程编号　{_text(trip['id'])}</p><hr>
        <h2>核心指标</h2>{kpis}
        <h2>疲劳与监测数据统计</h2>{fatigue}{risk_bar}{eyes}
        <h2>风险事件分布与明细</h2>{_events(trip)}
        <h2>大模型复盘总结与建议</h2>{review}</body>"""


def export_pdf(trip, path):
    # Windows 的离屏 Qt 平台可能未加载系统字体库。
    if os.name == "nt" and not QFontDatabase.families():
        fonts = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
        for filename in ("msyh.ttc", "msyhbd.ttc"):
            QFontDatabase.addApplicationFont(os.path.join(fonts, filename))
    output = QSaveFile(str(path))
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    writer = QPdfWriter(output)
    writer.setResolution(96)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(3, 3, 3, 3))
    writer.setTitle("行程安全复盘报告")
    document = QTextDocument()
    document.setDefaultFont(QFont("Microsoft YaHei UI", 10))
    document.setHtml(document_html(trip))
    document.print(writer)
    del writer
    if output.size() <= 0 or not output.commit():
        raise OSError(output.errorString())
