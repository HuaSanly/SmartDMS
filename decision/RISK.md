# 综合驾驶风险决策

[主流程](../pipeline.py)在同帧遮挡修正和[疲劳分级](README.md)之后，调用 [RiskDecision.evaluate](risk.py)。危险行为来自 [BehaviorTracker](../perception/behavior_tracker/README.md)，决策不重新做视觉推理。阈值为项目实验初值，尚未用标注过的驾驶视频校准。

## 1. 三个等级

| 综合等级 | 含义 | 自动动作 |
| --- | --- | --- |
| 0 | 可用信号中未发现风险 | 静默 |
| 1 | 预警 | 持续观察，静默 |
| 2 | 危险 | 当前证据有效时，选择一条本地语音异步播报 |
| null | 暂时无法判断 | 不产生新提醒，不作为正常样本 |

两路都有有效新证据时，先按下表确定候选等级。疲劳的 0～3 级与综合风险的 0～2 级含义不同。

| 疲劳等级 | 无行为风险 | 单个预警行为 | 单个危险行为或多项独立行为 |
| --- | --- | --- | --- |
| 0 正常 | 0 | 1 | 2 |
| 1 轻度 | 1 | 2 | 2 |
| 2 中度 | 2 | 2 | 2 |
| 3 重度 | 2 | 2 | 2 |

例如，轻度疲劳单独出现时静默。如果同时确认使用手机 0.8 秒，即使尚未到单独用机的 1.5 秒阈值，综合等级也升为 2，选择 F01。低头、视线向下与同一用机事件不能重复计数。单纯哈欠、揉眼、闭眼交给疲劳检测器处理。

## 2. 行为升级条件

[行为规则](behavior_risk.py)只使用上游确认事件的 `duration_sec`，单位为秒。下表中达到阈值即升级。除直接危险或豁免的情况外，已确认的行为先记为 1 级。参数在 [decision.risk](../configs/params.yaml) 下。

| 行为 | 进入危险级的条件，满足任一项即可 | 语音 |
| --- | --- | --- |
| 使用手机 | 持续 ≥ 1.5 秒，或上游确认视线对准手机 `gaze_on_phone` | B01、B02、B03 |
| 手持通话 | 上游确认 | B04、B05 |
| 视线向下或离路 | 持续 ≥ 2 秒，或 60 秒内至少 3 次分心且每次 ≥ 1 秒 | C01、C02、C03、C04、C05 |
| 后视镜、仪表盘 | 等待上游 `gaze_off_road` 确认，默认豁免短时扫视。持续 ≥ 3 秒升级，排除在反复分心计数之外 | C03、C04 |
| 缺少可靠视线时的头姿 | 低头 ≥ 2.5 秒，侧转 ≥ 3 秒，或达到反复分心条件。闭眼时不叠加，视线确认看路时不使用头姿替代 | C02、C03、C05 |
| 吸烟、饮水、进食 | 持续 ≥ 3 秒，或同类行为在 60 秒内至少 3 次 | D01～D05 |
| 外部干扰 | 持续 ≥ 1 秒、30 秒内至少 2 次，或确认视线被干扰者吸引 | E01、E02 |
| 疑似推搡或肢体冲突 | 上游确认 | E03 |

同一事件连续多帧只计一次。不支持、未观测或仅靠遮挡保持的标签不触发新提醒。抽帧缓存只复用已见物体，不凭缓存新增组合。头姿和视线仍逐帧更新。

## 3. 提醒选择与状态管理

- 同一帧最多提交一条提醒。当前闭眼或低头闭眼优先使用 A05、A07，其次是干扰或冲突 E 组。疲劳叠加用机、分心、其他行为分别选 F01、F02、F03。疲劳独立触发时根据等级、反复闭眼、频繁点头、哈欠及 PERCLOS 选择 A 组。编号与文案见 [32 条提示词](../interaction/voice_library_prompt.md)。
- 有新危险证据立即升级。候选等级持续低于当前等级 5 秒，2 降至 1。之后继续满足正常条件 10 秒，1 降至 0。相邻帧间隔超过 0.5 秒时重新累计降级时间。恢复期间可保留原主因，不根据旧主因重复播报。
- 疲劳处于 `hold` 或 `recovery` 时，单纯保留的等级不作为新组合证据。新发生的持续闭眼、低头闭眼可以单独触发。
- 一路失效时按另一路判断。两路都不可用时立即标记 `unavailable`，短暂保留上次等级，不新增提醒。距离上次有效观测达到 2 秒后等级为 `null`。首次无数据直接返回 `null`。
- 每路视频保留一个决策实例。已知的 `driver_id` 或 `profile.user_id` 改变、帧号或时间倒退时，重置会话、计数和播放队列。主动换视频调用 `pipeline.reset()`。

## 4. 接口与 LLM 摘要

`pipeline.process_frame(frame, frame_id, timestamp)` 保留原始 `state["fatigue"]` 和 `state["behaviors"]`。新增的 `state["risk_level"]` 表示平滑后的等级，`state["active_events"]` 是本帧的主要事件列表，可能为空。1 级事件的 `voice_id` 为 `None`。播放是否成功请看 `state["llm_summary"]["voice"]`。

下例来自模拟感知输入和虚拟音频设备。眼部样本仍在积累时，行为通道已确认看手机。

```json
{
  "timestamp": 1.3,
  "risk_level": 2,
  "fatigue": {"level": -1, "reasons": []},
  "behaviors": [{"type": "phone_use", "duration": 1.2}],
  "primary_risk": "phone_use",
  "voice": {"id": "B03", "source": "local", "library": "default", "status": "playing"},
  "quality": "behavior_only"
}
```

- `timestamp` 沿用帧时间戳，`duration` 单位为秒。疲劳不可用时等级为 -1，原因最多 3 项。摘要省略原始视频、坐标、驾驶员身份及逐项分数。
- `quality` 可取 `full`、`partial`、`fatigue_only`、`behavior_only`、`unavailable`。必须结合该字段解释等级。无播报状态时 `voice` 为 `null`。
- 管线的 `state["llm_due"]` 只标记建议推送时机，包括首次风险、等级或主因等关键状态变化、本地提醒完成以及持续风险每 30 秒一次。需要交互时只把 `llm_summary` 交给外部异步客户端。主循环不联网。
- `decision.enabled` 为总开关。单独关闭 `decision.risk.enabled` 可保留疲劳检测，此时 `llm_summary` 为 `None`，旧接口的默认等级 0 不可用于判断。关闭 `interaction.enabled` 可静默评估。

## 5. 不依赖摄像头的复核

在项目根目录执行以下示例，预期为 2 级和 F01。单独调用决策模块只返回建议，不会播放。

```python
from decision import RiskDecision
from utils import load_params

decision = RiskDecision(load_params()["decision"]["risk"])
result = decision.evaluate({
    "timestamp": 1.0,
    "fatigue": {"fatigue_level": 1, "quality": {"data_valid": True}},
    "behaviors": [{"label": "phone_use", "duration_sec": 0.8}],
    "behavior_observation": {"state": "observed"},
})
print(result["risk_level"], result["active_events"][0]["voice_id"])
```

用 `python -m unittest discover -s tests -p 'test_risk.py' -v` 检查矩阵、阈值、去重、恢复和主流程联动。实拍前先核对[模型权重](../weights/README.md)，重点审阅短暂扫视、遮挡、疲劳伴随用机和换人时的误报、漏报及播报延迟。
