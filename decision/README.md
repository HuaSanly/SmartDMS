# SmartDMS 疲劳检测与分级

疲劳检测后的融合规则、危险分级及返回给 LLM 的 JSON 见[综合驾驶风险决策](RISK.md)。

[主流程](../pipeline.py)每帧完成眼部遮挡修正后，调用 [FatigueDetector.evaluate](fatigue.py)，把返回值写入 `state["fatigue"]`。模块只统计疲劳相关行为、计算分数和管理等级。它不修改 `eye_gaze["is_fatigued"]`、`risk_level`、`active_events`，不触发提醒，也不把用手机、抽烟或视线偏离计入疲劳。

**实验时先看 `quality.data_valid`，再看 `fatigue_level`。** 例如，双眼持续闭合 2 秒可直接进入 3 级，即使只得到 43 分。眼睛暂时被挡时，输出可能仍保留 3 级，此时 `data_valid` 为 `False`，没有新的有效判断。

所有角度、分数、时长和分级阈值均为本项目的实验初值，尚未用实拍标注数据校准。分数表示规则证据强度，不代表疲劳概率。等级描述观测到的行为，不能据此确认驾驶员已经入睡或恢复清醒。

## 1. 调用方式

### 通过主流程读取

[configs/params.yaml](../configs/params.yaml) 中 `decision.enabled` 默认开启。程序启动前设为 `false` 可关闭检测。以下函数接收 [CameraCapture.read()](../camera/capture.py) 返回的三元组序列，需在项目根目录运行。

```python
from pipeline import SmartDMSPipeline

def inspect_packets(packets):
    with SmartDMSPipeline() as pipeline:
        for frame_id, timestamp, frame in packets:
            state = pipeline.process_frame(frame, frame_id, timestamp)
            result = state["fatigue"]
            if result is None:
                continue
            print(timestamp, result["quality"]["data_valid"],
                  result["fatigue_level"], result["fatigue_score"],
                  result["trigger_type"], result["reasons"])
```

- `state["fatigue"] is None` 表示模块关闭或该步骤执行失败，可检查日志和 `state["latency_ms"]` 中的 `fatigue` 耗时。返回字典且等级为 `-1` 表示模块运行了，当前无法判断。
- 每条视频流只创建一个实例。切换驾驶员或视频源时调用 `pipeline.reset()`。短暂丢脸交给状态机处理，无需每帧重置。
- 不要把同一帧再次交给管线内的检测器。现有调试窗口未增加疲劳显示，实验时从返回字典读取。

### 单独回放感知结果

在 Python 3.10 下可直接 `from decision import FatigueDetector`。检测器自身仅用标准库，无需图像、模型、摄像头或 GPU。构造函数接收 `decision.fatigue` 子字典，省略时使用 [config.py](config.py) 中的同值默认参数。要应用修改过的 YAML，需显式传入子字典或重新创建主流程。

```python
from decision import FatigueDetector
from utils import load_params

detector = FatigueDetector(load_params()["decision"]["fatigue"])
for i in range(81):
    state = {
        "timestamp": i / 10,
        "head": {"detected": True, "euler_angles": {"pitch": 0}},
        "eye_gaze": {"eyes_closed": i >= 60},
        "behaviors": [],
        "behavior_observation": {"state": "unavailable"},
    }
    result = detector.evaluate(state)
    if result["status"]["level_changed"]:
        print(i / 10, result["fatigue_level"], result["fatigue_score"])
detector.close()
```

该例模拟每秒 10 帧，前 6 秒睁眼，随后持续闭眼。以默认配置运行，输出如下。

| 时刻（秒） | 等级 | 分数 | 变化原因 |
| ---: | ---: | ---: | --- |
| 5.0 | 0 | 0 | 有效观测满 5 秒，结束初始未知状态 |
| 7.0 | 1 | 23 | 当前连续闭眼满 1 秒 |
| 7.5 | 2 | 33 | 当前连续闭眼满 1.5 秒 |
| 8.0 | 3 | 43 | 当前连续闭眼满 2 秒，闭眼得 40 分，异常闭眼次数得 3 分 |

第 8 秒的实际返回片段如下。此时统计窗口仍在预热，PERCLOS 已有数值，尚未参与打分。哈欠和揉眼不可观测。下文 JSON 中的 `null` 对应 Python 的 `None`。

```json
{
  "is_fatigued": true,
  "fatigue_level": 3,
  "fatigue_label": "severe",
  "fatigue_score": 43,
  "candidate_level": 3,
  "trigger_type": "rule",
  "reasons": ["prolonged_closure", "eye_closure", "long_closure"],
  "metrics": {
    "current_eye_closure_sec": 2.0, "perclos_60s": 0.25625,
    "long_closure_count_60s": 1, "yawn_count_180s": null
  },
  "scores": {"eye_closure_score": 40, "perclos_score": null, "total_score": 43},
  "status": {"previous_level": 2, "level_changed": true, "direct_level": 3},
  "quality": {
    "data_valid": true, "detection_mode": "partial", "is_warming_up": true,
    "perclos_ready": false, "valid_observation_sec": 8.0, "observation_ratio": 1.0
  }
}
```

## 2. 输入与统计口径

`evaluate(state)` 只读输入，返回独立的疲劳字典。每次传入一帧，连续时间按秒计算，滑动窗口左开右闭。无需提供原始图像。

| 输入 | 用途 |
| --- | --- |
| `timestamp`、`frame_id` | 必须提供有限的秒级时间戳，否则独立调用抛出 `ValueError`。帧号可选。回放用视频时间，时间或帧号倒退会重置会话 |
| `phase`、`head.detected` | `no_driver` 或未检测到人脸时，不接受本帧闭眼或新增行为 |
| `eye_gaze.eyes_closed` | 主要输入，`True` 表示双眼闭合，`False` 表示未同时闭合，`None` 表示未知。缺少该键时可用 `behavior_observation.face_actions.eyes_closed` 回退。显式未知不得回填 |
| `eye_gaze.eye_occluded`、`behavior_observation.occlusion_hint`、`face_actions` | 眼部遮挡、眼部不可用或仰头饮水会中断闭眼统计。头姿给出时，原始偏航绝对值超过 33° 或俯仰绝对值超过 35° 也会剔除 |
| `behavior_observation.orientation.head_pitch_delta_deg` | 优先使用相对俯角。缺少时从 `head.euler_angles.pitch` 减去个人或配置的 `pitch_base`，转换方向后向下为正 |
| `behaviors`、`behavior_observation` | 只统计已确认的 `yawning` 和 `eye_rubbing`。检查 `state`、`observed_labels`、`unsupported_labels`、`held_labels`，同一事件连续返回只计一次。暂时保留的帧不新增计数 |
| `eye_gaze.blink_rate`、`profile.blink_rate_base` | 单位为次/分钟。个人清醒基线优先，缺少时读取配置的 `blink_rate_base`，默认空值。没有基线时不加分，不自动把开机时的状态当成清醒基线 |
| `profile.user_id`、`behavior_observation.driver_id` | 已知用户或跟踪编号发生变化时清空历史。编号暂时缺失不会重置。上游无法识别换人时应手动调用 `reset()` |

### 闭眼与点头如何计数

1. **持续闭眼**从第一帧有效闭眼到最近一帧有效闭眼计时。眼部未知或帧间隔超过 0.35 秒立即中断。恢复后从头计时，只有确认复睁后才能增加下一次独立闭眼次数。直接判定使用当前持续时间，评分使用最近 10 秒内有闭眼观测的最长连续段。
2. **闭眼占比**复用上游每帧的双眼状态，沿用 [EyeState](../perception/eye_tracker/inference/eye_state.py) 在相邻有效帧中点估算开合转换的方式。分母为最近 60 秒有效观测时长，分子为对应双眼闭合时间，包含短眨眼。另统计仅保留至少 0.45 秒闭合段的长闭眼占比，用于实验对照，不重复计分。
3. **为何另算占比**　上游 `eye_gaze.perclos` 未同时返回有效观测秒数，丢脸后上游窗口还可能清空。这里按照自己的遮挡、头姿和会话边界同步累计分子与分母。两者可能不同。单独输入一个 `perclos` 数字无法还原时间序列。
4. **疑似疲劳性点头**从相对俯角达到 22° 开始，回到 15° 以下结束。从低头到恢复共 0.65～3 秒，且期间至少有 0.45 秒连续双眼闭合与低头重叠，才在恢复时记一次点头。低头未恢复也可触发同步闭眼规则。睁眼低头、只有 `head_down` 标签、上游已有的 `fatigue_cue` 均不额外加分。

## 3. 从指标到分数

下表列出 `metrics` 原始值与 `scores` 分项的对应关系。每档包含下限，超过末档按末档取分。低于首档得 0 分。不可用项为 `None`，不加分，也不将其余分数按比例放大。

| 指标与分项字段 | 从低到高的触发阈值 | 对应分数 |
| --- | --- | --- |
| `max_eye_closure_sec_10s` → `eye_closure_score` | 0.45、0.70、1、1.5、2 秒 | 5、12、20、30、40 |
| `perclos_60s` → `perclos_score` | 10%、15%、20%、25%、30% | 5、12、20、28、35 |
| `long_closure_count_60s` → `long_closure_score` | 最近 60 秒闭眼 ≥0.70 秒，1、2、3、4、5 次 | 3、6、9、12、15 |
| `drowsy_nod_count_60s` → `head_nod_score` | 最近 60 秒点头 1、2、3 次 | 8、15、20 |
| `yawn_count_180s` → `yawn_score` | 最近 180 秒哈欠 1、2、3、4 次 | 3、6、10、15 |
| `eye_rubbing_count_180s` → `eye_rubbing_score` | 最近 180 秒揉眼 1、2、3 次 | 1、3、5 |
| `blink_rate` → `blink_score` | 相对个人基线的绝对偏差达到 30%、50% | 2、5 |

眨眼率偏差须连续达到 30% 至少 30 秒，并且眼部组已有正分，才按当前偏差档计分。两个方向的偏差均可计入。初始 5 秒内只允许直接规则改变等级。PERCLOS 须满足至少 30 秒有效观测且覆盖率达到 80%，才能参与评分和直接判定。

**总分**等于眼部组（持续闭眼、PERCLOS、异常次数，最多 60 分）、点头组（最多 20 分）和辅助组（哈欠、揉眼、眨眼率，合计最多 20 分）之和。各组单独封顶，因此原始分项相加可能超过 `scores.total_score`。总分上限 100。

## 4. 哪些情况会触发疲劳分级

### 4.1 评分确认及逐级恢复

| 等级 | `fatigue_label` | 评分候选区间 | 升到该级的连续确认时间 | 从该级降低一级的要求 |
| --- | --- | --- | --- | --- |
| -1 | `unknown` | 无有效判断 | — | — |
| 0 | `normal` | 低于 20 | 有效观测满 5 秒且覆盖率 ≥80% | — |
| 1 | `mild` | 20 至不足 40 | ≥20 分持续 5 秒 | 低于 15 分持续 60 秒 |
| 2 | `moderate` | 40 至不足 60 | ≥40 分持续 3 秒 | 低于 30 分持续 45 秒 |
| 3 | `severe` | 60～100 | ≥60 分持续 2 秒 | 低于 45 分持续 30 秒 |

### 4.2 直接判定规则

直接规则满足即生效，不再等待上表的评分确认时间。存在多条规则时取最高级。以下每行的条件均可独立触发。

| 最低等级 | `reasons` 中的规则名 | 触发条件 |
| --- | --- | --- |
| 1 | `sustained_closure` | 当前有效双眼闭合 ≥1 秒 |
| 1 | `repeated_closures` | 60 秒内闭眼 ≥0.70 秒至少 3 次 |
| 1 | `yawns_and_perclos` | 180 秒内哈欠 ≥3 次，同时有效 PERCLOS ≥15% |
| 2 | `extended_closure` | 当前有效双眼闭合 ≥1.5 秒 |
| 2 | `down_closed` | 当前低头与闭眼连续重叠 ≥1 秒 |
| 2 | `sustained_perclos` | 有效 PERCLOS ≥25% 持续 10 秒 |
| 2 | `repeated_extended_closures` | 60 秒内闭眼 ≥1 秒至少 3 次 |
| 2 | `yawns_and_closures` | 180 秒内哈欠 ≥3 次，同时 60 秒内闭眼 ≥1 秒至少 2 次 |
| 3 | `prolonged_closure` | 当前有效双眼闭合 ≥2 秒 |
| 3 | `prolonged_down_closed` | 当前低头与闭眼连续重叠 ≥1.5 秒 |
| 3 | `rapid_long_closures` | 10 秒内闭眼 ≥1.5 秒至少 2 次 |
| 3 | `repeated_nods` | 60 秒内疑似疲劳性点头 ≥3 次 |
| 3 | `critical_perclos_and_closures` | 有效 PERCLOS ≥30% 持续 15 秒，同时 60 秒内闭眼 ≥1 秒至少 2 次 |

### 4.3 状态如何保持和切换

- 当前评分对应的等级与直接规则等级取较高者，形成 `candidate_level`。评分门槛各自计时，已满足确认时间的最高等级与直接规则共同决定能否升级。允许跨级升级。
- 恢复一次只降一级。恢复期间须满足该级退出分数，未触发同级或更高的直接判定，且没有新确认的异常闭眼或点头。违反条件时重计。短暂缺测暂停恢复，断帧不能补算有效时间。
- 无效眼部观测或观测质量不足时，暂停常规判断。上次有效判断距今不足 2 秒时可暂留原等级，达到 2 秒则输出未知并保留 `last_valid_level`。恢复有效观测后，同一驾驶员此前的疲劳等级仍须按恢复规则下降。
- 哈欠、揉眼等暂时不可用时，已确认的历史事件保留到窗口过期。缺少行为检测模型时仍可通过眼部状态和头姿计算，不能把缺失的哈欠或揉眼当成已观测到零次。

## 5. 返回字段速查

| 位置 | 字段 | 含义 |
| --- | --- | --- |
| 顶层 | `is_fatigued` | 1～3 级为 `True`，0 级为 `False`，未知为 `None`。暂留期间随原等级返回 |
| 顶层 | `fatigue_level`、`fatigue_label` | 状态管理后的等级和英文名称，见第 4 节 |
| 顶层 | `fatigue_score`、`candidate_level` | 当前分数与候选等级。眼部无效时分数为 `None`。预热期可有分数但候选仍为 -1 |
| 顶层 | `trigger_type` | `rule` 直接规则，`score` 评分，`hold` 保持，`recovery` 降级，`unavailable` 未知。是否实际变级看 `status.level_changed` |
| 顶层 | `reasons` | 本帧最高命中等级的规则名，以及有分数的指标名（去掉 `_score`）。保持旧等级时也要看 `status.level_reasons` |
| `metrics` | 第 3 节 7 项及 `current_eye_closure_sec`、`down_closed_sec` | 当前闭眼秒数、已确认低头与当前闭眼的连续重叠秒数 |
| `metrics` | `long_closure_ratio_60s`、`mild_closure_count_60s`、`moderate_closure_count_10s` | 长闭眼占比、60 秒内 ≥1 秒闭眼次数、10 秒内 ≥1.5 秒闭眼次数 |
| `scores` | 第 3 节 7 个分项及 `total_score` | 分组封顶前的各项分数与封顶后的总分，后者与 `fatigue_score` 一致 |
| `status` | `previous_level`、`level_changed`、`state_duration_sec` | 上帧最终等级、是否发生变化、当前等级已经保持的时间（秒，包含短暂保持，未知时为空） |
| `status` | `direct_level`、`level_reasons`、`recovery_sec` | 本帧直接判定的最低等级、支撑当前疲劳等级的原因、已累计的恢复秒数 |
| `status` | `mean_score_300s`、`level_seconds_300s` | 近 5 分钟有效判断的时间加权均分，以及按 0、1、2、3 排列的各级有效秒数，剔除无效间隔 |
| `quality` | `data_valid`、`last_valid_level` | 本帧是否有新的有效候选、最近一次有效判断的最终等级。无历史时为 -1 |
| `quality` | `detection_mode` | `full` 表示眼部、俯角、哈欠和揉眼均可观测，`partial` 表示只能使用部分输入，`unavailable` 表示眼部无效。完整观测也可能尚无个人眨眼基线 |
| `quality` | `is_warming_up`、`perclos_ready` | 从首个有效眼部样本起尚未满 180 秒、PERCLOS 是否可用于决策。两个字段可同时为真 |
| `quality` | `valid_observation_sec`、`observation_ratio` | 近 60 秒有效眼部秒数与覆盖率。观察不足一分钟时分母使用从首个有效眼部样本开始的实际时间 |
| `quality` | `unavailable_metrics` | 本帧缺失或未就绪的输入及分项，如 `yawning`、`eye_rubbing`、`head_pitch`、`eyes_closed`、`perclos_60s`、`blink_score` |

## 6. 参数调整与实验复核

在 [decision.fatigue 配置](../configs/params.yaml)中修改参数后重建实例。时间窗口固定为 10、60、180 和 300 秒，名称与返回字段对应。可调参数有以下关联。

- `closure_sec` 的五个数同时定义长闭眼占比、异常闭眼计数以及轻、中、重直接判定的门槛，前一项也用于点头，后三项还决定组合规则。只调整贡献分时应改 `closure_points`。
- `perclos_ratios` 第 2、4、5 档用于哈欠组合及持续高占比规则。`perclos_hold_sec` 对应后两项的持续秒数。各 `*_points` 为分档分值，`group_caps` 三项之和须为 100。
- `repeat_count` 和 `paired_count` 分别控制重复闭眼与两次闭眼组合门槛。`frequent_yawns` 和 `frequent_nods` 控制哈欠和点头的次数门槛。
- `enter_scores`、`enter_sec`、`exit_scores`、`exit_sec` 均按轻、中、重排列。直接规则独立于评分，即便把某个指标的贡献分设为零，相关直接规则仍可能触发。

在仓库根目录执行回归测试，无需摄像头或模型文件。

```bash
python -m unittest discover -s tests -p 'test_fatigue.py' -v
python -m unittest discover -s tests
```

[测试用例](../tests/test_fatigue.py)覆盖计数去重、不同帧率、窗口边界、遮挡、身份切换、组合判断、逐级恢复和主流程开关。合成输入只能验证规则与接口，不能证明实拍准确率。

实拍回放建议保留每帧时间戳、疲劳字典与独立标注，按驾驶员划分调参与测试数据。分别统计误判次数、漏检、等级切换延迟、不可用观测占比。重点复核正常眨眼、说话张嘴、揉眼遮挡、睁眼低头、低头伴闭眼和恢复过程。缺少 [行为模型权重](../weights/README.md) 时，请将部分检测结果单独统计。
