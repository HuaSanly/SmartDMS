# 模块 5 · 风险决策预留

完整风险决策引擎本阶段暂缓，`decision.enabled` 默认关闭。待头部、视线、疲劳、危险行为及交互模块稳定后，由架构师协调接入。[全局参数配置](../configs/params.yaml)、[数据契约](../schemas.py)

后续决策模块消费 `DriverFrameState` 中的 `phase`、`profile`、`head`、`eye_gaze` 和 `behaviors`。监测阶段基于连续分心时长、PERCLOS、疲劳和危险行为等时间窗口指标，产出 `risk_level: RiskLevel` 和 `active_events: List[AlertEvent]`。时间窗口按经过时间计算，可选感知结果需判空。

`NORMAL`、`WARNING_L1`、`CRITICAL_L2` 分别表示正常、一级预警、二级干预。交互层消费触发的 `AlertEvent`，选择本地提示音或异步 LLM 与 TTS 路径。HUD 和日志可消费同一份状态与事件。[模块 6](../interaction/README.md)、[持久化约定](../storage/README.md)
