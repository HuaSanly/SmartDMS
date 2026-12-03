# 模块 6 · LLM 干预与语音交互

负责人为成员 6。建议入口 `llm_agent.notify(profile, event, level)`，接收 `DriverProfile`、`AlertEvent`、`RiskLevel`，同步返回 `None`。调用方应传入与 `event.level` 一致的等级。模块负责本地语音提示和个性化提醒，风险等级由上游提供。[数据契约](../schemas.py)

| 等级 | 交互约定 |
| --- | --- |
| `NORMAL` | 无需播报。 |
| `WARNING_L1` | 使用本地提示音，避免等待网络请求。 |
| `CRITICAL_L2` | 由后台任务调用云端轻量 LLM API 生成提醒，再由 Edge-TTS 合成语音并播放。调用路径快速返回，采集、推理及 HUD 无需等待。 |

二级干预默认冷却 25 秒，由 `interaction.l2_cooldown_seconds` 配置。冷却从接受一次二级播报请求时开始，同一驾驶员会话在冷却内合并重复触发，避免持续风险导致刷屏。后台任务还可根据事件摘要与 `voice_style` 支持驾驶分析报告。`LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 和 `TTS_VOICE` 从本地 `.env` 读取。语音临时文件放在 `interaction.tts_cache_dir`。[环境变量模板](../.env.example)、[全局配置](../configs/default.yaml)
