# 模块 6 · LLM 干预与语音交互

负责人为成员 6。公共录像联调通过驾驶员适配器接收 Decision 输出，由 `ReminderDispatcher` 执行本地提醒。风险等级和提醒请求由 Decision 提供。

| 等级 | 交互约定 |
| --- | --- |
| `NORMAL` | 无需播报。 |
| `WARNING_L1` | 使用本地提示音，避免等待网络请求。 |
| `CRITICAL_L2` | 从本地短句或提示音请求播放，优先于驾驶员问答。录像联调使用本地记录器核对交接。 |

同一事件的提醒受等级冷却和驾驶员会话约束。DeepSeek 用于司机主动问答与行程摘要，配置项为本地 `.env` 中的 `DEEPSEEK_API_KEY`。[环境变量模板](../.env.example)

## Phase 4 独立接口

`InteractionText` 在驾驶员行程中使用本地短句。`ReminderDispatcher` 接受上游等级与当前会话，异步交接 L2。现有 Windows 按键语音演示使用中文桌面语音和麦克风，可在项目环境按需安装 `sounddevice==0.5.6`。获同意后可显式启用 DeepSeek 转写。

[公共录像联调与评审复现](../docs/phase6/DRIVER_DEMO_REVIEW.md)。
