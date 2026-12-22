# SmartDMS · 公共 Pipeline 本地录像联调

## 启动

从 SmartDMS 根目录运行，使用现有 `smart-dms` 环境和新的输出目录。注册照与验证录像是两个独立输入。`--deepseek` 使用本地配置的 API Key。移除此参数即可用本地问答和本地统计复现。

~~~powershell
conda activate smart-dms
python -B main.py --driver-demo-out tests/public_repro --video "../local-media/verification.mp4" --register "../local-media/enrollment.jpg" --models weights --ask "刚才为什么提醒我？" --deepseek
~~~

也可以用 `--identity-db` 指向已有的本地注册数据库。可选的 `--models` 设置模型目录。本地演示读取视频帧号与 FPS 作为事件时间轴。这次关闭 MediaPipe Head Tracker，身份仅由已验证的 YuNet/SFace 处理。提醒交给内存记录器。DeepSeek 只收到显式测试问题、筛选后的上下文和模拟风险统计。

## 公共流程和替换入口

1. `main.py` 通过团队的 `CameraCapture` 读取本地录像，组装 `DemoDecision` 与驾驶员适配器。
2. `SmartDMSPipeline.process_frame()` 调用驾驶员适配器刷新身份档案，再将档案和帧状态交给注入的 `decision.evaluate(state)`。Decision 缺测时，适配器看到未知风险。
3. 管线将同一帧的 Decision 结果交给驾驶员模块一次，由它负责提醒交接和 SQLite 持久化。
4. 录像结束后使用最后的上下文处理显式测试问题，关闭行程，重新读取数据库生成本地报告，最后追加可用的云端摘要。

正式 Decision 接入时使用 `SmartDMSPipeline(params, decision=正式组件, driver_hooks=行程适配器)`，并启用 `decision.enabled`。形状可为 `(risk_level, active_events)` 或同名字典，缺测返回 `None`。正式模式应使用与实际来源相符的行程配置。模拟入口固定使用合成风险来源和模拟上层提示。事件 ID、`should_notify` 与 `ended` 约定见[Decision 接口表](DECISION_INTERACTION_CONTRACT.md)。默认公共入口仍使用原配置。

## 实测结果

| 项目 | 结果 |
| --- | --- |
| 识别与档案 | 192 帧中 149 帧匹配通过，43 帧低分。D-01 档案在 149 帧被公共状态使用，语音偏好为 warm，真实 EAR 校准缺测。 |
| 模拟风险与提醒 | 同一个事件在 1.000 秒一级提醒，1.200 秒缺测，1.367 秒恢复，1.500 秒升级为二级并交接语音，2.500 秒结束。统计为 1 个事件和 2 次提醒交接。 |
| DeepSeek 问答 | 真实服务根据模拟历史，回答测试问题「刚才为什么提醒我？」，说明历史疲劳提醒来自模拟数据。 |
| 行程报告 | 本地 Markdown 与 JSON 保存完整统计，真实 DeepSeek 摘要独立附在报告末尾。 |
| 回归 | 替换入口测试覆盖档案先于决策更新、缺测与正常区分、单次交接，以及默认公共路径兼容。 |

本次为本地录像联调。真实风险判断、真人换人、实际扬声器播放和实时处理能力留待单独验收。

[评审复现与核对命令](DRIVER_DEMO_REVIEW.md)可用于生成本地 Markdown、JSON 和 SQLite 审计文件。
