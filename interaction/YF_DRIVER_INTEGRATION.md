# yf Decision 联调与复现

联调分支基于 `yf` 的 `5168a10`。在已有 `smart-dms` Python 3.10 环境运行，沿用 YuNet + SFace CPU 模型和原识别阈值。启动时通过 `--driver-review-out` 启用联调入口。

## 调用顺序与事件契约

| 顺序 | 输入和输出 | 实现 |
| --- | --- | --- |
| 1 | 视频帧 → 驾驶员身份、SQLite 个人档案和可信来源的基线。未识别或候选切换进入匿名会话 | `YfDriverSession.identify` |
| 2 | 公共感知帧、档案 → `risk_level`、`active_events`、`llm_summary`、`session_changed` | `yf` 的 `FatigueDetector` 与 `RiskDecision` |
| 3 | 当前主风险事件 → 补充 `archive_event_id` → 同步语音 | `YfDriverSession.prepare_event` → `yf` 的 `VoiceManager.sync_risk` |
| 4 | 事件变化、带 `event_id` 和 `playback_id` 的语音终态 → SQLite | `YfDriverSession.record_frame` |
| 5 | 过滤后的状态和归属已确认的历史 → DeepSeek 或本地答案；SQLite 行程统计 → 本地报告和可选 DeepSeek 摘要 | `YfDriverSession.answer` / `report` |

- 一级事件可落库，二级提醒由 `VoiceManager` 根据 Decision 给出的 `voice_id` 和优先级调度。一次连续疲劳过程的一级、二级共用事件 ID，各级只写一次检测记录。事件类型沿用 Decision 的胜出类型，疲劳等级升级使用统一的 `fatigue` 归档类型，原类型保存在记忆记录中。
- 风险级别为有效的 `0`、身份或数据流切换、主风险类型变化或行程结束时结案。缺测或 Decision 恢复期内空事件列表保留已有事件。用 `playback_id` 去重语音回执，同一事件可以有多个真实播报。
- `risk_audit.sqlite3` 保存风险事件及语音回执，`trip.sqlite3` 保存按身份及数据来源隔离的会话和记忆。每次联调使用新的输出目录。传入 `--identity-db` 可复用已有注册档案。问答在本次回放结束前读取会话快照，报告在关闭会话后生成。实时语音问答和跨多次回放汇总独立验收。
- DeepSeek 需显式启用。云端交互发送问题文本和过滤后的上下文，报告发送聚合统计。联调中的真实录像使用本地问答。程序记录播放结果和上报时间，驾驶员是否实际听到及其响应需要独立验证。

## 复现

PowerShell 在仓库根目录执行，使用已有 `smart-dms` 环境：

```powershell
python -m unittest discover -s tests -p test_yf_driver_integration.py
python -m unittest discover -s tests -p test_risk.py
```

以下命令使用已授权的注册照片和独立录像。YuNet/SFace 使用此前验证的 OpenCV Zoo 权重，文件名与 SHA-256 可查 [identity/model.py](../identity/model.py)。`--head-model` 指向团队已验证的 MediaPipe 权重。缺少团队视线和行为模型时可使用 `--cpu-review`，保留真实头部及眼嘴几何观测。输出目录需为新路径。

```powershell
python main.py --driver-review-out tests/results/yf_driver_video `
  --video 'C:/path/replay.mp4' --register 'C:/path/enrollment.jpg' `
  --head-model 'C:/path/face_landmarker.task' --models 'C:/path/opencv-models' `
  --cpu-review --ask '我现在的状态怎么样？'
```

可选真实 DeepSeek 烟雾测试使用合成输入。先在本机配置 `DEEPSEEK_API_KEY`，再运行下列命令。该测试发起文本问答及报告摘要请求。

```powershell
python -m tests.yf_driver_cloud_smoke --out tests/results/yf_driver_cloud
```

## 本机验证结果

| 验证 | 结果 |
| --- | --- |
| 3 个新增回归测试 | 通过。涵盖一级静默、升级复用事件 ID、缺测保持、恢复结束、SQLite 回执去重、身份切换隔离和 DeepSeek 超时本地降级。播放测试使用受控播放器 |
| 团队回归 | Risk 17 通过，Fatigue 22 通过，Fatigue Scenarios 13 通过，Gaze/Behavior 21 通过，Dialogue 15 通过、1 跳过 |
| 团队 Voice 回归 | 20 通过、3 失败。队列优先级和合成/等待共用过期时间两项失败，在干净的 `5168a10` 上复现。第三项 Windows 中文原生播报因现有环境缺少 pywin32，在同一基线复现 |
| 独立本地样本 | 192 帧，149 帧匹配并加载档案，43 帧低于阈值。单人录像的逐帧结果。眼部有效观测累计峰值 4.667 秒，低于 5 秒门槛，行为模型本轮关闭。192 帧风险均为 `unknown`，无事件和播报记录。生成了 SQLite、本地问答及行程报告 |
| 真实 DeepSeek，合成输入 | 问答与行程摘要均返回。使用真实 Decision 生成一次一级历史疲劳事件和真实 SQLite 记录。真人录像、照片与特征未参与云端测试 |

## 驾驶员档案保存与切换

五项设置在本地身份 SQLite 的 `identity_profiles.profile_json` 下按 `user_id` 保存。已有档案缺少的新字段按空值加载。单项编辑在事务中合并到原档案，保留其余参数及人脸模板。身份确认后才把档案给公共管线。EAR 和眨眼率只在标定来源与数据流一致时进入个性化基线，语音偏好、座椅前后位置和空调设定用于本地读取与展示。座椅单位为百分比，空调目标温度单位为摄氏度。示例不连接真实车机。

```powershell
python -m unittest tests.test_yf_driver_profiles
python -m tests.yf_driver_profile_demo --out tests/results/yf_driver_profiles
python -m identity --db tests/results/yf_driver_profiles/drivers.sqlite3 profile-show --user-id test-B
python -m identity --db tests/results/yf_driver_profiles/drivers.sqlite3 profile-set --user-id test-B --ear-base 0.327 --blink-rate-base 22 --calibration-source synthetic --voice-style warm --seat-position-pct 68 --cabin-temperature-c 25
```

测试使用独立的合成注册和探测特征，实际执行 IdentityService 匹配，并在公共管线中从重开的 SQLite 读取档案。A 加载 EAR 0.218、14 次/分钟、`calm`、35%、22.5°C；B 加载 EAR 0.327、22 次/分钟、`warm`、68%、25°C。候选未确认及未知样本均为匿名，切回 A 后加载其原有设置。相同的合成 EAR 0.18 经原有 EyeState，在 A 的档案下判为睁眼，在 B 的档案下判为闭眼。该结果只验证个人基线确实参与阈值计算，真人眼型泛化仍待验证。

在独立数据库副本中用 CLI 把 B 的空调设定改成 23.5°C，退出后重新查看确认已保存，其他项目保留。相关回归共 73 项通过、1 项跳过。Demo 产生 `DRIVER_PROFILE_DEMO.md`、JSON 和本地 SQLite。数据库与合成模板只用于演示，语音偏好的自动应用及座椅、空调执行仍待后续集成。

## 情绪适配问答

`YfDriverSession.answer(question, emotion=None, upstream=None)` 接受可选的上层情绪标签。回放命令可在原有 `--ask` 后加 `--emotion anxious`，或直接在问题里写「我有点紧张，你为什么提醒我？」。`--emotion` 作用于本次命令的所有问题。省略时只匹配问题中的明确第一人称情绪自述，无可用信号时使用普通语气。

| 上层标签 | 中文自述示例 | 回复语气 |
| --- | --- | --- |
| `neutral` | 无可用自述 | 普通 |
| `anxious` | 我有点紧张 | 平缓解释 |
| `frustrated` | 我有点烦躁 | 直接、平和 |
| `sad` | 我感到难过 | 温和支持 |
| `happy` | 我很开心 | 友好 |

情绪只调整问答措辞。活跃的一级或二级风险保留原有本地回答路径和普通语气，Decision、风险播报与行程报告的事实口径继续沿用现有实现。问答 JSON 返回 `tone` 供上层接入，DeepSeek 启用时使用预设风格指令；超时或请求失败时保留相同语气的本地回答。当前支持文本自述和上层枚举。离线情绪播报见下一节，语音情绪检测仍待开发。

```powershell
python -m unittest tests.test_yf_answer_tone
python -m tests.yf_driver_cloud_smoke --out tests/results/yf_emotional_answer --emotion anxious
```

本机通过 28 项相关回归。其中 6 项新增问答测试覆盖四种情绪、自然语言自述、未知情绪、DeepSeek 请求和本地回退，以及活跃风险的回答隔离。本地真人录像回放同时生成普通和安抚语气的答案，两条都保留「上游风险状态为未知。当前 EAR 为 0.348」。另用合成驾驶数据调用真实 DeepSeek，成功生成安抚语气的历史问答与行程摘要；真人回放只在本机处理。

## 普通回答的离线情绪播报

四种情绪共用一个中文音色和同一句回答，通过语速、音高、响度和句间停顿形成差异。紧张对应安抚，烦躁对应平和，难过对应温和，开心对应轻快。使用 Windows System.Speech，所选 PowerShell 需能执行仓库里的本地脚本。本机使用现有 PowerShell 7 和 Microsoft Huihui Desktop，无需云服务或更改执行策略。[Microsoft System.Speech 文档](https://learn.microsoft.com/en-us/dotnet/api/system.speech.synthesis.speechsynthesizer?view=netframework-4.6)

| 自述情绪 | 回复语气 | 同句样音时长 | 估计基频中位数 |
| --- | --- | ---: | ---: |
| 紧张 | 安抚，略慢，有停顿 | 6.72 秒 | 195 Hz |
| 烦躁 | 平和，较直接 | 5.18 秒 | 180 Hz |
| 难过 | 温和，声音较轻，停顿较长 | 7.69 秒 | 178 Hz |
| 开心 | 轻快，语速和音高较高 | 4.20 秒 | 218 Hz |

听感对照使用固定句「我找到这次驾驶记录了。我们一起看看。」。合成的四段均为 24 kHz、16 位、单声道 PCM WAV。基频是本机样音中有声帧的估计值，用来说明音频差异。真人听感偏好仍待评估。

### 复现

```powershell
python -m tests.yf_reply_speech_demo --out tests/results/yf_reply_tone_demo --voice 'Microsoft Huihui Desktop'
python -m unittest tests.test_yf_reply_speech tests.test_dialogue
```

合集 `smartdms_reply_tone_demo.wav` 在每段前播报标签，并包含四段独立样音和 `demo_timeline.json`。在本页录像命令末尾加 `--export-answer-wav`，可以把已有 `--ask` 的实际回答导出为 `answer_01.wav` 等文件。已用本地录像和「我有点紧张，我现在状态怎么样？」验证安抚语气的问答音频导出。

外接 `LLMBridge` 可在普通对话的 `Reply` 中传递 `tone`，值沿用问答结果的 `reassuring`、`calm`、`supportive`、`warm`。普通回答仍进原有播放队列，带语气的回答也通过了风险抢占测试。本轮 48 项相关测试通过，1 项跳过。缺少语气或本地情绪合成不可用时沿用普通合成。风险提醒仍使用 Decision 给出的音频编号和原语音库。

## 风险提醒抢占验证

| 场景 | 本机结果 |
| --- | --- |
| 公共管线 + 真实疲劳检测和 Decision + 受控播放器 | 合成眼部输入从睁眼切换到持续闭眼。真实 Decision 升至二级并选中 `A05`。正在播报的回答被取消，旧的排队回答被丢弃，风险期间新回答被拒绝。风险恢复后正常结案，同一事件 ID 只记录一条 `A05` 完成回执 |
| 同一合成输入 + 真实 Pygame 音频设备 | 用 Windows 离线中文语音播固定回答和 `A05`（「请睁开眼睛，看前方！」）。真实音频后端完成一次 `A05` 播放，SQLite 记录一次成功、零次失败 |
| Windows 系统混音核对 | 对 4.60 秒系统混音做本地波形匹配。普通回答开头片段的相关系数约 0.94–0.98，至少四段 `A05` 约 0.96–0.98；普通回答 1.10～1.65 秒的后续片段最高约 0.16。确认音频输出中出现了回答开头和随后播出的提醒，后续片段未匹配 |
| 回归范围 | 本轮 22 项相关测试通过，包括 17 项 Risk、3 项既有联调、1 项队友的 VoiceManager 抢占测试和 1 项新增公共管线抢占测试 |

真实音频设备的一次运行中，从开始处理首次进入二级风险的输入帧到播放器返回取消为 0.819 ms，到调用 `A05` 播放为 0.872 ms。数值为程序端计时。系统混音用于验证实际输出内容。这次没有使用麦克风、真人驾驶或真实 DeepSeek 回答，也未验证物理扬声器现场收听效果。

在仓库根目录运行受控测试：

```powershell
python -m unittest tests.test_yf_voice_preemption
python -m tests.test_yf_voice_preemption --out tests/results/yf_voice_preemption_controlled
```

检查真实音频后端时，准备两个不同的本地 WAV。回答应长于一秒，提醒用与 [默认提示](default_texts.json) 中 `A05` 一致的文本。指定新的输出目录。输出包括 SQLite、行程报告和 `playback_timeline.json`。

```powershell
python -m tests.test_yf_voice_preemption --out tests/results/yf_voice_preemption_device --reply-wav 'C:/path/reply.wav' --reminder-wav 'C:/path/a05.wav'
```

真实多视角、未知司机、真实换人、真人录像中的真实风险触发及物理扬声器现场收听仍待验证。回放中使用估算相机内参。本次仅为独立联调分支的回归，合并前需让团队确认公共入口及 VoiceManager 事件关联字段。
