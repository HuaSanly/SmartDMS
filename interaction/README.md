# 语音管理与 UI 接入

[yf Decision 与驾驶员交互联调](YF_DRIVER_INTEGRATION.md)记录了风险提醒、DeepSeek 问答、行程报告的接口与复现步骤。[云端授权与出站验证](YF_DRIVER_INTEGRATION.md#云端数据授权与出站验证)列出问答和报告的独立授权入口。普通驾驶员问答支持根据明确的情绪自述或上层标签调整措辞，见[情绪适配问答](YF_DRIVER_INTEGRATION.md#情绪适配问答)。

麦克风、中文唤醒、实时识别和外部 LLM 轮询见[第一阶段语音对话](dialogue/README.md)。本模块初始化时不会打开麦克风。UI 调用 `pipeline.interaction.start_dialogue()` 后才开始监听。

UI 复用 `manager = pipeline.interaction`。只有 [interaction.enabled](../configs/params.yaml) 开启且初始化成功时才有这个对象。界面层不需要创建第二个管理器、调用命令行或直接修改音频目录。

## 1. 职责边界

- [decision](../decision/RISK.md) 计算综合风险等级，选择主要事件、语音编号、优先级和冷却类别。
- [pipeline](../pipeline.py) 每帧调用 `manager.sync_risk(state, user_id)`，把播报状态写回 `state["llm_summary"]["voice"]`。
- [interaction](voice_manager.py) 根据用户偏好选择语音库，负责合成、导入、校验、排队、播放和抢占。关闭语音不影响决策。
- 外部服务负责个性化文案和对话。可将 [32 条提示词](voice_library_prompt.md) 交给外部服务。本模块只接收已生成的文案或音频，不起草文案，不调用语言模型，无需 API 密钥。运行时默认文案独立存放在 [default_texts.json](default_texts.json)。

## 2. 两种建库方式

**从文字创建。** 传入 32 条成品文案，或使用默认参考文案。内置方案通过 Python 的 `pywin32` 调用 [Windows SAPI](https://learn.microsoft.com/en-us/previous-versions/windows/desktop/ms723595%28v%3Dvs.85%29)，将音频写入内存，再用 Python 的 `wave` 封装为 WAV。构建库时一次性合成，驾驶提醒直接播放本地文件。也可注入 `tts(text) -> bytes`，由外部 Python 合成器返回完整 WAV。

**直接导入。** UI 选择已有 WAV 文件夹，或传入编号到音频的映射。导入和播放均无需 Windows 语音包。原先生成的 Tingting、Flo 文件仍可直接使用，两者来自此前的 macOS 本地合成。最新代码没有 macOS 系统命令依赖。

## 3. 按钮与 Python 接口

以下接口属于 [VoiceManager](voice_manager.py)。表中标记 Future 的操作在后台运行。界面可用定时器检查 `future.done()`，完成后读取 `future.result()`，捕获异常并显示错误。也可以通过 UI 框架的信号回到主线程刷新界面。避免在按钮回调中等待未完成的任务。

| UI 操作 | 接口 | 返回及行为 |
| --- | --- | --- |
| 查看系统音色 | `list_system_voices()` | Future，结果为含 `id`、`name`、`language` 的列表。非 Windows 返回空列表 |
| 首次生成默认库 | `create_default_library(voice=None, rate=None)` | Future，使用固定文案建立受保护的 default，已有默认库时拒绝覆盖 |
| 创建自定义库 | `create_voice_library(name, texts=None, voice=None, rate=None, title=None, tts=None)` | Future，结果为 32 条音频的版本清单。省略 texts 时用默认文案 |
| 导入音频 | `import_voice_library(name, source, title=None, update=False)` | Future，source 为目录或完整映射。更新已有自定义库时指定 update=True |
| 用新文案替换 | `update_voice_library(name, texts=reviewed_texts, voice=voice_id)` | Future，全部成功后才发布新版，失败时旧版保持可用 |
| 刷新库列表 | `list_voice_libraries()`、`get_current_library(user_id=None)` | 库 ID 列表、当前生效的 ID。没有可用选择时返回 None |
| 查看库详情 | `get_voice_library_info(name)` | Future，返回名称、版本、音色、编号、文案、时长与校验值。仅导入音频时文案可为空 |
| 试听 | `preview_voice(name, voice_id)` | 返回是否入队。只试听指定库和编号，不切换偏好，不计入正式提醒冷却，不写入驾驶摘要 |
| 停止试听 | `stop_preview()` | 只取消试听，不中断驾驶提醒 |
| 应用语音库 | `select_voice_library(name, user_id=None)` | 保存选择。正在播放的音频继续，下次读取时使用新库 |
| 恢复默认 | `restore_default_library(user_id=None)` | 切换至已安装的 default |
| 删除自定义库 | `delete_voice_library(name)` | 删除该库及历史版本。默认库和仍被选择的库受保护 |
| 查看播放状态 | `get_playback_status()` | 空闲时可返回 None。状态包括 queued、playing、played、cooldown、failed |

建议的界面流程为「创建或导入 → 读取清单 → 试听 → 应用」。新建自定义库不会自动切换。更新已经选用的库会在校验成功后直接生效，如需先试听请先用新 ID 建库。切换、恢复和删除会同步写本地索引，删除较大的库时可交给 UI 的后台任务。

## 4. UI 输入约定

- `name` 为内部库 ID，1～48 位，首字符为小写字母或数字，其余可含小写字母、数字、下划线和短横线，避开 Windows 保留名。中文显示名可传 `title`。
- `user_id` 省略时使用全局选择，单独设置的用户偏好优先。主程序通过 `profile.user_id` 传入身份，未识别用户时使用全局库。
- `voice` 使用系统音色列表中的 ID 或完整名称。默认自动选择已安装的中文音色，优先简体中文。Windows 语速 `rate` 为 -10～10 的整数，默认 0。没有可用音色时仍可导入 WAV 或注入 Python 合成器。
- `texts` 为 32 个固定编号到中文短句的字典或 JSON 字符串，编号见[默认文案](default_texts.json)。程序检查编号、重复键、长度和基础动作关键词，内容与实际发音仍需人工审核。
- WAV 目录直接包含 A01.wav 至 G01.wav 等 32 个编号文件。格式为 24 kHz、单声道、16 位 PCM，时长 0.1～15 秒，每条最多 2 MB。也可提供编号到 WAV 字节或可信本地路径的映射。音频 URL 仅在明确配置 `allowed_audio_hosts` 后允许白名单域名上的 HTTPS 443，默认关闭。
- 音频和选择保存在 `interaction/voice_library/`，由 Git 忽略。新环境需先创建默认库，或导入自定义库并应用。一个目录由同一个管理器写入。

## 5. 播放与外部回复

外部应用拿到回复后，可调用 `play_llm_voice(audio, request_id=...)` 提交音频字节或可信本地路径，或调用 `play_llm_text(text, tts=..., request_id=...)` 提交成品文本。后者返回 Future，结果表示是否已入队。它只做语音合成。两者均可传 `driving=True` 提高驾驶相关对话的优先级。

- 本地危险提醒、试听和外部回复共用一个 [pygame 播放线程](player.py)。只有 2 级危险并有有效事件时才自动发出警告。危险级打断并丢弃试听和普通对话，拒绝新试听与对话。
- 项目配置 `interaction.post_alert_assist` 启用警告后的本地关怀。警告播放完成且风险恢复到 0 后，每个事件最多跟进一次。换驾、风险未知或出现新危险时取消。语音对话已开启时，可在播报结束后再次唤醒并回答“好”或“解释一下”，查询本次提醒的依据。跟进不增加风险提醒计数。
- 待播上限 12 条，待合成对话也限制为 12 条。同级先入先出。本地提醒和试听默认 3 秒过期，对话自提交起 20 秒过期，包含合成时间。
- 同类提醒去重。成功播放后开始冷却，闭眼 5 秒、点头 8 秒、用机 15 秒等均可配置。失败后同一编号默认等 2 秒，有持续风险才重试。
- 个性化音频损坏时，正式提醒依次尝试默认同编号、默认 G01。试听不回退。所有音频不可用时记录失败，风险决策继续。
- `pipeline.reset()` 清理会话，`pipeline.close()` 释放线程与设备。Python 3.10 依赖见 [requirements.txt](../requirements.txt)，Windows 语音合成无需 GPU。测试见 [test_voice.py](../tests/test_voice.py)，包括仅在 Windows 且具备中文语音时执行的原生合成验证。
