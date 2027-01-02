# 第一阶段语音对话

入口为 `pipeline.interaction`。一次唤醒处理一次提问。对话模块处理音频、文本和播放状态，外部组件负责 LLM 请求与 UI。系统默认不打开麦克风，不保存录音，不主动向网络发送文本。无需修改驾驶风险决策。

## Windows 环境及模型

项目环境为 Windows x64 和 Python 3.10。使用项目根目录的 `python -m pip install -r requirements.txt` 安装依赖。语音部分采用 `sherpa-onnx==2.0.4`、`sounddevice>=0.5.6,<0.6`、`pypinyin>=0.55,<0.56`，沿用 pygame 和 Windows 的 pywin32。模型使用 CPU，默认每个模型一个推理线程。需要可用的麦克风和允许桌面应用录音的权限。动态回复默认使用 Windows SAPI 可见的中文音色，优先简体中文。

模型按[权重说明](../../weights/README.md)分发，不随 Git 提交。两个目录均需独立的 tokens.txt。加载时会检查下表三个文件，前缀分别为 encoder、decoder、joiner。

| 目录 | 模型文件名 | 用途 |
| --- | --- | --- |
| `weights/kws/` | `{前缀}-epoch-12-avg-2-chunk-16-left-64.int8.onnx` | 检测可配置的中文唤醒词 |
| `weights/asr/` | `{前缀}-epoch-99-avg-1.int8.onnx` | 唤醒后识别单句中文 |

设备优先采集 16 kHz 单声道浮点音频。若设备只接受其他采样率，采集设备原生采样，由识别引擎在流内重采样。采集回调只写有界队列，溢出时丢弃本轮残缺音频，避免向外部接口发送断句。

## 本地语音情绪与回复风格

语气情绪识别默认关闭。设置 `interaction.review_emotion_enabled: true` 后，仅在桌面端语音复盘和 `--review-voice` 中启用 [SenseVoice INT8](../../weights/README.md)。行车对话默认关闭声学情绪分析。语音识别仍使用原来的流式模型。情绪分析只在内存中使用音频，独立于云端转写授权。缺少权重、有效语音不足 0.6 秒或标签不明确时，继续使用文字自述和驾驶员偏好。

明确的情绪自述优先。高兴、难过和生气的声学标签分别对应轻快、温和鼓励和平和的回复。仅凭声学标签推测害怕时使用温和鼓励，驾驶员明确说自己害怕或紧张时使用安抚语气。语音标签不写入档案或报告。DeepSeek 只接收对应的表达指令和原有的授权内容。风险警告仍优先播放。

情绪分析最多等待 `interaction.dialogue.emotion_timeout_sec` 秒，默认 0.6 秒。超时后继续回答，忽略迟到的结果。上一轮推理仍在运行时跳过本轮分析。换驾、系统播放或危险警告会取消分析中的问答。

在对话状态中可查看 `emotion` 和 `reply_tone`。取消、换驾或下一轮开始时重置。临时风格和语速指令由本机处理，适用于本地问答和 DeepSeek 报告复盘。复盘期间调整偏好会保留最近两轮问答，方便继续追问同一事件。

## 报告复盘音色

语音复盘使用 MOSS-TTS-Nano，启动时先加载模型，再打开麦克风。若模型不可用，程序会提示检查本地配置。

MOSS 使用 CPU 流式播报。在主环境安装 `sentencepiece==0.2.3`，将 [MOSS 官方推理代码](https://github.com/OpenMOSS/MOSS-TTS-Nano/blob/main/ort_cpu_runtime.py) 放在 `weights/tts/moss/ort_cpu_runtime.py`。将 [语音模型](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX) 和 [音频编解码模型](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX) 分别放在 `weights/tts/moss/models/` 下的同名目录。用同一音色的三段单声道 16 位 WAV 作为参考，放在 `weights/tts/moss/prompts/` 下，文件名为 `calm.wav`、`reassuring.wav` 和 `warm.wav`。启动时一次性编码参考音频。

流式计时中的 `first_audio_ms` 是从开始合成到第一段音频就绪的时间，`synthesis_ms` 是整句生成时间，`playback_underflows` 是播放缓冲耗尽次数。等到开始播报的时间包含识别、问答和首段合成。

```yaml
interaction:
  review_tts:
    engine: moss
    prompt: weights/tts/moss/prompts
    timeout_sec: 45.0
```

## Windows 语音复盘测试

在项目根目录用 PowerShell 准备主环境。将 `.env.example` 复制为 `.env`，在本机填写 `DEEPSEEK_API_KEY`。已配置过的电脑沿用现有文件。按[模型说明](../../weights/README.md)准备 `weights/kws`、`weights/asr` 和可选的 `weights/sensevoice`。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r ui/requirements.txt sherpa-onnx-core==2.0.4 sentencepiece==0.2.3
.\.venv\Scripts\python.exe -m tests.yf_driver_cloud_smoke --voice --out "tests/results/voice-$([guid]::NewGuid())"
```

启动时确认显示 `MOSS-TTS-Nano · CPU · 流式播报`。先说“你好小安”，播报结束后问“你那里有我的驾驶报告吗”，再追问“为什么提醒我疲劳”。说“结束对话”退出。每轮耗时保存在输出目录的 `voice-timing-*.jsonl`。完整桌面端使用 `.\.venv\Scripts\python.exe -m ui.desktop`，在确认驾驶员身份后打开“行程复盘 → 语音复盘”。

## 可选的 DeepSeek 语音识别

驾驶员联调入口使用 `--live-dialogue --cloud-asr --qa-driver-id <ID>`，在本机配置 `DEEPSEEK_API_KEY`，停车时单独确认上传授权。默认使用本地识别。语音、问答和摘要分别授权，换驾、撤销或结束会话后语音授权失效。

本地唤醒和流式识别先确定句末。只有已确认的驾驶员在风险为 0 时才会上传唤醒后的单句音频，可能包含唤醒词尾音和背景声。音频在内存中转换为 WAV。请求失败、超时或返回无效文本时使用本地识别结果。对话状态的 `asr_source` 显示 `local`、`deepseek` 或 `local_fallback`。

添加 `--cloud-vad` 可改用 WebRTC 语音活动检测判断句末。该模式在支持的采样率（8、16、32、48 kHz）下直接交给 DeepSeek 转写，失败时才用本地模型处理同一段音频。其他采样率沿用本地流式识别。Mac 双轮诊断入口 `python -m tests.yf_live_dialogue_demo` 同样支持 `--cloud-asr --cloud-vad`。

## UI 入口

[配置文件](../../configs/params.yaml) 中 `interaction.enabled` 控制整个语音管理器，`interaction.dialogue.enabled` 控制是否允许开启对话。启用对话开关后仍需上层主动启动。建议先绑定外部接口，再启动监听。未绑定时可以独立测试唤醒和识别，完整文本留给 UI 读取，状态标记 `bridge_not_bound`。

| VoiceManager 方法 | 约定 |
| --- | --- |
| `list_microphones()` | Future，结果为含 id、name、sample_rate、host_api 的设备列表 |
| `select_microphone(device_id)` | None 表示系统默认设备。运行中切换会取消本轮并重开输入流 |
| `set_wake_words(words)` | 接收中文字符串列表，每个词 2～16 个汉字。运行中更换会重建关键词检测器 |
| `set_llm_bridge(bridge)` | 绑定外部接口，传 None 解除。切换时取消未完成的旧请求 |
| `start_dialogue()` | Future，成功时结果为 True。麦克风或模型无法初始化时返回异常，本地危险提醒仍可工作 |
| `cancel_dialogue()` | 仅取消当前对话，清除本轮文本和待播回复，不中止危险提醒 |
| `stop_dialogue()` | Future，完成时已释放麦克风。等待完成后可再次启动 |
| `get_dialogue_status()` | 读取状态快照。包含 state、keyword、partial_text、final_text、reply_text、request_id、last_error、wake_words、microphone、bridge_bound、danger |
| `get_partial_text()`、`get_final_text()`、`get_reply_text()` | 分别读取实时识别、完整提问、回复文本。正常结束后保留本轮结果，换人或取消时清空 |

启动、停止和设备枚举均无需 UI 线程阻塞等待。Future 完成后在 UI 主线程取结果。运行中的设备或唤醒词选择只在当前进程生效，若需改变启动默认值请调整配置。关闭项目时由 `pipeline.close()` 统一释放资源。

## LLM 接口约定

外部适配器实现 [LLMBridge](llm_bridge.py)。三个方法都应快速返回，网络请求及上下文由外部模块处理。普通回答可附带可选的 `tone`（`reassuring`、`calm`、`supportive`、`warm`），由语音队列选择离线中文语气。只有 ASR 确认结束的非空文本会提交，局部结果仅用于显示。不携带录音、视频或风险详情。若需驾驶信息，由外部组件读取已有 `state["llm_summary"]`。

| 方法 | 输入 | 返回 |
| --- | --- | --- |
| `submit_text(request)` | 包含 request_id、user_id、text 的字典，身份未确定时 user_id 为 None。启用情绪分析后可附加当轮 emotion | 原样返回本轮生成的 request_id，单轮仅提交一次 |
| `poll_reply(request_id)` | 本轮 ID | 暂无结果返回 None 或 pending。返回字典需带相同 request_id 及 status，completed 另需 1～500 字 text |
| `cancel_request(request_id)` | 待取消的 ID | 释放本轮请求和缓存，返回 None |

例如，收到「你好小安，我的疲劳程度怎么样」后，外部适配器会收到如下结构。实际请求 ID 是每轮独立生成的字符串。

```json
{"request_id":"a01","user_id":null,"text":"我的疲劳程度怎么样"}
```

外部服务完成后的返回示例。

```json
{"request_id":"a01","status":"completed","text":"我收到你的问题了。"}
```

只接受本轮 ID。外部服务可返回 failed 或 cancelled 结束本轮。超时、用户取消、换人、切换设备或进入危险级时，系统会取消待处理请求，丢弃过期结果。回复交给 `play_llm_text()` 后，由指定的合成器和已有串行播放线程处理。32 条固定提醒库继续专用于本地风险提示，导入其他音色的音频不会改变对话合成音色。

## 状态与实验参数

正常流程为 STARTING → IDLE → LISTENING → WAITING_LLM → SYNTHESIZING → SPEAKING → PAUSED → IDLE。报告复盘等待情绪结果时，进入 WAITING_LLM 前会短暂处于 ANALYZING。另有 RESETTING、STOPPING、STOPPED、ERROR。WAITING_LLM 时只轮询外部适配器。SPEAKING 包含排队和播放。PAUSED 表示危险期间或系统音频播放及回声等待期间暂停识别。

- 默认唤醒词为「你好小安」「小安小安」。保留 0.8 秒音频，依据最后一个关键词音素的时间戳和 0.10 秒尾音补偿截取后续内容。连读和不同口音需要实测。
- 唤醒后 5 秒无有效话音则返回监听。默认句末静音阈值为 0.8 秒，单次最长 15 秒。外部回复每 100 毫秒轮询一次，20 秒超时。回复合成和排队共用现有 llm_ttl_sec。
- 2 级危险会取消对话并优先播放本地提醒。播放时暂停识别，播放结束后默认再等 0.3 秒。危险仍未解除时继续暂停。报告复盘自动恢复监听，允许在播报结束后连续追问。
- 可通过 last_error 区分 speech_timeout、audio_overflow、submit_failed、reply_timeout、poll_failed、invalid_reply、synthesis_failed、playback_failed 等。实际初始化错误在启动 Future 和状态中可见。

[回归测试](../../tests/test_dialogue.py)覆盖状态切换、设备切换、超时、错误回复、抢占与取消。真实模型用例使用上游 KWS 自带的 5.wav，临时切换为录音中出现的词「周望军」，检查后续语句能够通过流式识别交给外部接口。此用例不访问物理麦克风、扬声器或外部 LLM。实车前需在 Windows 目标机复测默认唤醒词、音色、车内噪声、连读、音频回授和设备重连。
