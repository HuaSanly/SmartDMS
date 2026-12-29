# Mac 内置摄像头与 Windows SmartDMS 联调

Mac 浏览器采集画面，Windows 运行完整 CPU 管线。入口为 [interaction.mac_lan](mac_lan.py)，使用 [本地采集页](mac_camera.html)。通过 `SmartDMSPipeline.process_frame` 处理实时帧，沿用身份匹配、档案、风险判断、语音管理和本地报告。普通启动仍使用原来的相机入口。

## 准备

- Windows 11，Python 3.10，已有项目运行环境。实测使用 Python 3.10.22、OpenCV 4.11.0、ONNX Runtime CPU 1.23.2。无需独显。Mac 只需支持摄像头的浏览器。
- 在 Windows 仓库根目录激活 `smart-dms`。额外依赖为 aiohttp 3.14.5 和 Pillow 12.3.0，使用环境内的 OpenSSL 3。若环境已具备依赖，可直接运行。
- 按 [权重说明](../weights/README.md) 准备 `face_landmarker.task`、`hand_landmarker.task`、`l2cs_gaze360.onnx`、`behavior_coco.onnx` 和 `yolo26n-pose.onnx`。YuNet 与 SFace 放在独立目录，文件名和校验值见 [identity/model.py](../identity/model.py)。可按 [语音库说明](README.md) 准备本地风险提醒。
- 使用已获授权的独立注册照。照片和录像放在仓库以外。每轮在 `tests/results/mac_lan/` 下新建独立目录，保存注册特征、SQLite 行程记录、报告和运行统计。该目录由 Git 忽略。页面只请求摄像头，画面不落盘，不启用麦克风或云端请求。

```powershell
conda activate smart-dms
python -m pip install 'aiohttp==3.14.5' 'Pillow==12.3.0'
openssl version
Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | Select-Object InterfaceAlias, IPv4Address
```

如果 OpenSSL 找不到配置文件，先核实 `$env:CONDA_PREFIX\Library\ssl\openssl.cnf` 存在，再在当前 PowerShell 窗口执行 `$env:OPENSSL_CONF = "$env:CONDA_PREFIX\Library\ssl\openssl.cnf"`。

## 实时联调

两台设备连接同一可信局域网。将下方占位值替换为本机路径和 Windows 的 Wi-Fi IPv4 地址。只在指定地址监听。启动后会显示一次性链接和临时证书的 SHA-256 指纹，等待连接最长 7 分钟。

```powershell
$models = 'C:/local/identity-models'
$photo = 'C:/local/enrollment.jpg'
$address = '替换为 Windows 的 Wi-Fi IPv4 地址'
python -m interaction.mac_lan --bind $address --port 8443 --models $models --register $photo
```

1. 在 Mac 上打开完整临时链接。若出现证书提示，核对 Windows 控制台显示的指纹，仅在一致时为本次访问继续。若浏览器无法核对或要求修改系统信任设置，停止本轮。不要公开链接。
2. 点击「开始传输」，允许摄像头，保持页面在前台。正视镜头后自然转头，等待默认 40 秒自动结束（可用 `--seconds 90` 延长）。可提前点击「结束」。Windows 的预览窗口关闭后仍会接收，使用 `--no-preview` 可关闭预览。
3. 查看控制台输出目录内的 `lan_stats.json` 和 `trip_report.md`。若无法访问，检查是否使用了本轮地址、端口、局域网隔离和现有入站规则。接收器不修改系统防火墙。

页面以约 10 帧/秒发送 640×480 JPEG，使用 HTTPS 和加密 WebSocket。仅接受同源、一次性连接码验证通过的单个发送端。收到的最新帧替换尚未处理的旧帧。统计中的 `dropped` 是接收端覆盖的帧数，不能据此计算网络丢包率。

## 受控对照与回归

使用同一段至少 187 帧的授权本地视频，注册照独立于测试画面。三组共用同样的 32 帧，每隔 6 帧取样，缩放为 640×480 后以 JPEG 质量 82 编解码。模拟相邻处理帧时间间隔 0.4 秒，排除前 2 帧预热。每组重新初始化管线。

```powershell
$video = 'C:/local/independent-test.mp4'
python -m interaction.mac_lan --replay $video --models $models --register $photo
python -m unittest tests.test_mac_lan -v
```

- `baseline` 使用间隔为 4 的输入帧号，模拟网络接收快于推理时的跳号，OpenCV 16 线程。
- `sequential` 使用连续处理帧号，OpenCV 1 线程。保留原有时间戳、行为模型步长 2 和缓存过期规则。
- `parallel` 在上一组基础上并行执行同帧身份识别和必要的行为推理。跟踪、档案和事件更新仍按帧顺序执行。仅在本次实例内预取，调用结束后恢复原方法。此适配依赖当前行为追踪器的内部缓存字段，升级该模块后需复测。

三组均使用 4 个 ONNX 推理线程，沿用同一套权重与识别阈值。回放 FPS 为 1000 除以管线平均处理耗时（毫秒）。实时 FPS 为处理帧数除以接收时长。两种指标均不代表端到端显示延迟。

## 测试报告

**真人实时联调**。Windows CPU，Mac 内置摄像头，估算内参。两次现场试验的时长与面部动作不同，不能把速度差异全部归因于优化。数据来自本地联调原型，整理后的入口另做了下方回放与本机传输复测。

| 指标 | 初次联调 | 优化后完整联调 |
| --- | ---: | ---: |
| 时长 | 约 9.5 秒 | 40.031 秒 |
| 收到 / 处理 / 覆盖 | 93 / 25 / 68 | 384 / 140 / 244 |
| 实际处理 FPS | 约 2.6 | 3.497 |
| 处理 P50 / P95 | 391.58 / 430.58 ms | 277.50 / 343.43 ms |
| 匹配并加载档案 / 有效视线 | 25 / 24 | 140 / 134 |
| 未知 / 0 级 / 1 级 / 2 级 | 1 / 7 / 17 / 0 | 2 / 138 / 0 / 0 |

首轮提前结束原因未确认。完整联调中行为模型运行 70 次，眼部有效观测累计峰值 32.126 秒，疲劳观测仍为部分数据模式。没有风险事件或语音播报。单人结果不能推断通用识别准确率，当前帧率可能漏掉短眨眼，未验证眨眼率精度或实际驾驶风险。

**整理后入口的受控回放**。Windows CPU，同一段 192 帧授权录像，按上述命令测量 30 帧。此处只公开汇总结果，复现时用自己的授权素材。

| 模式 | 行为推理次数 | 平均耗时 | P50 / P95 | FPS |
| --- | ---: | ---: | ---: | ---: |
| baseline | 30 | 441.59 ms | 441.19 / 483.76 ms | 2.265 |
| sequential | 15 | 345.76 ms | 347.90 / 478.21 ms | 2.892 |
| parallel | 15 | 280.88 ms | 282.84 / 362.38 ms | 3.560 |

三组均为 22 帧加载档案、20 帧有效视线、14 帧 0 级、16 帧 1 级。计数一致不能证明逐帧结果完全相同。另一次原型回放测得 4.71 帧/秒，速度随主机负载变化。并行后的行为模块计时只包含主线程等待和状态更新，不能直接解释为模型推理耗时。

**本机传输与回归**。通过回环地址和临时证书指纹校验发送 15 张无脸合成 JPEG。实际处理 10 帧，覆盖 5 帧，未加载档案。行程报告标注实时摄像头来源。新增 3 项测试覆盖错误连接码、单发送端、最新帧替换、非法图像和推理调度恢复。全量 154 项通过，0 失败，0 跳过。

## 实时语音与 DeepSeek 授权联调

在已验证的 Windows 环境中，使用 [语音依赖准备步骤](YF_DRIVER_INTEGRATION.md#语音回归修复) 和 `weights/asr`、`weights/kws`。用 Windows 本机麦克风，Mac 只发送图像。通过本地环境变量或项目根目录的 `.env` 配置 `DEEPSEEK_API_KEY`，密钥留在本机。以下命令沿用上文路径变量。麦克风编号由本机设备列表确定。

```powershell
python -c "from interaction.dialogue.microphone import list_microphones; print(list_microphones())"
$mic = 23
python -m interaction.mac_lan --bind $address --models $models --register $photo `
    --live-dialogue --dialogue-mic $mic --cloud-qa --qa-driver-id D-01 --cloud-report
```

只有在停车状态确认本次问答授权后才输入 `YES`。默认注册 ID 为 D-01，身份确认后启动语音桥。Mac 页面显示麦克风就绪后，对 Windows 麦克风说「你好小安」，停半秒再提问。每轮结束时撤销普通问答授权。个人设置、当前状态以及没有可用事件的查询在本机回答。仅当已确认身份、风险为 0 且有匹配记录时，才可发送问题意图、事件类别、粗略时间和依据类别。

行程结束后先落库和生成本地报告。仅在本人片段符合条件时展示摘要预览，另行输入 `YES` 才会发送。忽略两个云端开关即可只做本地语音问答。没有音频、转写文本或图像上传。DeepSeek 只选择表述顺序，报告文字由本机根据事实生成。详见 [数据授权规则](YF_DRIVER_INTEGRATION.md#云端数据授权与出站验证)。

### 实测记录

整理后的入口在 Windows 11 CPU 上完成 40.031 秒真人联调。接收 384 帧，处理 194 帧，覆盖 190 帧，实际 4.846 帧/秒。处理 P50 224.90 ms，P95 265.60 ms。194 帧均加载档案，185 帧视线有效。风险未知 2 帧、0 级 192 帧，未记录风险事件。问答授权在身份确认后生效，语音进入监听，本轮未说话。行程结束时授权撤销，普通问答未发起请求。

本地报告生成后，单独确认四项摘要。DeepSeek 实际请求成功，报告追加了时长区间、提醒次数、主要类别与观测完整性。接收时长与等待人工授权的时间分开计量。已修正初版统计文件的帧率计算，实时帧率统一采用处理帧数除以接收时长。

第二轮重新授权问答，未授权云端报告。接收 384 帧，处理 90 帧，覆盖 294 帧，实际 2.248 帧/秒。匹配 22 帧、低相似度 38 帧、未检出人脸 30 帧，视线有效 21 帧。问答授权在约 3 秒时撤销。监听中出现唤醒和合成状态，但没有收到可靠的播放完成记录。没有可用历史事件，未触发普通问答的云端请求。没有放宽身份阈值或延长授权。

第三轮仅本地问答，接收 384 帧，处理 85 帧，覆盖 299 帧，实际 2.123 帧/秒。85 帧均匹配，79 帧视线有效。两次唤醒中一次报错，另一次返回播放完成并恢复监听。用户反馈等待时间长、声音断续且最后的问题未得到有效回答。播放器完成只代表程序端回执，语音体验未通过。

### 低延迟复测与结束处理

使用同一支 USB 麦克风的 16 kHz 输入，代替此前需要从 192 kHz 重采样的 WASAPI 输入。用合成语音测试「你的语音偏好是轻快。」一次普通 SAPI 合成耗时 0.218 秒，情绪版耗时 1.786 秒。该对照仅测合成耗时。可选的 `--fast-dialogue` 使用普通 SAPI、50 ms 回复轮询和 1024 采样点播放缓冲。语音库与风险优先级沿用原逻辑。麦克风编号需按本机实际设备替换。

```powershell
python -m interaction.mac_lan --bind $address --models $models --register $photo `
    --live-dialogue --dialogue-mic 1 --fast-dialogue
python -m unittest tests.test_mac_lan tests.test_dialogue tests.test_voice tests.test_yf_live_dialogue tests.test_yf_cloud_policy
```

第四轮本地复测接收 384 帧，处理 69 帧，覆盖 315 帧，实际 1.724 帧/秒，69 帧均匹配，64 帧视线有效。唤醒一次，识别到当前状态意图，已进入播报状态，随后画面结束，未收到完成回执。低延迟配置没有证明整体帧率或听感改善。

修正后的入口仅在纯本地会话结束时等待正在播放的普通回答，最多 10 秒。超时取消，未开始的回答不等待，云端会话按原授权边界退出。用本地合成语音、真实唤醒和识别模型、录像帧及受控播放器复测。稳定输入下，13 个处理帧中最后一帧结束时正在播放的回答完成一次，麦克风模拟输入关闭。另一次受控输入中风险状态改变，回复被取消。已测试超时和风险优先级。未保存录音或转写。仍需真人验证连续问答、扬声器完整性和延迟。普通问答的真实 DeepSeek 调用仍待有符合条件的事件时验证。

本轮全量回归 **157 项通过，0 失败，0 跳过**。以上各轮均为静止联调，行程报告中的 VoiceManager 次数只统计风险提醒，普通问答另见运行统计。

## Windows 耳机与 USB 麦克风独立复测

本轮关闭了 Mac 视频接收，使用测试档案 A、合成感知和真实 Windows USB 麦克风、Realtek 耳机。16 kHz 输入，普通 SAPI 播报，1024 采样点缓冲。测试期间没有摄像头推理或云端调用。时间从检测到唤醒开始，按程序状态采样，包含说话时间，不能直接当作说完后的等待时间。

| 轮次 | 唤醒至提交 | 提交至播报 | 回答和听感 |
| --- | ---: | ---: | --- |
| 初测基线 | 14.67 s | 1.44 s | 命中 0.218，听到完整清晰的回答 |
| 初测偏好 | 14.64 s | 0.29 s | 未命中，播放器完成，用户未听到有效回答 |
| 调整后基线 | 2.67 s | 1.16 s | 命中 0.218，听到完整回答 |
| 调整后偏好 | 14.92 s | 0.28 s | 未命中，用户听到重问提示 |

调整前后各完成两次播放器交接。第二个问题两次均未得到所需偏好，连续两轮问答未通过。主要等待发生在 ASR 提交前，接近 15 秒单句上限。低延迟模式对部分明确问句使用稳定文本提前结束，简化播报用语，修正合成样本中观测到的「偏偏偏偏好」。相同的本地合成短句可命中偏好，无法据此推断真人识别稳定性。

固定句诊断一度出现约 12 秒持续增长的识别结果，另一次只看到两个字符，唤醒后 0.92 秒即提交。两次都没有匹配目标。后一次只有一次唤醒，诊断脚本重复轮询了同一回执，按一次播放计。未保存真人录音或转写。需区分设备采集、唤醒切分和模型识别错误。全量 157 项通过，0 失败，0 跳过。

### 中文流式识别模型对照

在 Windows CPU 上用相同的 6 条本地 SAPI 合成问题做对照。每句转换为 16 kHz 单声道、追加 2 秒静音，按 40 ms 分块送入 ASR，启用早结束。直接给识别器送音频，未经过唤醒、麦克风或扬声器。计时从首个音频块处理到识别结束，排除模型加载和实时等待。仅用于检查接入与相对耗时。

| 模型 | 每句平均计算 | 语音偏好 | 个人基线 |
| --- | ---: | --- | --- |
| 原版 14M | 0.071 秒 | 正确 | 识别成「个人机线」，已有规则可匹配 |
| 2025 年中文 INT8 | 0.312 秒 | 正确 | 识别成「个人期限」，未匹配 |

另四句为当前状态、近期事件、提醒原因和空调温度，两版均正确。新版来自 [Sherpa-ONNX 官方发布](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30.tar.bz2)，本机下载包 SHA-256 为 `5a2832047ea1f97dd0dc595b816c230c4bafad65cfc0341fa57517cadc50afd0`。将 encoder.int8.onnx、decoder.onnx、joiner.int8.onnx、tokens.txt 放入 `weights/asr_zh_2025`。默认仍使用旧版。真人复测仅保留状态和命中类别。

```powershell
python -m tests.yf_live_dialogue_demo --out "tests/results/compare_$([guid]::NewGuid().ToString('N'))" `
  --seconds 130 --two-turns --microphone 1 --asr-dir weights/asr_zh_2025
```
