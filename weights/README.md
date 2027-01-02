# 本地推理权重

推理权重按下表放到本目录，项目根目录下的路径后续与 `configs/params.yaml` 保持一致。只有本说明纳入 Git，模型和模型包一律通过组内网盘同步。[全局参数配置](../configs/params.yaml)

| 模块 | 预期相对路径 | 来源与用途 |
| --- | --- | --- |
| 1 头部追踪 | `face_landmarker.task` | 成员 1 确认版本的 MediaPipe Face Landmarker，输出 478 个面部关键点。 |
| 2 视线方向 | `l2cs_gaze360.onnx` | Gaze360 预训练权重的 ONNX 版本，从组内网盘同步或按[模型说明](../perception/eye_tracker/L2CS_NET.md#导出-onnx-权重)导出。 |
| 2 眼嘴疲劳 | `fatigue_eye.onnx`、`fatigue_mouth.onnx`（或 `.pt`/`.pth`/`.pkl`） | 成员 3 交付的轻量分类权重，分别用于闭眼与哈欠分类。 |
| 3 危险行为 | `behavior_yolo.onnx`、`yolo26n-pose.onnx`、`hand_landmarker.task` | 默认启用经实拍五类道具与公开集微调导出的五类 YOLO26s 检测权重 `behavior_yolo.onnx`（`phone/cigarette/cup/bottle/food`，约 36.4 MB，SHA-256 为 `187b6460e6502582067773bc9e91babc7e03b929c0b672c1fa03135f51c7e570`），可通过仓库 GitHub Releases 网络下载或组内网盘同步；辅以官方多人姿态权重和 MediaPipe 手指关键点模型，`behavior_coco.onnx` 保留作公开基座对照。详见 [模块 3](../perception/behavior_tracker/README.md)。 |
| 4 身份识别 | `models/buffalo_s/` | 成员 6 确认的完整 InsightFace 模型包，包括人脸检测与特征提取 ONNX。保持模型包内原始文件名。 |
| 4 身份识别联调 | `face_detection_yunet_2023mar.onnx`、`face_recognition_sface_2021dec.onnx` | 联调用 OpenCV Zoo YuNet 和 SFace，支持 `weights/` 和本机已有的 `weights/identity/` 目录。 |
| 6 中文唤醒 | `kws/` | [Sherpa-ONNX 中文 Zipformer 3.3M](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2)，选用 epoch-12-avg-2 的 INT8 版本。 |
| 6 流式语音识别 | `asr/` | [Sherpa-ONNX 中文 Streaming Zipformer 14M](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23.tar.bz2)，选用 epoch-99-avg-1 的 INT8 版本。 |
| 6 语音情绪分析（可选） | `sensevoice/model.int8.onnx`、`sensevoice/tokens.txt` | 下载 [Sherpa-ONNX SenseVoice INT8](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2)，解压后将这两个文件放入 `weights/sensevoice/`。 |

语音权重按[语音对话说明](../interaction/dialogue/README.md)放置。组内精简包 `SmartDMS-dialogue-models.zip` 已包含 `weights/` 这一层，解压到项目根目录即可。使用上游原始包时，分别将选中的三个 ONNX 文件、各自的 `tokens.txt` 和 `test_wavs/` 放到对应目录。模型文件夹内不再套原始包名。

本仓库 GitHub Releases 已托管 3 个 ONNX 推理权重（不纳入 Git 版本库），可直接通过命令行网络下载：

```powershell
curl.exe -fL -o weights/behavior_yolo.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/behavior_yolo.onnx
curl.exe -fL -o weights/yolo26n-pose.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/yolo26n-pose.onnx
curl.exe -fL -o weights/l2cs_gaze360.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/l2cs_gaze360.onnx
```

本地已有官方 `weights/yolo26s.pt` 时，可在训练环境从项目根目录导出默认检测权重：

```powershell
python -m perception.behavior_tracker.training.models export weights/yolo26s.pt weights/behavior_coco.onnx
```

驾驶员联调可从组内渠道获得已核对的 ONNX，或查阅 OpenCV Zoo 固定版本的模型目录和许可。[YuNet 源文件与许可](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [SFace 源文件与许可](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface)

| 文件 | SHA-256 |
| --- | --- |
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

