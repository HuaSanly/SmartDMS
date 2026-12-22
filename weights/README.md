# 本地推理权重

推理权重按下表放到本目录，项目根目录下的路径后续与 `configs/params.yaml` 保持一致。只有本说明纳入 Git，模型和模型包一律通过组内网盘同步。[全局参数配置](../configs/params.yaml)

| 模块 | 预期相对路径 | 来源与用途 |
| --- | --- | --- |
| 1 头部追踪 | `face_landmarker.task` | 成员 1 确认版本的 MediaPipe Face Landmarker，输出 478 个面部关键点。 |
| 2 眼嘴疲劳 | `fatigue_eye.onnx`、`fatigue_mouth.onnx`（或 `.pt`/`.pth`/`.pkl`） | 成员 3 交付的轻量分类权重，分别用于闭眼与哈欠分类；视线模型权重亦统一放于此目录。 |
| 3 危险行为 | `behavior_yolo.onnx`（或 `.pt`） | 成员 4 交付的 YOLOv8n 或 YOLO11n 检测权重，由成员 5 验收部署。 |
| 4 身份识别 | `models/buffalo_s/` | 成员 6 确认的完整 InsightFace 模型包，包括人脸检测与特征提取 ONNX。保持模型包内原始文件名。 |
| 4 身份识别联调 | `face_detection_yunet_2023mar.onnx`、`face_recognition_sface_2021dec.onnx` | 联调用 OpenCV Zoo YuNet 和 SFace，交给启动参数 `--models weights`。 |

驾驶员联调可从组内渠道获得已核对的 ONNX，或查阅 OpenCV Zoo 固定版本的模型目录和许可。[YuNet 源文件与许可](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [SFace 源文件与许可](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface)

| 文件 | SHA-256 |
| --- | --- |
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

