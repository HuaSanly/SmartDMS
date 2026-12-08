# 本地推理权重

推理权重按下表放到本目录，项目根目录下的路径后续与 `configs/params.yaml` 保持一致。只有本说明纳入 Git，模型和模型包一律通过组内网盘同步。[全局参数配置](../configs/params.yaml)

| 模块 | 预期相对路径 | 来源与用途 |
| --- | --- | --- |
| 1 头部追踪 | `face_landmarker.task` | 成员 1 确认版本的 MediaPipe Face Landmarker，输出 478 个面部关键点。 |
| 2 眼嘴疲劳 | `fatigue_eye.onnx`、`fatigue_mouth.onnx`（或 `.pt`/`.pth`/`.pkl`） | 成员 3 交付的轻量分类权重，分别用于闭眼与哈欠分类；视线模型权重亦统一放于此目录。 |
| 3 危险行为 | `behavior_yolo.onnx`、`yolo26n-pose.onnx`、`hand_landmarker.task` | 五类 YOLO26s 微调权重、官方多人姿态权重、MediaPipe 手指关键点模型。预训练检测基线另存 `behavior_coco.onnx` 供对照。获取与导出命令见 [模块 3](../perception/behavior_tracker/README.md)。 |
| 4 身份识别 | `models/buffalo_s/` | 成员 6 确认的完整 InsightFace 模型包，包括人脸检测与特征提取 ONNX。保持模型包内原始文件名。 |

