# 本地推理权重

推理权重按下表放到本目录，项目根目录下的路径应与 `configs/default.yaml` 一致。只有本说明纳入 Git，模型和模型包一律通过组内网盘同步。[全局配置](../configs/default.yaml)

| 模块 | 预期相对路径 | 来源与用途 |
| --- | --- | --- |
| 1 头部追踪 | `face_landmarker.task` | 成员 1 确认版本的 MediaPipe Face Landmarker，输出 478 个面部关键点。 |
| 2 眼嘴疲劳 | `fatigue_eye.onnx`、`fatigue_mouth.onnx` | 成员 3 导出的轻量分类权重，分别用于闭眼与哈欠分类。 |
| 3 危险行为 | `behavior_yolo.onnx` | 成员 4 导出的 YOLOv8n 或 YOLO11n 检测权重，由成员 5 验收部署。 |
| 4 身份识别 | `models/buffalo_s/` | 成员 6 确认的完整 InsightFace 模型包，包括人脸检测与特征提取 ONNX。保持模型包内原始文件名。 |

## 网盘同步

1. 模型负责人在组内网盘存放版本目录，随权重提供版本号、文件名和 SHA-256。自训练模型同时附 ONNX opset、输入形状、颜色空间、归一化、类别顺序及评估报告。
2. 从团队确认的版本目录下载，核对校验值，按上表存放或解压，保持 InsightFace 模型包目录结构。交接给推理负责人后，在主系统环境核对模型 I/O 与预处理约定。
3. 更新权重时同步通知上下游，必要时由架构师更新路径模板。禁止强制将权重添加到 Git 暂存区。[忽略规则](../.gitignore)
