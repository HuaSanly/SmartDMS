# 模块 3 · 危险行为识别

建议入口 `behavior_tracker.run(frame, head_data)`，接收 OpenCV 原图 BGR 帧及 `HeadPoseData`。有有效 `upper_body` ROI 时优先使用裁剪，否则可回退至原图。输出 `List[BehaviorItem]`，每项含 `BehaviorLabel`、`conf`（0–1）、原图像素框 `bbox` 及连续时长 `duration_sec`（秒），当前无有效行为时输出空列表。[数据契约](../../schemas.py)

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 3A 数据与训练 | 成员 4 | 整理 Roboflow / DMD / State Farm 等数据，统一 YOLO 标注，训练 YOLOv8n 或 YOLO11n。交付 ONNX、类别 ID 到 `BehaviorLabel` 的映射、预后处理参数、mAP、Loss 和混淆矩阵。 |
| 3B 推理与空间逻辑 | 成员 5 | 使用 ONNX Runtime、模型规格与原图/ROI 完成检测、NMS 和坐标回映。结合手部与上半身位置进行空间判定，加入时序滤波后输出 `BehaviorItem`。如需个性化参数，向成员 6 提交字段与单位。 |

## 抽帧、空间和时序

- 目标检测按抽帧步长（建议默认 4 帧，可在 3–5 帧间调优，后续补充至 `configs/params.yaml` 的 `behavior_tracker` 节点）执行。执行检测时更新观测，跳过的帧可沿用仍有效的时序结果，行为时长按经过时间累计。
- 先逆变换模型缩放、填充，再用 `roi_bboxes["upper_body"]` 的原图偏移恢复坐标，最后按帧宽高裁剪。
- 空间一致性可用手机靠近耳部、烟靠近嘴部、手离开方向盘等关系来判定。结合连续观测过滤单帧误报。标签覆盖抽烟、打电话、喝水、单手驾驶，未知类别映射为 `BehaviorLabel.UNKNOWN`。

## 训练与推理隔离

可将数据清洗、训练、评估与 ONNX 导出组织在 `training/`，将预处理、ONNX Runtime、NMS 和规则组织在 `inference/`。包入口 `__init__.py` 与推理路径严禁直接或间接导入 `ultralytics`、`torch` 或训练目录。独立训练环境使用 `requirements-train.txt`。[权重说明](../../weights/README.md)
