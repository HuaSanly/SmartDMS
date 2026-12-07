# 模块 3 · 危险行为识别

建议入口 `behavior_tracker.run(frame, head_data)`，接收 OpenCV 原图 BGR 帧及模块 1 输出。有有效 `upper_body` ROI 时优先使用裁剪，否则可回退至原图。输出检测结果列表，每项建议包含行为标签、置信度 `conf`、原图像素框 `bbox` 及连续时长 `duration_sec`，无行为时返回空列表。

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 3A 数据与训练 | 成员 4 | 整理 Roboflow / DMD / State Farm 等数据，统一 YOLO 标注，训练 YOLOv8n 或 YOLO11n。交付模型权重（ONNX、PyTorch 等格式均可）、类别 ID 到 `BehaviorLabel` 的映射、预后处理参数、mAP、Loss 和混淆矩阵。 |
| 3B 推理与空间逻辑 | 成员 5 | 使用 ONNX Runtime、PyTorch / Ultralytics 等推理框架与原图/ROI 完成检测、NMS 和坐标回映。结合手部与上半身位置进行空间判定，加入时序滤波后输出 `BehaviorItem`。如需个性化参数，向成员 6 提交字段与单位。 |

## 抽帧、空间和时序

- 目标检测按抽帧步长（建议默认 4 帧，可在 3–5 帧间调优，后续补充至 `configs/params.yaml` 的 `behavior_tracker` 节点）执行。执行检测时更新观测，跳过的帧可沿用仍有效的时序结果，行为时长按经过时间累计。
- 先逆变换模型缩放、填充，再用 `roi_bboxes["upper_body"]` 的原图偏移恢复坐标，最后按帧宽高裁剪。
- 空间一致性可用手机靠近耳部、烟靠近嘴部、手离开方向盘等关系来判定。结合连续观测过滤单帧误报。标签覆盖抽烟、打电话、喝水、单手驾驶，未知类别映射为 `BehaviorLabel.UNKNOWN`。

## 训练与推理组织

可将数据清洗、训练、评估与导出组织在 `training/`，将预处理、模型推理、NMS 和规则组织在 `inference/`。推理框架不限于 ONNX Runtime，允许按需扩展使用 `torch`、`ultralytics` 等框架，并在模块文档中注明新增依赖与设备配置方式。基础环境见 `requirements.txt`，扩展深度学习依赖可参考 `requirements-train.txt`。[权重说明](../../weights/README.md)
