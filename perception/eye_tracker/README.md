# 模块 2 · 眼球视线与疲劳融合

建议入口 `eye_tracker.run(frame, head_data, profile)`，接收 OpenCV 原图 BGR 帧、模块 1 的头部输出与模块 4 的驾驶员参数，输出眼嘴比例、视线方向与疲劳判定结果。结合原图与 `roi_bboxes`（`left_eye`、`right_eye`、`mouth`）按需切片，并消费头部位姿和脸部关键点，左右以驾驶员自身为准。

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 2A 眼球与 3D 视线 | 成员 2 | 基于关键点、眼嘴 ROI 和个性化基线计算 `ear_left`、`ear_right`、`ear_avg`、`mar`，统计 `blink_rate`（次/分钟）与 `perclos`（0–1），输出相机系单位方向 `gaze_vector_3d`、`gaze_target` 和 `is_distracted`。向成员 6 提交需持久化的额外基线说明。 |
| 2B 疲劳模型 | 成员 3 | 清洗 MRL Eye 与 YawDD 数据并完成增强、训练与消融，交付 MobileNetV3-Small 等轻量分类模型（ONNX、PyTorch 等格式均可）及预处理、类别顺序和评估结果。部署端提供 `eye_closed_prob`、`yawn_prob`（0–1），与 2A 几何阈值融合得到 `is_fatigued`。 |

`DriverProfile` 预留 `ear_base`、`mar_base`、`pitch_base`、`yaw_base`。未执行模块时，主流程的 `state["eye_gaze"]` 为 `None`。本次接入提供视线角度和三维单位方向，尚待校准的 `gaze_target` 为 `"unknown"`，疲劳和分心等未计算字段为 `None`。

## 训练与推理组织

- `inference/` 接收主流程原图和上游 `face_bbox`，使用 ONNX Runtime 的 `CPUExecutionProvider` 进行单帧推理。运行时沿用主系统的 Conda Python 3.10 和根目录 `requirements.txt`。
- `training/` 提供从原始 PyTorch 权重导出 ONNX 的脚本。导出使用独立的 Conda Python 3.10 环境，安装根目录 `requirements-train.txt`。
- 主流程将结果写入 `state["eye_gaze"]`；调试 UI 复用上游虹膜关键点和眼部 ROI，在帧副本上叠加双眼圆点轨迹。

## 运行

1. **准备 `weights/face_landmarker.task` 和 `weights/l2cs_gaze360.onnx`。视线 ONNX 从组内网盘获取，也可按模型说明从原始权重导出。权重文件放在仓库根目录的 `weights/` 下。** [权重说明](../../weights/README.md) · [视线模型导出步骤](L2CS_NET.md#导出-onnx-权重)
2. 在 `configs/params.yaml` 启用 `head_tracker` 和 `eye_tracker`。视线权重路径由 `eye_tracker.model_path` 指定，可通过 `intra_op_num_threads` 调整 CPU 线程数。
3. 在仓库根目录激活主系统环境，运行 `python main.py --show-ui`。预览窗口使用当前视频源并叠加双眼圆点视线方向。

模型输入、输出与调用示例见 [L2CS-Net 模型说明](L2CS_NET.md)。
