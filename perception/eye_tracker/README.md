# 模块 2 · 眼球视线与疲劳融合

建议入口 `eye_tracker.run(head_data, profile)`，接收模块 1 的 `HeadPoseData` 与模块 4 的 `DriverProfile`，输出统一的 `EyeGazeData`。消费 `left_eye`、`right_eye`、`mouth` ROI 以及头部位姿和脸部关键点。左右以驾驶员自身为准，使用 `head_data.has_roi(name)` 判断裁剪有无可用像素。[数据契约](../../schemas.py)

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 2A 眼球与 3D 视线 | 成员 2 | 基于关键点、眼嘴 ROI 和个性化基线计算 `ear_left`、`ear_right`、`ear_avg`、`mar`，统计 `blink_rate`（次/分钟）与 `perclos`（0–1），输出相机系单位方向 `gaze_vector_3d`、`gaze_target` 和 `is_distracted`。向成员 6 提交需持久化的额外基线说明。 |
| 2B 疲劳模型 | 成员 3 | 清洗 MRL Eye 与 YawDD 数据并完成增强、训练与消融，交付 MobileNetV3-Small 等轻量分类 ONNX 及预处理、类别顺序和评估结果。部署端提供 `eye_closed_prob`、`yawn_prob`（0–1），与 2A 几何阈值融合得到 `is_fatigued`。 |

`DriverProfile` 提供 `ear_base`、`mar_base`、`pitch_base`、`yaw_base`。未能估计有效视线时，`gaze_vector_3d` 为 `None`，`gaze_target` 为 `GazeZone.UNKNOWN`。整帧未执行模块或无有效输入时，主流程的 `DriverFrameState.eye_gaze` 为 `None`。视频跳帧时，统计窗口以时间为准。

## 训练与推理隔离

可在该目录下规划 `training/`（数据整理、训练、评估和导出）及 `inference/`（几何、ONNX Runtime 和融合）。成员 3 随 ONNX 说明输入分辨率、颜色空间、归一化、张量布局及输出类别顺序。主系统环境只安装 `requirements.txt`，包入口 `__init__.py` 和推理路径严禁导入 `torch`、`ultralytics`，也不得经由 `training/` 间接引入。训练侧用独立环境安装 `requirements-train.txt`。[权重说明](../../weights/README.md)
