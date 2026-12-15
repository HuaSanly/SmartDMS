# 模块 2 · 眼球视线与疲劳融合

入口 `eye_tracker.run(frame, head, profile, timestamp=...)` 接收 OpenCV BGR 帧、模块 1 的头部输出、可选驾驶员参数和主流程帧时间戳（秒）。左右以驾驶员自身为准。

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 2A 眼球与 3D 视线 | 成员 2 | 基于关键点、眼嘴 ROI 和个性化基线计算 `ear_left`、`ear_right`、`ear_avg`、`mar`，统计 `blink_rate`（次/分钟）与 `perclos`（0–1），输出相机系单位方向 `gaze_vector_3d`、`gaze_target` 和 `is_distracted`。向成员 6 提交需持久化的额外基线说明。 |
| 2B 疲劳模型 | 成员 3 | 清洗 MRL Eye 与 YawDD 数据并完成增强、训练与消融，交付 MobileNetV3-Small 等轻量分类模型（ONNX、PyTorch 等格式均可）及预处理、类别顺序和评估结果。部署端提供 `eye_closed_prob`、`yawn_prob`（0–1），与 2A 几何阈值融合得到 `is_fatigued`。 |

主流程将结果写入 `state["eye_gaze"]`。模块未执行时此字段为 `None`。有效视线按相对基线角度映射到 `gaze_target`，无效视线标为 `"unknown"` 并提供 `gaze_invalid_reason`。`gaze_pitch_deg` 保留模型向上为正的输出，`gaze_pitch_down_deg` 与头姿同为向下为正。`gaze_gating.yaw_sign` 用于镜像画面的相对角，`gaze_zones` 控制道路、镜面、仪表、中控等固定角度区。分类概率、疲劳和分心字段预留为 `None`。

## 眼睛和嘴巴开合

| 输出字段 | 口径 |
| --- | --- |
| `ear_left`、`ear_right`、`ear_avg` | 眼睑垂直距离均值除以眼角之间的距离。双眼有效时给出 `ear_avg`。 |
| `mar` | 三组内唇垂直距离的均值除以内唇宽度。 |
| `left_eye_closed`、`right_eye_closed`、`eyes_closed` | 左眼、右眼及双眼都闭合的 `bool` 状态。关键点无效时相应字段为 `None`。 |
| `blink_count`、`blink_rate` | 滚动窗口内完整的双眼眨眼次数和每分钟次数。一轮眨眼须经历睁眼、闭眼、复睁，且闭合时长满足配置范围。有效观测达到 `min_observation_sec` 后输出 `blink_rate`。 |
| `perclos` | 基于 EAR 的闭眼占比，按窗口内双眼闭合有效时长除以总有效观测时长，范围为 0–1。计入短眨眼的闭眼时间。 |

`eye_tracker.eye_state` 管理阈值和窗口。有效 `profile.ear_base` 可作为个体睁眼基线，否则使用固定 EAR 阈值。长采样间隔和无效关键点对应的间隔不计入有效时长。驾驶员会话重置、基线切换或时间轴回退会清空统计。实时输入按采集时间统计，本地视频按媒体时间轴统计。单独调用时省略 `timestamp` 可获取单帧指标。[EAR 参考](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf)

主流程用上一帧的 `occlusion_hint` 标记本帧被遮挡的眼嘴，并用行为模块的同帧结果修正首次遮挡的 PERCLOS 和眨眼统计。

## 训练与推理组织

- `inference/` 复用上游 `landmarks_2d` 计算开合指标，并用 `face_bbox` 裁剪人脸，通过 ONNX Runtime GPU（无 CUDA 时自动回退 CPU）估计视线。运行时沿用主系统的 Conda Python 3.10 和根目录 `requirements.txt`。
- `training/` 提供从原始 PyTorch 权重导出 ONNX 的脚本。导出使用独立的 Conda Python 3.10 环境，安装根目录 `requirements-train.txt`。
- 调试 UI 在帧副本上叠加双眼圆点轨迹，显示 EAR、MAR、睁闭状态和可用的时序指标。

## 运行

1. **准备 `weights/face_landmarker.task`。启用视线时另需 `weights/l2cs_gaze360.onnx`，可从组内网盘获取或按模型说明导出。** [权重说明](../../weights/README.md) · [视线模型导出步骤](L2CS_NET.md#导出-onnx-权重)
2. 在 `configs/params.yaml` 启用 `head_tracker` 和 `eye_tracker`。将 `gaze_enabled` 设为 `false` 可只运行开合指标。视线权重缺失时主流程也会继续计算开合指标。
3. 在仓库根目录激活主系统环境，运行 `python main.py --show-ui` 查看当前视频源的叠加结果。

模型输入、输出与调用示例见 [L2CS-Net 模型说明](L2CS_NET.md)。
