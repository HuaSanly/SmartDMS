# 模块 1 · 头部 6D 位姿与 ROI

负责人为成员 1（架构师）。建议入口 `head_tracker.run(frame)`，接收 OpenCV 原始 BGR `uint8` 帧，输出包含检测状态、头部 6D 位姿、关键点与 2D ROI 的结果字典/对象。未检测到驾驶员时可将 `detected` 置为 `False`。

## 坐标与 6D 位姿

| 数据 | 约定 |
| --- | --- |
| 头部世界系 | 头部参考模型的右手坐标系，鼻尖为原点。中性正视时，+X 向图像右侧，+Y 向下，+Z 沿相机光轴指向远处，长度单位为毫米。 |
| OpenCV 相机系 | 原点为相机光心，+X 向图像右侧，+Y 向下，+Z 指向相机前方的场景。 |
| `rvec`、`tvec` | OpenCV `solvePnP` 的 `float64` 数组，形状均为 `(3, 1)`。将头部世界系的点通过 `R @ X_world + tvec` 变换到相机系，`R` 由 `rvec` 转换得到，`tvec` 单位为毫米。 |
| `euler_angles` | 以度表示 `pitch` / `yaw` / `roll`，分别绕 X / Y / Z 轴，正方向遵循右手规则。约定旋转分解为 `Rz(roll) @ Ry(yaw) @ Rx(pitch)`。 |
| `landmarks_2d` | `float32` `(478, 2)`，包含虹膜点，保留 MediaPipe Face Landmarker 的索引顺序，使用原图像素 `(x, y)`。 |
| `landmarks_3d` | `float32` `(478, 3)`，索引与 2D 一一对应，使用头部世界系毫米坐标。取得有效的度量坐标后再填充，MediaPipe 的归一化坐标需先转换。 |

标定参数使用 `configs/camera_intrinsics.yaml`。标定缺失或实际帧宽高与标定分辨率不符时，按实际画面估算近似内参，并使用零畸变。[相机内参模板](../../configs/camera_intrinsics.yaml)

默认 `pose_mode: "pnp_rigid"` 使用鼻尖为原点的 10 个刚性参考点和当前帧内参求解位姿。通过 `pose_smooth: false` 可关闭时序平滑。`pose_mode: "mediapipe"` 保留 MediaPipe 原生矩阵转换，便于对比。

## 主驾人脸锁定

- 默认检测最多三张人脸，可通过 `head_tracker.num_faces` 调整。管线默认让头部追踪和行为追踪继承顶层 `driver_roi`，也支持各自覆写。多人画面可将监测区收窄到主驾座位。
- 主驾人脸中心必须位于监测区内。多张候选脸按跨帧距离、居中度和相对框面积选出一张。`driver_lock_timeout_sec` 默认 1.5 秒，超过后清除位置记忆。
- `other_face_bboxes` 返回未选中人脸的像素框列表，无旁人时为 `[]`。调试视图用灰框标注，可按 `H` 隐藏。
- 行为追踪用主驾人脸锚定全图骨架。人脸暂不可用时，骨架锁定接力。`behavior_observation.driver_lock_source` 记录最近一次骨架采样的锁定来源。

## 2D ROI 像素框输出

- `face_bbox` 单独提供人脸框；`roi_bboxes` 保留 `left_eye`、`right_eye`、`mouth`、`upper_body` 四个键，左右以驾驶员自身为准。
- 所有框均为原图半开像素框 `(x1, y1, x2, y2)`，已限制到实际帧边界；无有效区域时填 `None`。
- 本模块不预裁剪 BGR 图像，下游模块结合原图 `frame` 按 `frame[y1:y2, x1:x2]` 自行切片并按模型元数据完成尺寸、颜色空间和归一化，通过 `roi_bboxes` 将局部结果映射回原图。
