# L2CS-Net 视线估计

使用 Gaze360 预训练的 ResNet-50 模型。主流程将 OpenCV 的 BGR `uint8` 帧和 `head_tracker` 的 `face_bbox` 交给 `EyeTracker.run(frame, head, profile)`。模块按人脸框裁剪、转 RGB、缩放并做 ImageNet 归一化，通过 ONNX Runtime GPU（无 CUDA 时自动回退 CPU）推理。[L2CS-Net 论文](https://arxiv.org/abs/2203.03339)

| 层级 | 输入与输出 |
| --- | --- |
| ONNX（opset 17） | 输入 `face` 为 `float32`、`(1, 3, 448, 448)`。输出 `yaw_logits` 和 `pitch_logits`，各为 `(1, 90)`，角度分桶以 4° 递增。 |
| Smart-DMS | `state["eye_gaze"]` 提供 `gaze_yaw_deg`、`gaze_pitch_deg`、`gaze_pitch_down_deg`（向下为正）、相机系单位向量 `gaze_vector_3d`（正视接近 `(0, 0, -1)`）、质量门控字段 `gaze_valid` / `gaze_confidence` 与座舱分区 `gaze_target`。 |

缺少有效人脸框或被质量门控拦截时，有效视线字段为 `None`，`gaze_target` 为 `"unknown"` 并给出 `gaze_invalid_reason`。

## 使用

在仓库根目录使用主环境运行 `python main.py --show-ui`。其他模块可从 `SmartDMSPipeline.process_frame()` 返回的状态读取 `state["eye_gaze"]`。[运行和权重配置](README.md#运行)

## 导出 ONNX 权重

**在独立的 Conda Python 3.10 环境安装 `requirements-train.txt`，下载官方 `L2CSNet_gaze360.pkl` 并保存到仓库根目录的 `weights/`。** [原始权重下载入口](https://github.com/Ahmednull/L2CS-Net#demo)

在仓库根目录执行导出。

```bash
python perception/eye_tracker/training/export_onnx.py weights/L2CSNet_gaze360.pkl weights/l2cs_gaze360.onnx
```

**主系统读取 `weights/l2cs_gaze360.onnx`。** 对应配置为 `configs/params.yaml` 的 `eye_tracker.model_path`。团队共享时按权重目录约定提供文件版本和 SHA-256。[权重目录说明](../../weights/README.md)
