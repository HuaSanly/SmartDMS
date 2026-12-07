# L2CS-Net 视线估计模型

此预览使用 Gaze360 预训练的 **L2CS-Net（ResNet-50）**。RetinaFace 先检测人脸、定位双眼，L2CS-Net 再为每张人脸估计一组视线角度。预览从双眼分别画出同向的圆点轨迹。要测量屏幕上的具体注视位置，还需要标定相机和屏幕。[L2CS-Net 论文](https://arxiv.org/abs/2203.03339)

## 输入

`pipeline.step(frame)` 接收一帧 OpenCV 图像，格式为 **`uint8`、`H × W × 3`、BGR**。`cv2.VideoCapture` 或 `cv2.imread()` 读取的常规彩色图像可以直接传入。管线会裁剪人脸，转为 RGB，并在送入 L2CS-Net 前调整到 448×448、归一化。

## 输出

L2CS-Net 对每个角度输出 90 个分桶的分数。`pipeline.step()` 将分数解码成连续角度，并返回下表中的 NumPy 数组。`N` 是该帧检测到并通过置信度阈值的人脸数，各字段下标一一对应。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `pitch`、`yaw` | 各 `(N,)` | 视线角度，单位为弧度。当前绘图约定中，`pitch` 对应水平角，`yaw` 对应垂直角。 |
| `bboxes` | `(N, 4)` | 人脸框 `[x1, y1, x2, y2]`，单位为像素。 |
| `landmarks` | `(N, 5, 2)` | 五个人脸关键点，包括双眼、鼻尖和两侧嘴角。 |
| `scores` | `(N,)` | RetinaFace 的人脸检测置信度。 |

用 `gazeto3d((pitch, yaw))` 可将一组角度转换为相机坐标系中的三维单位方向。当前依赖版本在没有检测到人脸时会抛出空数组错误，摄像头预览已处理这种情况。

## 使用

按 [README](README.md#摄像头视线预览) 安装依赖并放好权重。在 `perception/eye_tracker` 目录启动预览，按 **Q** 退出。

- macOS 运行 `python gaze_tracking_macos.py`。
- Windows 运行 `.\.venv\Scripts\python.exe gaze_tracking_windows.py`，需要 NVIDIA CUDA。

如果只想获取一张图片的视线结果，将一张清晰的人脸图保存为 `face.jpg`，然后在同一目录运行以下示例。

```python
import cv2
import torch
from l2cs import gazeto3d
from gaze_tracking import load_pipeline

frame = cv2.imread("face.jpg")
if frame is None:
    raise FileNotFoundError("face.jpg")

pipeline = load_pipeline(torch.device("cpu"))
with torch.inference_mode():
    results = pipeline.step(frame)

for pitch, yaw in zip(results.pitch, results.yaw):
    print(pitch, yaw, gazeto3d((pitch, yaw)))
```
