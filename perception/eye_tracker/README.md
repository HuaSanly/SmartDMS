# 模块 2 · 眼球视线与疲劳融合

建议入口 `eye_tracker.run(head_data, profile)`，接收模块 1 的头部输出与模块 4 的驾驶员参数，输出眼嘴比例、视线方向与疲劳判定结果。消费 `left_eye`、`right_eye`、`mouth` ROI 以及头部位姿和脸部关键点，左右以驾驶员自身为准。

| 子模块 | 负责人 | 输入与交付 |
| --- | --- | --- |
| 2A 眼球与 3D 视线 | 成员 2 | 基于关键点、眼嘴 ROI 和个性化基线计算 `ear_left`、`ear_right`、`ear_avg`、`mar`，统计 `blink_rate`（次/分钟）与 `perclos`（0–1），输出相机系单位方向 `gaze_vector_3d`、`gaze_target` 和 `is_distracted`。向成员 6 提交需持久化的额外基线说明。 |
| 2B 疲劳模型 | 成员 3 | 清洗 MRL Eye 与 YawDD 数据并完成增强、训练与消融，交付 MobileNetV3-Small 等轻量分类 ONNX 及预处理、类别顺序和评估结果。部署端提供 `eye_closed_prob`、`yawn_prob`（0–1），与 2A 几何阈值融合得到 `is_fatigued`。 |

`DriverProfile` 提供 `ear_base`、`mar_base`、`pitch_base`、`yaw_base`。未能估计有效视线时，`gaze_vector_3d` 为 `None`，`gaze_target` 为 `GazeZone.UNKNOWN`。整帧未执行模块或无有效输入时，主流程的 `DriverFrameState.eye_gaze` 为 `None`。视频跳帧时，统计窗口以时间为准。

## 训练与推理隔离

可在该目录下规划 `training/`（数据整理、训练、评估和导出）及 `inference/`（几何、ONNX Runtime 和融合）。成员 3 随 ONNX 说明输入分辨率、颜色空间、归一化、张量布局及输出类别顺序。主系统环境只安装 `requirements.txt`，包入口 `__init__.py` 和推理路径严禁导入 `torch`、`ultralytics`，也不得经由 `training/` 间接引入。训练侧用独立环境安装 `requirements-train.txt`。[权重说明](../../weights/README.md)

## 摄像头视线预览

这是单独运行的摄像头预览，使用自己的 Python 环境。RetinaFace 检测人脸和双眼位置，L2CS-Net 估计视线方向，两串青色圆点从双眼出发并指向同一方向。

安装 Python 3.13 和 Git。[L2CS-Net 模型输入、输出与调用示例](L2CS_NET.md)

### 模型权重下载与放置

1. **下载 `L2CSNet_gaze360.pkl`。在官方仓库的 Demo 一节打开预训练模型下载链接。** [L2CS-Net 官方下载入口](https://github.com/Ahmednull/L2CS-Net#demo)
2. **在仓库根目录创建 `perception/eye_tracker/models/`，将权重保存为 `perception/eye_tracker/models/L2CSNet_gaze360.pkl`。macOS 和 Windows 版启动时都会读取这个文件。**

### macOS

视线估计优先使用 Apple MPS，必要时回退到 CPU。人脸检测使用 CPU。在仓库根目录打开终端运行以下命令。

```bash
cd perception/eye_tracker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-preview.txt
python gaze_tracking_macos.py
```

### Windows（NVIDIA GPU）

使用 64 位 Windows 和支持 CUDA 12.8 的 NVIDIA 驱动。人脸检测和视线模型推理使用 `cuda:0`，CUDA 不可用时脚本会提示检查驱动和 PyTorch。在仓库根目录打开 PowerShell 运行以下命令。

```powershell
cd perception/eye_tracker
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-preview.txt
.\.venv\Scripts\python.exe gaze_tracking_windows.py
```

预览默认请求摄像头以 640×480、30 FPS 采集。左上角显示设备和实际处理帧率，按 **Q** 退出。如果摄像头打不开，请检查系统权限和设备占用情况。
