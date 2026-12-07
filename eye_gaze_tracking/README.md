# 摄像头视线追踪

用电脑摄像头实时估计人的视线方向。RetinaFace 检测人脸和眼睛位置，L2CS-Net 预测每张脸的两个视线角度。画面上的两串青色圆点分别从左右眼出发，指向同一个预测方向。圆点表示视线方向，测量屏幕上的具体注视位置需要额外标定。

## 准备权重

安装 **Python 3.13** 和 Git。在本目录创建 `models/` 文件夹，再从 [L2CS-Net 官方仓库的 Demo 一节](https://github.com/Ahmednull/L2CS-Net#demo) 下载 `L2CSNet_gaze360.pkl` 并放入其中。两个版本共用这份权重。

## macOS

在本目录打开终端。视线估计优先使用 Apple MPS，必要时回退到 CPU。人脸检测使用 CPU。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python gaze_tracking_macos.py
```

## Windows（NVIDIA GPU）

使用 64 位 Windows 和支持 CUDA 12.8 的 NVIDIA 驱动。在本目录打开 PowerShell，先安装 CUDA 版 PyTorch，再安装项目依赖。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gaze_tracking_windows.py
```

Windows 版使用 `cuda:0` 运行 RetinaFace 和 L2CS-Net 的模型推理。CUDA 不可用时会提示检查驱动和 PyTorch 安装。CUDA 安装包可在 [PyTorch CUDA 12.8 软件包索引](https://download.pytorch.org/whl/cu128/) 核对。

## 预览

默认请求摄像头以 640×480、30 FPS 采集。窗口左上角显示推理设备和实际处理帧率。在窗口中按 **Q** 退出。摄像头打不开时，请检查系统权限，并关闭正在占用摄像头的程序。
