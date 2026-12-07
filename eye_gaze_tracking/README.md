# 摄像头视线追踪

用电脑摄像头实时估计人的视线方向。RetinaFace 检测人脸和眼睛位置，L2CS-Net 预测每张脸的两个视线角度。画面上的两串青色圆点分别从左右眼出发，指向同一个预测方向。圆点表示视线方向，测量屏幕上的具体注视位置需要额外标定。

## 安装

当前版本面向 **macOS**，建议使用 **Python 3.13**。需要安装 Git 并允许终端或运行脚本的编辑器访问摄像头。

在本项目目录创建虚拟环境、安装依赖，并准备权重目录。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p models
```

从 [L2CS-Net 官方仓库的 Demo 一节](https://github.com/Ahmednull/L2CS-Net#demo) 下载 **`L2CSNet_gaze360.pkl`**，放到 `models/` 下。预训练权重单独下载，约 91 MiB。

## 运行

```bash
python demo.py
```

窗口左上角显示推理设备和帧率。视线模型会优先使用 Apple MPS，无法使用时回退到 CPU。人脸检测使用 CPU。在预览窗口按 **Q** 退出。

如果打不开摄像头，在 macOS「系统设置 → 隐私与安全性 → 摄像头」里检查权限，并关闭其他正在占用摄像头的软件。
