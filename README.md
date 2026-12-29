# Smart-DMS

Smart-DMS 智能多模态驾驶员监测与交互系统。

## 当前进度与五层架构

| 层次 | 现状与职责 |
| --- | --- |
| 1. 视频采集与预处理 | **已接入**。OpenCV 采集摄像头或本地视频，支持去畸变、水平镜像与有界队列优先最新帧。 |
| 2. 身份与个性化 | **接口预留**。`identity/` 待接入，当前头姿与视线基线默认读取 `configs/params.yaml` 常量配置。 |
| 3. 多模型感知与联动 | **已接入并联动**。`head_tracker` 提取 478 关键点与 6D 头姿；`eye_tracker` 计算眼嘴开合、PERCLOS、3D 视线、质量门控与座舱分区；`behavior_tracker`（默认 `stride=2`、GPU 推理）融合头姿、视线落点、物体、骨架与手部关键点检测异常行为，并双向反馈遮挡保护眼部指标。 |
| 4. 状态决策与交互 | [疲劳检测](decision/README.md)与危险行为共同进入[综合风险决策](decision/RISK.md)。预警时观察，危险时由[语音管理器](interaction/README.md)异步播报本地提醒。 |
| 5. 展示与持久化 | **桌面端与 HUD 已接入**。默认通过 [PyQt6 桌面客户端](ui/README.md)（`python -m ui.desktop`）展示实时画面、座舱视线分区、眼部折线、行为告警与行程报告，也兼容轻量 OpenCV `DebugView`；`storage/` 预留。 |

## 目录结构

```text
SmartDMS/
├── configs/           # 全局参数配置（params.yaml）与相机内参模板
├── camera/            # 视频采集、去畸变与标定
├── perception/
│   ├── head_tracker/      # 模块 1：478 关键点、6D 头姿、ROI 与主驾人脸锁定
│   ├── eye_tracker/       # 模块 2：EAR/MAR/PERCLOS、L2CS 视线、质量门控与座舱分区
│   └── behavior_tracker/  # 模块 3：物体/骨架/手部与视线联动异常行为检测
├── identity/          # 模块 4：身份识别与个性化基线（预留）
├── decision/          # 模块 5：疲劳检测、综合风险分级与 LLM 摘要
├── interaction/       # 模块 6：异步播报、LLM 回复入口与个性化语音库
├── storage/           # SQLite 持久化（预留）
├── ui/                # PyQt6 桌面客户端与 OpenCV 调试视图（DebugView）
├── utils/             # 配置、日志、平滑框与 CUDA DLL 注册工具
├── weights/           # 本地推理权重目录（不纳入 Git）
├── tests/             # 联动回归单元测试
├── pipeline.py        # 主流程调度与单帧处理管线
└── main.py            # 程序入口
```

## 模块交互与数据契约

主流程通过 [pipeline.py](pipeline.py) 串联各模块，`pipeline.process_frame(frame, frame_id, timestamp)` 每帧返回统一状态字典 `state`（含 `frame_id`、`timestamp`、`phase`、`profile`、`head`、`eye_gaze`、`behaviors`、`behavior_observation`、`fatigue`、`risk_level`、`active_events`、`llm_summary`、`llm_due`、`latency_ms`）：

| 模块 | 调用入口 | 关键输入 / 输出 |
| --- | --- | --- |
| **视频采集**<br>`camera/` | `cam.read()` | 返回 `(frame_id, timestamp, frame)`；`cam.intrinsics` 提供有效内参。 |
| **头部追踪**<br>[`perception/head_tracker`](perception/head_tracker/README.md) | `head_tracker.run(frame, timestamp_ms=...)` | 输出 `detected`、`face_bbox`、`rvec`、`tvec`（mm）、`euler_angles`（pitch/yaw/roll）、`landmarks_2d`、`roi_bboxes`、`other_face_bboxes`。 |
| **眼部与视线**<br>[`perception/eye_tracker`](perception/eye_tracker/README.md) | `eye_tracker.run(frame, head, profile, timestamp=..., occlusion_hint=...)` | 输出 `ear_left/right/avg`、`mar`、`eyes_closed`、`blink_rate`、`perclos`、`gaze_vector_3d`、`gaze_pitch_down_deg`、`gaze_target`（座舱区）、`gaze_valid`、`gaze_confidence`、`eye_in_head_*`、`gaze_dynamics`；支持 `apply_occlusion` 同帧遮挡回退。 |
| **危险行为**<br>[`perception/behavior_tracker`](perception/behavior_tracker/README.md) | `behavior_tracker.run(frame, head, timestamp=..., frame_id=..., eye_gaze=..., profile=...)` | 输出确认事件列表 `list[dict]`（`label`、`conf`、`bbox`、`duration_sec`），拆分物理头姿（`head_down`、`head_turn_left/right`）与视线偏离（`gaze_down`、`gaze_off_road`），并在 `behavior_observation` 输出 `orientation`、`face_actions`、`occlusion_hint`、`gaze_alignment`、`behavior_meta`。 |
| **疲劳检测** | [`FatigueDetector.evaluate(state)`](decision/README.md) | 同帧遮挡修正后写入 `state["fatigue"]`。由 `decision.enabled` 控制，关闭时为 `None`。 |
| **综合风险** | [`RiskDecision.evaluate(state)`](decision/RISK.md) | `risk_level` 为 0 正常、1 预警、2 危险，观测不足时可能为 `None`。返回 `active_events` 和精简的 `llm_summary`，管线用 `llm_due` 标记建议发送时机。 |
| **语音交互** | [`VoiceManager.sync_risk(state, user_id)`](interaction/README.md) | 本地危险提醒与 LLM 回复共用一个播放线程。主循环不会自动上传驾驶数据。 |
| **身份 / 存储** | `identity.identify` / `storage.save_event` | 接口预留。 |

## 快速开始

### 1. 一键安装运行环境（默认 ONNX GPU）

统一使用 Conda Python 3.10，`requirements.txt` 默认安装 `onnxruntime-gpu[cuda,cudnn]`（自带 CUDA 12 与 cuDNN 9 运行时，无需单独安装 CUDA Toolkit；无 NVIDIA GPU 时主流程自动回退 CPU）：

```bash
conda create -n smart-dms python=3.10 -y
conda activate smart-dms
pip install -r requirements.txt
pip install -r ui/requirements.txt
```

> 如需自行导出 ONNX 权重或微调模型，请另建训练环境安装 PyTorch 与 `requirements-train.txt`：
> `conda create -n smart-dms-train python=3.10 -y && conda activate smart-dms-train && pip install -r requirements-train.txt`

### 2. 下载与准备推理权重

主流程运行需要 `weights/` 下存在 5 个权重文件：`face_landmarker.task`、`hand_landmarker.task`、`behavior_yolo.onnx`、`yolo26n-pose.onnx`、`l2cs_gaze360.onnx`（详表见 [weights/README.md](weights/README.md)）。

**方式 A（推荐，直接网络下载全部 5 个权重，免训练环境）**：`behavior_yolo.onnx`（微调五类行为检测权重）、`yolo26n-pose.onnx` 与 `l2cs_gaze360.onnx` 已发布在本仓库 GitHub Releases（同时备份在组内网盘），配合两个官方 MediaPipe 模型可直接一键下载到 `weights/` 启动：

```bash
curl -fL -o weights/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -fL -o weights/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
curl -fL -o weights/behavior_yolo.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/behavior_yolo.onnx
curl -fL -o weights/yolo26n-pose.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/yolo26n-pose.onnx
curl -fL -o weights/l2cs_gaze360.onnx https://github.com/HuaSanly/SmartDMS/releases/latest/download/l2cs_gaze360.onnx
```

**方式 B（从官方原始权重自助导出姿态模型与公开基座）**：先执行上方下载命令，再下载 YOLO26 官方 `.pt` 并在训练环境导出姿态权重 `yolo26n-pose.onnx`（注：官方 `yolo26s.pt` 导出的 `behavior_coco.onnx` 仅含公开 COCO 类别、不含香烟，仅作基座对照）：

```bash
curl -fL -o weights/yolo26s.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt
curl -fL -o weights/yolo26n-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt

# 在 smart-dms-train 环境中导出为 ONNX
python -m perception.behavior_tracker.training.models export weights/yolo26n-pose.pt weights/yolo26n-pose.onnx
python -m perception.behavior_tracker.training.models export weights/yolo26s.pt weights/behavior_coco.onnx
```

视线模型 `L2CSNet_gaze360.pkl` 需从 [L2CS-Net 官方仓库](https://github.com/Ahmednull/L2CS-Net#demo) 下载到 `weights/L2CSNet_gaze360.pkl`，再在训练环境执行导出：

```bash
python perception/eye_tracker/training/export_onnx.py weights/L2CSNet_gaze360.pkl weights/l2cs_gaze360.onnx
```

### 3. 准备本地语音库（可选）

本地音频和用户偏好不随 Git 分发。首次使用语音预警时，任选以下一种建库方式。先安装 `requirements.txt` 中的依赖，激活 `smart-dms` 环境，进入项目根目录。以下命令以 Windows PowerShell 为例，请在监测程序关闭时执行。

**方式 A（推荐，Windows 离线生成）**

使用 [32 条默认中文文案](interaction/default_texts.json) 和 Windows SAPI 中文音色生成 WAV。若本机没有可用的中文音色，请安装 Windows 中文语音包或使用方式 B。生成过程无需 GPU 或网络服务。

```powershell
python -m interaction create-default
```

**方式 B（导入已有音频）**

从组内网盘获取完整的 32 条 WAV，解压至项目根目录下的 `tmp/voice_pack/`。该目录应直接包含按[默认文案](interaction/default_texts.json)编号命名的音频文件（如 `A01.wav`、`A02.wav` 等），格式为 24 kHz、单声道、16 位 PCM WAV。

```powershell
python -m interaction import shared tmp/voice_pack
```

再次执行会选择已安装的 `shared` 库。如需导入另一套音频，请将命令中的 `shared` 换成新的库 ID。

两种方式均通过语音管理器校验并保存音频和索引，默认位置为 `interaction/voice_library/`。成功建库并选择后，下次启动监测程序会自动加载，且该目录已被 Git 忽略。更多语音管理接口见 [interaction/README.md](interaction/README.md)。

如需使用麦克风唤醒和语音识别，还需按照 [weights/README.md](weights/README.md) 和 [语音对话说明](interaction/dialogue/README.md) 准备 KWS、ASR 模型。

### 4. 启动与调试

**启动 PyQt6 桌面客户端**

在项目根目录执行以下命令。首次使用需要安装桌面端依赖。

```powershell
conda activate smart-dms
python -m pip install -r ui/requirements.txt
python -m ui.desktop
```

已安装依赖并激活环境时，直接执行 `python -m ui.desktop` 即可。界面操作详见 [ui/README.md](ui/README.md)。

**主流程与调试命令**

桌面端和下方调试入口共用监测管线，请勿同时打开同一摄像头。

启用 `interaction.enabled` 后，危险事件可通过已选择的语音库播报。静默实验可在 [configs/params.yaml](configs/params.yaml) 中关闭该开关。

```bash
# 启动 PyQt6 桌面客户端（推荐，正式演示与日常使用入口）
python -m ui.desktop

# 可选：未安装 PyQt6 时启动轻量 OpenCV 调试 HUD（按 H 切换辅助框，按 Q / ESC 退出）
python main.py --show-ui

# 运行回归测试
python -m unittest discover -s tests -v
```

常用参数均在 [configs/params.yaml](configs/params.yaml) 中配置（如镜像源设置 `eye_tracker.gaze_gating.yaw_sign: -1`、左右舵 `gaze_zones.driver_side`、支架手机抑制角度 `phone_align_deg` / `phone_suppress_deg`）。本地语音管理无需云端密钥。个性化文案由外部模块提供。

## 协作与开发规范

设置 `main` 为主分支，成员按模块拉取分支聚焦提交。接口模板、环境约定与合并前自检清单见 [CONTRIBUTING.md](CONTRIBUTING.md)。
