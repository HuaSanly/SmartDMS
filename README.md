# Smart-DMS

Smart-DMS 智能多模态驾驶员监测与交互系统。

## 当前进度与五层架构

| 层次 | 现状与职责 |
| --- | --- |
| 1. 视频采集与预处理 | **已接入**。OpenCV 采集摄像头或本地视频，支持去畸变、水平镜像与有界队列优先最新帧。 |
| 2. 身份与个性化 | 配置身份库和 YuNet/SFace 权重后识别驾驶员，按本人档案加载基线和偏好。未确认身份时使用匿名会话。 |
| 3. 多模型感知与联动 | **已接入并联动**。`head_tracker` 提取 478 关键点与 6D 头姿；`eye_tracker` 计算眼嘴开合、PERCLOS、3D 视线、质量门控与座舱分区；`behavior_tracker`（默认 `stride=2`、GPU 推理）融合头姿、视线落点、物体、骨架与手部关键点检测异常行为，并双向反馈遮挡保护眼部指标。 |
| 4. 状态决策与交互 | [疲劳检测](decision/README.md)与危险行为共同进入[综合风险决策](decision/RISK.md)。预警时观察，危险时由[语音管理器](interaction/README.md)异步播报本地提醒。 |
| 5. 展示与持久化 | [PyQt6 桌面客户端](ui/README.md)和 OpenCV `DebugView` 展示监测状态。启用存储后在 `storage/` 记录 SQLite 行程和风险事件，结束时生成 Markdown 和 JSON 报告。 |

## 目录结构

```text
SmartDMS/
├── configs/           # 全局参数配置（params.yaml）与相机内参模板
├── camera/            # 视频采集、去畸变与标定
├── perception/
│   ├── head_tracker/      # 模块 1：478 关键点、6D 头姿、ROI 与主驾人脸锁定
│   ├── eye_tracker/       # 模块 2：EAR/MAR/PERCLOS、L2CS 视线、质量门控与座舱分区
│   └── behavior_tracker/  # 模块 3：物体/骨架/手部与视线联动异常行为检测
├── identity/          # 模块 4：身份识别与个性化基线
├── decision/          # 模块 5：疲劳检测、综合风险分级与 LLM 摘要
├── interaction/       # 模块 6：异步播报、LLM 回复入口与个性化语音库
├── personalization/   # 驾驶员会话、个人基线、行程记忆与报告问答
├── storage/           # 本地身份库和行程输出目录
├── ui/                # PyQt6 桌面客户端、驾驶员档案与 OpenCV 调试视图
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
| **身份 / 存储** | `YfDriverSession.identify` / `record_frame` / `report` | 驾驶员档案、行程记录、风险事件和语音回执。 |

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

**方式 B（从官方原始权重自助导出 ONNX）**：使用 COCO 基座对照时，将 `behavior_tracker.detect_path` 改为 `weights/behavior_coco.onnx`，移除指向五类模型的两个补检路径。先执行上方两条 MediaPipe 下载命令，再下载 YOLO26 官方 `.pt` 并在训练环境导出：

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

### 5. 行程、档案和车机

普通启动使用 `identity.database_path`、`identity.model_dir` 和 `storage.report_dir`。开启存储后，每次运行创建独立行程目录。没有可用身份库或模型时只记录匿名行程。关闭存储后不记录行程。联调入口 `--driver-review-out` 仍接受指定输出目录。

驾驶员界面使用 PyQt6 和 Fluent Widgets。首次使用请在项目的 Python 环境中安装 [界面依赖](ui/requirements.txt)。注册需要本地人脸模型，校准还需头部追踪权重。

停车后运行 `python main.py --enroll` 打开首次注册页。确认本地保存授权后拍摄单人照片，按提示看向前方约五秒，选择播报风格和辅助提醒偏好后保存。昵称、座椅位置、空调温度和姿态校准均可跳过。选择访客模式会启动匿名监测，关闭本次身份识别和行程存储。使用 `--enroll --video 路径` 可用录像演示，档案只存于临时库，退出时清除。

运行 `python main.py --handover` 可在停车或室内模拟时测试换驾。A 和 B 分别确认授权并完成临时注册后，按 A → B → A 顺序单独入镜。只有一位驾驶员时，在 B 的注册页选择“只有一人 · 只测 A”，测试离座和重新识别。窗口显示当前驾驶员、姿态校准和播报风格。测试完成或关闭窗口时会清理临时档案、模板和行程记录。

在注册页选择“管理我的档案”，通过人脸确认后可修改个人偏好、重新校准或确认删除。删除会清除当前身份库中的档案和模板、关联记忆库中的基线和行程，以及关联报告中的个人事件。共享报告保留其他驾驶员的事件和回执，移除混合统计和缺少归属的旧问答。管理前须结束当前行程。自定义记忆库需在 `storage.memory_db` 指定原路径。

注册或管理档案保存后，选择“开始监测”即可进入主流程。已有档案的驾驶员也可以停车后运行 `python main.py --calibrate`，确认身份后进行约五秒的姿态校准。选择“保存校准并开始监测”会替换该驾驶员的眼部开合、俯仰和偏航基线，清除其旧的感知基线。选择“沿用已有设置 · 开始监测”会跳过校准。录像演示只支持 `--enroll --video`。

监测开始后重新识别驾驶员。眼部开合基线用于闭眼判断，头部角度基线用于姿态、视线和疲劳判断。身份待确认时使用默认参数，确认换驾后重新累计行为和疲劳指标。勾选“允许在稳定驾驶时更新个人基线和眨眼频率”后，系统在风险为零、有效观测达到 30 秒且视线和行为质量满足条件时学习。

使用已有注册档案回放录像并查看历史，分别执行以下命令。

```bash
python main.py --video videos/drive.mp4 --identity-db storage/drivers.sqlite3 --review-chat
python -m identity --db storage/drivers.sqlite3 history --user-id D-01
```

历史只统计本人、指定数据来源、同一身份库的已结束行程。自定义记忆库时，两条命令都可传 `--memory-db`。报告里的编号按行程顺序排列，问答只查询本人的事件。

重新打开已保存的报告时，指定报告 JSON、原身份库和驾驶员 ID。使用自定义记忆库时加上 `--memory-db`。

```bash
python main.py --review-report storage/trips/trip-xxx/trip_report.json \
  --identity-db storage/drivers.sqlite3 --review-driver-id D-01 --review-voice
```

说“你好小安”唤醒，播报结束后可直接追问，说“结束对话”退出。每轮计时保存在报告目录的 `voice-timing-*.jsonl`。等待时间从本地语音活动检测估算的句末算到播放器启动。记录中的 `synthesis_ms` 表示语音合成耗时，`playback_queue_ms` 表示音频生成后到播放器启动的等待时间。文字连续复盘可将 `--review-voice` 换成 `--review-chat`。

在运行程序的电脑上设置环境变量 `DEEPSEEK_API_KEY`，或将 [.env.example](.env.example) 复制为项目根目录的 `.env` 并填写该项。环境变量优先，密钥只保存在本机。开启报告语音或文字问答后，默认使用 DeepSeek 回答报告追问和普通聊天。桌面端请在停车后从“行程复盘”页选择“语音复盘”。确认后结束当前监测，保存报告并释放监测设备，再打开麦克风。复盘结束后可重新开始监测。

单独说“你好小安”时，助手会将问候发给 DeepSeek 并等待后续提问。直接连着提问时，助手会提交识别出的问句。每轮发送本人本次行程的事件编号、风险类型与等级、观测时长、门槛、判断依据、观测缺失情况、当前问句和最近两轮对话。报告中的身份标识、人脸、录音和个人偏好留在本机。问句和最近两轮对话按原文发送。缺少密钥时停止启动并提示配置。请求失败时提示错误并等待重新唤醒。请求失败、取消或结束会话时清空对话上下文。

临时使用本地复盘可加 `--review-local`，长期关闭自动使用 DeepSeek 可将 `interaction.review_assistant_enabled` 设为 `false`。保留的 `--review-assistant` 会单独询问授权，允许临时输入密钥。行车中的实时对话沿用独立授权。

对话默认使用驾驶员档案中的播报风格。说“我有点紧张”或“我今天很开心”时，小安会根据这句话调整当轮回应。说“温柔一点”“说慢一点”“简短一点”可以临时调整后续回答。说“我的语音偏好是什么”可查看当前设置，“恢复默认”会恢复档案风格和默认语速。临时设置在换驾或会话结束时清除，长期风格在“管理我的档案”中保存。

本地对话和 DeepSeek 报告问答都支持偏好指令和情绪自述。偏好指令在本机处理，调整语速或风格后可继续追问同一事件。语气情绪识别默认关闭。安装 [SenseVoice 情绪模型](weights/README.md) 并将 `interaction.review_emotion_enabled` 设为 `true` 后，可在报告语音复盘中试用。明确自述优先，模型无法判断时使用当前偏好。Mac 使用本地中文音色调节语速、音高、音量和句间停顿。驾驶风险提醒继续使用原有的本地警告音。

车机端可通过 `main(..., vehicle=adapter)` 或 `SmartDMSPipeline(..., vehicle=adapter)` 注入 [VehicleAdapter](interaction/vehicle.py)。`read_state()` 提供停车状态、路况和导航提示。座椅和空调设置需要已确认身份、风险为 0、停车状态有效，驾驶员须在 30 秒内说“确认调节”。车机需在执行时再次校验停车、身份及设备范围，确认完成后才返回成功。录像回放只读取状态。未接车机时只能查询档案设置。

## 协作与开发规范

设置 `main` 为主分支，成员按模块拉取分支聚焦提交。接口模板、环境约定与合并前自检清单见 [CONTRIBUTING.md](CONTRIBUTING.md)。
