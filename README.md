# Smart-DMS 

Smart-DMS 智能多模态驾驶员监测与交互系统。

## 五层架构与本阶段范围

| 层次 | 数据流与职责 |
| --- | --- |
| 1. 视频采集与预处理 | OpenCV 从摄像头或本地 MP4 读取 BGR 帧。采集线程写入有界队列，队列满时淘汰旧帧，优先处理最新画面。 |
| 2. 身份与冷启动校准 | 检测到人脸后由 InsightFace 识别。已注册驾驶员从 SQLite 加载个性化基线与语音风格，新驾驶员正视校准 5 秒。 |
| 3. 多模型感知推理 | 每帧提取 478 个关键点、头部 6D 位姿和 ROI，融合眼嘴几何与疲劳分类结果。危险行为检测每 3–5 帧执行一次，可使用 ONNX Runtime、PyTorch 等推理框架部署模型。 |
| 4. 状态决策与交互 | 合并时间窗口指标得到分级风险。一级提醒使用本地提示音，二级提醒由云端轻量 LLM 与 Edge-TTS 异步播报，冷却 25 秒。本阶段推进模块 6，模块 5 预留。 |
| 5. 展示与持久化 | SQLite 保存人脸特征、个性化参数与预警日志。联调采用 OpenCV HUD。 |

## 目录与权责

```text
SmartDMS/
├── configs/           # 默认配置、相机内参模板
├── camera/            # 视频采集与预处理
├── perception/
│   ├── head_tracker/      # 模块 1，头姿、关键点、ROI
│   ├── eye_tracker/       # 模块 2，眼部状态、视线与疲劳
│   └── behavior_tracker/  # 模块 3，危险行为
├── identity/          # 模块 4，身份与个性化校准
├── decision/          # 模块 5，风险决策后端
├── interaction/       # 模块 6，LLM 与语音交互
├── storage/           # SQLite 持久化
├── ui/                # 模块 7 预留与 OpenCV HUD
├── utils/             # 通用配置、日志和计时工具
├── weights/           # 推理权重
├── pipeline.py        # 主流程调度与单帧处理管线
├── main.py            # 程序入口
├── requirements.txt
├── requirements-train.txt
├── .env.example
└── .gitignore
```

| 路径 | 维护责任 |
| --- | --- |
| `configs/`、`camera/`、`utils/`、`pipeline.py`、`main.py` | 公共文件，谨慎更新 |
| `perception/` | 感知层，只输出感知信息层面的内容，用作后续decision |
| `identity/`、`interaction/` | 身份识别、基线校准、个性化参数、驾驶分析报告与语音提醒。 |
| `storage/` |  SQLite 连接及 WAL 并发管理封装，成员 6 维护人脸特征、个性化参数、预警日志三类表及 CRUD。 |
| `decision/`、`ui/` | 正式模块暂缓。联调期暂作 OpenCV HUD，并统筹后续接入。 |
| `weights/` | 本地权重存储 |

## 模块交互与数据契约

主流程通过 [pipeline.py](pipeline.py) 串联各模块，模块间默认使用普通 `dict`（或轻量自定义对象）传递数据，以下为各模块的建议调用入口与推荐字段约定，具体字段可随上下游联调按需扩展：

| 模块 | 调用入口 | 输入（Input） | 输出 / 数据约定（Output） |
| --- | --- | --- | --- |
| **视频采集**<br>`camera/` | `cam.read()` | 配置字典（来自 `configs/params.yaml`） | `(frame_id, timestamp, frame)`：帧编号、秒级时间戳、OpenCV BGR `uint8` 图像（已按配置完成去畸变与镜像）。摄像头使用采集时间，本地视频使用播放起点加媒体时间；流结束返回 `None`；`cam.intrinsics` 提供有效内参。 |
| **头部追踪**<br>[`perception/head_tracker`](perception/head_tracker/README.md) | `head_tracker.run(frame)` | `frame`：原图 BGR 图像 | 头部结果字典，建议含 `detected`（bool）、`face_bbox`、`rvec`、`tvec`、`euler_angles`（pitch/yaw/roll）、`landmarks_2d` / `landmarks_3d`、`roi_bboxes`（`left_eye` / `right_eye` / `mouth` / `upper_body` 原图半开像素框）。 |
| **眼部与视线**<br>[`perception/eye_tracker`](perception/eye_tracker/README.md) | `eye_tracker.run(frame, head, profile, timestamp=...)` | `frame`：原图 BGR 图像<br>`head`：头部追踪输出<br>`profile`：当前驾驶员参数（可为 `None`）<br>`timestamp`：帧时间戳（秒） | 返回 EAR、MAR、`left_eye_closed`、`right_eye_closed`、`eyes_closed`、`blink_count`、`blink_rate`、`perclos`、`gaze_vector_3d`、`gaze_target`。预留 `eye_closed_prob`、`yawn_prob`、`is_fatigued`、`is_distracted`。 |
| **危险行为**<br>[`perception/behavior_tracker`](perception/behavior_tracker/README.md) | `behavior_tracker.run(frame, head, timestamp=timestamp, frame_id=frame_id)` | `frame`：原图 BGR 图像<br>`head`：可选头部追踪结果；`timestamp` 为采集秒数时间戳 | `list[dict]`，包含 `label`、`conf`（0–1）、原图半开像素框 `bbox`、`duration_sec`；无确认事件返回 `[]`。`state["behavior_observation"]` 描述当前观测可用性和干扰原因。 |
| **身份与校准**<br>[`identity`](identity/README.md) | `identity.identify(frame)` | `frame`：BGR 图像（冷启动或无人重返时触发） | 驾驶员参数字典 `profile`，建议含 `user_id`、`name`、`is_registered`、`voice_style` 及个性化基线（`ear_base`、`mar_base`、`pitch_base`、`yaw_base` 等）。 |
| **风险决策**<br>[`decision`](decision/README.md) | `decision.evaluate(state)` | `state`：当前帧汇总状态字典 | 返回 `(risk_level, active_events)` 或含同名键的字典：`risk_level`（`0`=正常、`1`=一级预警、`2`=二级干预），`active_events` 为触发事件列表（每项建议含 `event_type`、`level`、`message`、`timestamp`、`metrics`）。 |
| **语音与大模型交互**<br>[`interaction`](interaction/README.md) | `interaction.notify(profile, event, level)` | `profile`：驾驶员参数<br>`event`：单条预警事件<br>`level`：风险等级 | 无同步返回值（`None`）；内部异步完成提示音或云端 LLM + Edge-TTS 播报，并自带冷却防刷屏。 |
| **持久化与调试视图**<br>[`storage`](storage/README.md) / [`ui`](ui/README.md) | `storage.save_event(profile, event)`<br>`view.render(frame, state)` | `storage`：驾驶员参数与预警事件<br>`ui`：当前帧图像与 `state` | `storage` 将预警与用户数据写入本地 SQLite；`ui` 渲染调试窗口，返回 `False` 表示用户请求退出。 |

`pipeline.process_frame(frame, frame_id, timestamp)` 每帧输出统一的汇总状态字典 `state`，固定包含：`frame_id`、`timestamp`、`phase`（`no_driver` / `identifying` / `monitoring`）、`profile`、`head`、`eye_gaze`、`behaviors`、`risk_level`、`active_events`、`latency_ms`。

## 搭建开发环境

1. **主系统环境。** 统一使用 Conda 管理 Python 3.10 环境（Windows / Linux / macOS 命令一致），在项目根目录安装基础公共依赖：

   ```bash
   conda create -n smart-dms python=3.10 -y
   conda activate smart-dms
   pip install -r requirements.txt
   ```

   不限制推理阶段仅使用 ONNX Runtime，各模块可按需在主环境中扩展安装 `torch`、`torchvision`、`ultralytics` 等框架及第三方依赖，并在对应模块 `README.md` 中注明新增依赖与设备配置方式。
2. **深度学习扩展与训练环境。** 需要使用 PyTorch、Ultralytics 等框架进行推理或训练的模块，可直接在 `smart-dms` 环境中安装，或按需新建独立 Conda 环境（例如 `conda create -n smart-dms-train python=3.10 -y`）后参考 `pip install -r requirements-train.txt` 安装；也可使用 Colab / Kaggle 训练。GPU 环境按目标 CUDA 版本选择配套的 PyTorch 与 torchvision wheel，推理端既支持导出 ONNX，也支持直接使用 PyTorch 等原生权重部署。[PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)
3. **本地环境变量。** 将 `.env.example` 复制为 `.env`，填写 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 和 `TTS_VOICE`，联调交互时启用 `interaction.enabled`。[环境变量模板](.env.example)
4. **权重。** 按配置中的相对路径存放。[权重目录说明](weights/README.md)
5. **模块配置与相机内参。** 全局模块开关统一在 `configs/params.yaml` 中维护，具体运行参数（如视频源、模型路径、帧步长等）随各模块开发逐步补充。未标定或实际画面与标定分辨率不匹配时，后续主流程将按画面宽高估算近似内参。[全局参数配置](configs/params.yaml)、[相机内参模板](configs/camera_intrinsics.yaml)

### 模块1：Headtracker

1. **获取推理权重**（在项目根目录执行）：

   ```bash
   curl -L -o weights/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
   ```

2. **运行与调试预览**：激活 `smart-dms` 环境后执行 `python main.py --show-ui`，窗口将实时叠加人脸/ROI 框、关键点、鼻尖 3D 坐标轴及 `Pitch / Yaw / Roll`、`Tvec (mm)`。
3. **常用配置**（见 [`configs/params.yaml`](configs/params.yaml) 的 `head_tracker` 节点）：
   - `pose_mode`：默认 `pnp_rigid`（基于 10 个刚性关键点与相机内参的 3D 位姿恢复），可切换为 `mediapipe` 对比原生矩阵输出。
   - `pose_smooth`：默认 `true`，控制 `pnp_rigid` 模式的时序平滑开关。
   - `running_mode`：默认 `video`（带帧间追踪），可切换为 `image` 逐帧独立检测。
4. **下游取用**：每帧返回 `detected`、`face_bbox`、`rvec`、`tvec`（mm）、`euler_angles`（度）、`landmarks_2d` 与 `roi_bboxes`（`left_eye` / `right_eye` / `mouth` / `upper_body`）。模块不预裁剪 BGR 图像，下游按 `frame[y1:y2, x1:x2]` 自行切片。详细约定见 [头部追踪模块说明](perception/head_tracker/README.md)。


### 模块 2 眼部开合与视线

准备 `weights/face_landmarker.task` 后，在主环境运行 `python main.py --show-ui`，可查看头姿、睁闭眼状态、EAR、MAR、眨眼频率和 PERCLOS。启用视线叠加时另需 `weights/l2cs_gaze360.onnx`。[眼部追踪模块说明](perception/eye_tracker/README.md#运行)

## Git 分支工作流与开发规范

仓库在骨架验收后统一初始化。设置 `main` 为受保护分支，成员从最新的 `main` 开分支。建议模板如下：成员A，新建分支`A-main`为云端分支自行维护，按需合并到主分支，按模块聚焦提交。

详细的模块接口模板、环境扩展方式、权重管理及合并前自检清单，请见 [开发与代码融合规范](CONTRIBUTING.md)。
