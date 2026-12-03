# Smart-DMS 

Smart-DMS 是智能多模态驾驶员监测与情感交互系统。它将头姿、眼嘴比例、视线等几何特征与自训练模型的分类和检测结果结合，用于实时监测疲劳、分心与危险行为。系统通过刷脸加载个人基线，并提供分级预警和个性化语音干预。

## 五层架构与本阶段范围

| 层次 | 数据流与职责 |
| --- | --- |
| 1. 视频采集与预处理 | OpenCV 从摄像头或本地 MP4 读取 BGR 帧。采集线程写入有界队列，队列满时淘汰旧帧，优先处理最新画面。 |
| 2. 身份与冷启动校准 | 检测到人脸后由 InsightFace 识别。已注册驾驶员从 SQLite 加载个性化基线与语音风格，新驾驶员正视校准 5 秒。 |
| 3. 多模型感知推理 | 每帧提取 478 个关键点、头部 6D 位姿和 ROI，融合眼嘴几何与疲劳分类结果。危险行为检测每 3–5 帧执行一次，使用 ONNX Runtime 部署自训模型。 |
| 4. 状态决策与交互 | 合并时间窗口指标得到分级风险。一级提醒使用本地提示音，二级提醒由云端轻量 LLM 与 Edge-TTS 异步播报，冷却 25 秒。本阶段推进模块 6，模块 5 预留。 |
| 5. 展示与持久化 | SQLite 保存人脸特征、个性化参数与预警日志。联调采用 OpenCV HUD，正式 PySide6 与 PyQtGraph 界面（模块 7）预留。 |

本次交付为工程骨架。模块入口、调度、采集与 HUD 由后续开发实现。模块 5 和 7 通过目录、配置开关与 `DriverFrameState` 预留接入点。[全组数据契约](schemas.py)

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
├── weights/           # 推理权重同步说明
├── schemas.py         # 全组共享数据契约
├── pipeline.py        # 主流程调度与单帧处理管线
├── main.py            # 程序入口
├── requirements.txt
├── requirements-train.txt
├── .env.example
└── .gitignore
```

| 路径 | 维护责任 |
| --- | --- |
| `configs/`、`camera/`、`utils/`、`schemas.py`、`pipeline.py`、`main.py` | 成员 1（架构师）维护工程框架、配置、采集、主流程调度与共享契约。 |
| `perception/` | 成员 1 负责头姿，成员 2 和 3 负责视线与疲劳，成员 4 和 5 负责危险行为。 |
| `identity/`、`interaction/` | 成员 6 负责身份识别、基线校准、个性化参数、驾驶分析报告与语音提醒。 |
| `storage/` | 架构师提供 SQLite 连接及 WAL 并发管理封装，成员 6 维护人脸特征、个性化参数、预警日志三类表及 CRUD。 |
| `decision/`、`ui/` | 正式模块暂缓。成员 1 在联调期协调 OpenCV HUD，并统筹后续接入。 |
| `weights/` | 各模型负责人向网盘发布权重及版本说明，全员同步到本地。 |

## 六人分工与联调契约

以下为建议调用入口。模块内部可自行组织，跨模块数据统一引用 `schemas.py`。

| 成员 | 模块与交付物 | 调用约定与数据流 |
| --- | --- | --- |
| 1 | 模块 1，框架、线程采集、头部 6D 与标准 2D ROI。 | `head_tracker.run(frame)` 接收原图 BGR 帧，返回 `HeadPoseData`，含 `rvec`、`tvec`、`euler_angles`、关键点、人脸框、`rois` 与 `roi_bboxes`。[模块 1](perception/head_tracker/README.md) |
| 2 | 模块 2A，EAR/PERCLOS、眨眼、三维视线、座舱落点，向成员 6 提供基线字段。 | `eye_tracker.run(head_data, profile)` 接收 `HeadPoseData` 和 `DriverProfile`，与成员 3 共同产出 `EyeGazeData`，包含 `ear_avg`、`mar`、`gaze_target` 等字段。[模块 2](perception/eye_tracker/README.md) |
| 3 | 模块 2B，眼嘴模型训练、消融、ONNX 导出和疲劳融合。 | 消费眼嘴 ROI，按模型元数据完成预处理。与 2A 联调 `eye_closed_prob`、`yawn_prob` 和 `is_fatigued`。[模块 2](perception/eye_tracker/README.md) |
| 4 | 模块 3A，数据清洗、标签统一、YOLO 训练和评估。 | 交付危险行为 ONNX、类别 ID 到 `BehaviorLabel` 的映射、预后处理元数据和实验报告。[模块 3](perception/behavior_tracker/README.md) |
| 5 | 模块 3B，模型导入、抽帧推理、NMS、空间判定和时序防抖。 | `behavior_tracker.run(frame, head_data)` 接收原图及 `HeadPoseData`，优先使用可用的 `upper_body` ROI，返回 `List[BehaviorItem]`，检测框映射回原图。[模块 3](perception/behavior_tracker/README.md) |
| 6 | 模块 4、6，身份与校准、SQLite 表与 CRUD、LLM 分析和 TTS。 | `identity.identify(frame)` 接收 BGR 帧，返回 `DriverProfile`。`llm_agent.notify(profile, event, level)` 消费 `DriverProfile`、`AlertEvent`、`RiskLevel`，异步请求和播报，对调用方返回 `None`。[模块 4](identity/README.md)、[模块 6](interaction/README.md) |

## 搭建开发环境

1. **主系统环境。** 全员使用 Python 3.10，Windows 上从项目根目录执行以下命令。Linux/macOS 可用 `python3.10 -m venv .venv` 创建，再通过 `.venv/bin/python -m pip` 安装。

   ```powershell
   py -3.10 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **训练环境。** 模块 2、3 按需在独立的 Python 3.10 环境运行 `python -m pip install -r requirements-train.txt`，可使用 Colab 或 Kaggle。GPU 训练按目标 CUDA 版本选择配套的 PyTorch 与 torchvision wheel，导出的 ONNX 交回主系统环境验收。[PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/)
3. **本地环境变量。** 将 `.env.example` 复制为 `.env`，填写 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL` 和 `TTS_VOICE`，联调交互时启用 `interaction.enabled`。[环境变量模板](.env.example)
4. **权重。** 从组内网盘同步模块负责人指定版本的推理权重，按配置中的相对路径存放，并核对输入形状和类别映射。[权重目录说明](weights/README.md)
5. **模块配置与相机内参。** 全局模块开关统一在 `configs/params.yaml` 中维护，具体运行参数（如视频源、模型路径、帧步长等）随各模块开发逐步补充。未标定或实际画面与标定分辨率不匹配时，后续主流程将按画面宽高估算近似内参。[全局参数配置](configs/params.yaml)、[相机内参模板](configs/camera_intrinsics.yaml)

## 团队协作三条铁律

1. **统一数据结构。** 全员使用根目录 `schemas.py`。字段、坐标、单位或枚举需调整时，先与上下游对齐，由架构师统一修改契约和文档。
2. **训练与推理彻底分离。** 主系统只安装 `requirements.txt`，自训模型部署到 ONNX Runtime。模块 2、3 的包入口及推理路径禁止导入 `torch`、`ultralytics` 和训练目录。
3. **大文件和密钥严禁入库。** 权重、数据集、训练产物、本地数据库、日志与 `.env` 留在本机或组内网盘。提交前检查暂存区，尤其是新加文件及模型导出目录。

## Git 分支工作流

仓库由架构师在骨架验收后统一初始化。设置 `main` 为受保护分支，成员从最新的 `main` 开 `feat/mX-*`，例如 `feat/m2-gaze`、`feat/m3-onnx-inference`。按模块聚焦提交，附上本地验证结果与跨模块契约影响，再发起 PR 由架构师及相关模块负责人审查。通过审查后由架构师合入 `main`。
