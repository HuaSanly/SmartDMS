# 模块 3 · 异常驾驶行为检测

模块使用 YOLO26s 检测物体，用 YOLO26n-Pose 提取全图多人骨架，使用 MediaPipe 手指关键点佐证主驾持物。上游头姿和人脸关键点同时提供方向、闭眼和哈欠证据。所有确认事件通过同一结构化列表输出。

| 标签 | 识别线索 |
| --- | --- |
| `phone_call` | 主驾持手机于头部侧面耳区。允许手机与耳朵留有间距，间距上限随主驾在画面中的尺度变化 |
| `phone_use` | 手机位于主驾正前方操作区，或主驾低头转向斜前方手机。朝向与手机位置一致时给出更高的行为证据分，支持手腕出画 |
| `smoking` | 香烟本体同时靠近驾驶员手和嘴 |
| `drinking` | 杯或瓶随驾驶员抬手靠近嘴部，持续保持手-容器-嘴部关系 |
| `eating` | 食物同时靠近驾驶员手和嘴 |
| `eye_rubbing` | 手靠近眼部，手腕相对眼部有多次方向反转 |
| `driver_interference` | 外部手腕、手肘或前臂侵入头部、躯干及手臂保护区域，结合接近距离、重复进入、持续纠缠和双方动作的时间关联 |
| `possible_shove` | 旁人迅速接近主驾躯干，主驾身体产生同向位移。比较相对运动以过滤相机共同平移 |
| `possible_fight` | 主驾与同一人的手臂在短时间内反复朝彼此接近，且两人保持近距离互动 |
| `head_down` | 驾驶员头部 Pitch 相对正常基线持续向下偏移 |
| `look_left`、`look_right` | 优先使用有效视线水平角，否则使用头部 Yaw，方向以驾驶员自身为准 |
| `yawning` | 归一化内唇开度大且持续约 0.95 秒，嘴被手遮挡时暂停确认 |
| `eyes_closed` | 双眼开度同时偏低且持续约 0.70 秒，短眨眼和单眼闭合会被过滤 |

推搡和冲突提示依据二维视频中的动作关系。实际身体接触需要现场确认。普通递物、短暂触碰与静态手臂交叉用于阴性对照。冲突规则只看涉及主驾的两人互动，画外只伸进一只手或长时间遮挡时覆盖有限。香烟过小、闭眼和嘴部遮挡等机位边界需要实拍验证。

## 部署与独立 Demo

正式运行环境使用仓库 `requirements.txt`。物体和骨架使用 ONNX Runtime，头姿和手指使用 MediaPipe。手指模型使用 `weights/hand_landmarker.task`，配套 Windows 工作区已安装。可在模块配置通过 `hand_path` 指定位置。重新部署时使用官方模型，当前文件 SHA-256 为 `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`。权重和视频按仓库规则保存在本地。[Hand Landmarker 模型](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) · [权重说明](../../weights/README.md)

主环境统一用 Conda Python 3.10，沿用仓库的 OpenCV 4.11.0.86、NumPy 1.26 系列和 ONNX Runtime 1.20.1–1.23.x。正式推理走 CPU，安装命令为 `python -m pip install -r requirements.txt`，无需安装 CUDA 或 PyTorch。模块 3 的 ONNX 主链路实测使用 Python 3.10.11、NumPy 1.26.4、OpenCV 4.11.0.86 和 ONNX Runtime 1.23.2。

训练环境可先按项目候选组合安装同一发布系列的 PyTorch 和 torchvision。CUDA 12.8 命令适用于支持该 wheel 的 Windows/Linux NVIDIA 驱动环境，CPU 使用同版本的 CPU wheel。模块 3 在 Windows、Python 3.10.11、RTX 3060 12GB 上已用 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128 和 Ultralytics 8.4.229 验证 GPU 推理及一轮兼容性训练。首次正式训练使用 PyTorch 2.7.1+cu118 和 torchvision 0.22.1+cu118。全模块的 CUDA/PyTorch 最终组合由团队联调确认。 [PyTorch 官方版本矩阵](https://pytorch.org/get-started/previous-versions/#v2100)

```powershell
conda create -n smart-dms-train python=3.10 -y
conda activate smart-dms-train
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt
python -m pip check
python -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

CPU 安装把上面的 `cu128` 改为 `cpu`。训练脚本默认按 CUDA、MPS、CPU 选择设备，也可用 `--device` 明确指定。完整训练依赖含有间接引入 `opencv-python-headless` 的软件包，建议主环境和训练环境分别安装，以便主环境保留摄像头调试窗口。PyTorch Demo 可传 `--no-display --output OUT`。

```powershell
python -m perception.behavior_tracker.demo 0 --with-head --mode presentation
python -m perception.behavior_tracker.demo input.jpg --no-display --output runs/behavior/input.jpg
python -m perception.behavior_tracker.demo input.mp4 --with-head --mode debug --no-display --output runs/behavior/annotated.mp4 --jsonl runs/behavior/frames.jsonl
```

默认的 `presentation` 显示取景角框、简洁状态和确认事件。按 **D** 切换到骨架、原始检测框、候选、头姿和眼嘴开度诊断。正视镜头并睁眼时可按 **C** 校准角度与眼睛开度基线。按 **Q** 退出。`--with-head` 使用现有头部模块和 `weights/face_landmarker.task`。使用预训练检测基线时可传 `--detect weights/behavior_coco.onnx`，其状态会将 `smoking` 标为不可用。图片显示单帧证据，视频与摄像头执行时序确认。视频优先取媒体时间戳，后端无法提供有效时间戳时才回退到 FPS。Demo 结束打印执行模型的帧平均耗时、P95 和整段处理 FPS。

实时窗口默认以 1280×720 打开并可拖动缩放。摄像头也默认请求 1280×720。若设备返回 4:3 等比例，窗口会保留原比例并填充边缘，推理与导出继续使用原图。调试模式的 `Source` 显示实际分辨率。通过 `--camera-size WIDTH HEIGHT` 和 `--window-size WIDTH HEIGHT` 分别调整采集请求和初始窗口大小。实时预览按 **D** 切换调试信息，按 **R** 重新选择监测对象。

### NVIDIA CUDA 推理

物体检测和骨架模型可用 `--onnx-device cuda` 切换到 CUDA。预览的 `CUDA Infer` 表示当前 ONNX 模型已启用 CUDA，`--with-head` 使用的头姿模块仍在 CPU 上。直接启动 Demo 时默认用 CPU。指定 CUDA 后，CUDA 会话无法初始化时会显示错误。

Demo 用 `phone_detect_path` 指定的 `weights/behavior_coco.onnx` 对主驾区域补检手机，约每 0.19 秒刷新没有被全图证据覆盖的候选。全图和补检框共用主驾行为规则。手腕或手指靠近画面下沿时会尝试补找手指，仅以可见画面内的接触点接受补检结果。人耳骨架点缺失时，可用已匹配主驾的人脸边缘辅助判断通话位置。

Demo 的 `phone_use_front` 默认开启。主驾脸前和胸前保留位置证据。手机偏到斜前方时，主驾低头且转头方向与手机一致，可以扩展操作区并得到更高的行为证据分。只在侧面举起手机、头朝前时，手机框和握持证据本身无法触发用机。缺少握持证据时，仅接受近似竖持的检测框，允许轻微倾斜和下沿裁切。已归属乘客的手机会被排除。用机仍需约 0.65 秒确认，靠耳通话继续使用握持证据且优先。调试界面的百分比表示行为证据分。

在 Windows x64 交接包根目录，可从已恢复的 CPU 环境建立独立 CUDA 环境。CUDA 安装需要网络和兼容的 NVIDIA 驱动。[ONNX Runtime CUDA 依赖](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)

```powershell
$runtime = (Resolve-Path .runtime).Path
$env:PATH = "$runtime;$runtime\Library\bin;$runtime\DLLs;$env:PATH"
.\.runtime\python.exe -Im venv --without-pip .venv-behavior-cuda
Set-Content .venv-behavior-cuda/Lib/site-packages/smartdms-offline.pth `
    '../../../.venv-behavior/Lib/site-packages' -Encoding ascii
.\.runtime\python.exe -Im pip --python .venv-behavior-cuda install 'onnxruntime-gpu[cuda,cudnn]==1.23.2'
.\perception\behavior_tracker\Run-CUDA.cmd
```

该脚本默认打开 `0` 号摄像头，启用头姿并进入演示界面，每两帧执行一次 ONNX 推理。手部推理仅在有相关物体或脸部互动线索时运行。传入视频路径和参数可复用同一环境进行回放。已有 CUDA 12 和 cuDNN 9 DLL 时，可在 CUDA 环境只安装 `onnxruntime-gpu==1.23.2`，并将环境变量 `SMARTDMS_CUDA_DLL_DIR` 指向 DLL 目录，或把目录链接到 `.venv-behavior-cuda/cuda-runtime`。

### 课堂验收

1. 主驾坐进中央框，正视时按 **C**。对照桌面手机、手持操作和贴耳通话，再分别测试道具香烟与抬杯喝水。
2. 依次低头、左右转头、张嘴保持约一秒、双眼闭合约一秒。用短眨眼、短暂张嘴和侧脸作阴性对照。
3. 第二人留在框外。对照其独自操作物体、正常递物，以及无身体接触的模拟干扰和双方快速动作。查看确认事件，可按 **D** 查看触发原因。
4. 移动摄像头让主驾离画再回到框内。检查离画期间无旧事件，回框后重新判定。现场测试记录光照、机位和可见性，并与离线回放结果分别记录。

### 公共接口

```python
from perception.behavior_tracker import BehaviorTracker

tracker = BehaviorTracker()
events = tracker.run(frame, head, timestamp=timestamp, frame_id=frame_id)
observation = tracker.last_observation
```

`events` 是 `list[dict]`。每项含 `label`、0–1 置信度 `conf`、原图半开像素框 `bbox=(x1, y1, x2, y2)`、实测秒数 `duration_sec`。确认时间只累加相邻有效阳性观测之间的秒数，孤立的检测波动能暂停计时，过期后重新确认。持续时长是首个候选至最后一次阳性观测，短时遮挡和旧结果缓存期间冻结。和主系统联调时读取 `state["behaviors"]` 和 `state["behavior_observation"]`。观测字典保留 `state`、`observed_labels`、缓存标识、驾驶员 ID 及原因，并提供 `driver_lock`（`searching`、`locked`、`lost`）、`held_labels` 和 `orientation`。按 `observed_labels` 判断单项行为可用性。应用切换驾驶员会话时调用 `tracker.reset()` 或 `pipeline.reset()`。

Demo 默认用 `driver_selection: seat`，主驾框在横向中央 50%。按头部或肩部位置筛选框内人员，并选取离框中心最近的一人。候选稳定达到 `acquire_hits` 后锁定，默认两次采样。离开主驾框或暂时没有人时，撤销当前锁定和行为事件。之后有人进入框内可以自动重锁。使用 `--driver-roi X1 Y1 X2 Y2` 可覆盖主驾框。框外人员参与物品归属和主驾受干扰判断，其个人行为不会作为主驾事件。人体推理使用全图。

主流程调用 `BehaviorTracker` 时，`driver_selection: track` 按跨帧轨迹锁定，也是直接调用该类的默认值。此模式比较共同可见的上半身点和最近可靠的脸部关键点，按 `reidentify_sec` 寻找原主驾。Demo 用此模式时，恢复窗口内显示 `RECOVERING DRIVER`，超时后显示 `DRIVER LOST` 并提示按 **R**。两种模式均可通过模块配置选择。[模块配置](../../configs/params.yaml)

### 头姿与视线联调

`head_tracker` 提供以度为单位的 `euler_angles.pitch/yaw/roll` 和 `face_bbox`。模块 3 先将人脸匹配到主驾，再逐帧更新事件。单人低头使骨架脸点暂时不可用时，可用肩部位置匹配有效的头姿。Demo 默认相对基线 Pitch 向下偏移 18°、持续 0.65 s 确认，回到 12° 内释放。主流程的默认阈值为 22° 和 15°。主驾仍在框内时，已确认的低头可在头姿短暂缺失时保留，默认最多 0.75 s，缺失期间持续时间冻结。左右看默认相对 Yaw 偏移 25°、持续 0.75 s，回到 17° 内释放。可用 `--head-baseline PITCH YAW` 传入正视时的读数，或在模块配置中调整以下字段。

```yaml
behavior_tracker:
  head_orientation:
    pitch_base: 0.0
    yaw_base: 0.0
    pitch_sign: 1
    yaw_sign: 1
    down_enter_deg: 22.0
    down_exit_deg: 15.0
    look_enter_deg: 25.0
    look_exit_deg: 17.0
  confirm_sec:
    head_down: 0.65
    look_left: 0.75
    look_right: 0.75
```

默认符号适用于现有正装、非镜像画面的 PnP 坐标。镜像源先实测左右，反向时可设 `yaw_sign: -1`。上游姿态不足时，相应行为不出现在 `observed_labels`；仅凭视线上下偏移不会产生 `head_down`。

在独立 Demo 中加入 `--with-gaze` 会同时启用头部和眼部追踪；当前视线与头姿基线默认读取 `configs/params.yaml` 中的常量参数，独立 Demo 仍支持按 **C** 记录当前帧头姿与眼部参考。

调用方可同时传入 `eye_gaze=state["eye_gaze"]` 和 `profile=state["profile"]`。物理头姿输出 `head_down` 和 `head_turn_left/right`，有效视线独立输出 `gaze_down` 和 `gaze_off_road`。后视镜和仪表默认持续 2 秒才确认离路，腿部等区域默认 1 秒。旧有 `look_left/right` 在视线无效时回退到头姿。眼嘴指标、遮挡、目标对准和视线上下文分别记录在 `behavior_observation` 的 `face_actions`、`occlusion_hint`、`gaze_alignment` 和 `behavior_meta`。

## 公开来源与数据准备

| 来源 | 许可证与处理结果 |
| --- | --- |
| [COCO 2017](https://docs.ultralytics.com/datasets/detect/coco/) | 标注 CC BY 4.0，图片许可逐图记录。保留原 train/val 划分，映射手机、杯、瓶，以及香蕉、苹果、三明治、橙子、热狗、披萨和甜甜圈。优先人框附近且面积较小的目标。 |
| [CigDet v1](https://doi.org/10.17632/6hyrr8typ7.1) | CC BY 4.0，原始 557 张图，发布者提供香烟本体框。归档校验 SHA-256，保留原测试来源，从原训练划出验证候选。选中图经过缩略图目检，宽松框、疑似雪茄和预标注提示其他类别漏标的图先隔离。 |
| [Cigarettes](https://universe.roboflow.com/smoking-kypsu/cigarettes-e2gcr) | CC BY 4.0，页面显示 `cigarette` 单类。版本导出接口在无凭证条件下返回 401。 |
| [Cigarette Detection](https://universe.roboflow.com/ivisionbeta/cigarette-detection-5g76q) | CC BY 4.0，提供 `pen`、`cigarette_in_hand`、`cigarette_near_mouth` 等，需确认框范围；可作为笔类困难负样本来源。 |
| [Smoking Detect](https://universe.roboflow.com/smokingdataset/smoking-detect) | CC BY 4.0。只审核 `cigaretee` 的本体框，`smoke_hand_mouth` 等动作框不纳入。 |
| [Cigarette Smokers](https://universe.roboflow.com/smoking-pwchg/cigarette-smokers) | CC BY 4.0，类别是 `smoker`，现有标注无法用于香烟物体检测。 |

首次训练采用 COCO 子集与 CigDet 审核子集。COCO 源没有香烟标注；汇总元数据保留每个源提供的类别。审核其他稀疏标注来源时，可用 `collect prelabel --audit` 生成漏标候选，再人工检查图中五类物体。

```powershell
python -m perception.behavior_tracker.training.dataset coco datasets/behavior/raw/coco datasets/behavior/sources/coco --train-per-class 120 --val-per-class 30
python -m perception.behavior_tracker.training.dataset cigdet datasets/behavior/raw/cigdet datasets/behavior/sources/cigdet
python -m perception.behavior_tracker.training.dataset build perception/behavior_tracker/training/public_sources.yaml datasets/behavior/stage1-reviewed --stage 1
```

有 Roboflow 导出权限时，可在本机设置 `ROBOFLOW_API_KEY` 后运行 `dataset roboflow WORKSPACE/PROJECT VERSION OUT.zip`，或在 Universe 导出 YOLO ZIP。使用 `dataset unpack OUT.zip OUT_DIR` 解包，建立来源映射和审核表，再把来源加入 manifest。类别顺序固定为 `phone, cigarette, cup, bottle, food`。审核只将香烟本体或可见部分作为目标。审核确认没有五类物体的帧可保留空 TXT，录入拿笔、遥控器、摸脸等困难负样本。

`build` 校验图片、框和类别，过滤精确重复和 dHash 距离不超过 3 的近似图（包括镜像），重复发生在不同集合时优先保留 test、val。每次选择新输出路径即可从原始和审核数据重新生成。结果目录含 `data.yaml`、来源及统计 `dataset.json` 和逐图 `audit.jsonl`。COCO 逐图许可索引位于来源目录的 `source.json`。

## 自采、两阶段训练与导出

```powershell
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt -o weights/yolo26s.pt
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt -o weights/yolo26n-pose.pt
```

录像和抽帧可以在主环境运行。自动预标注、训练和导出使用训练环境。

```powershell
python -m perception.behavior_tracker.training.collect record videos/session-a.mp4 --camera 0 --seconds 25
python -m perception.behavior_tracker.training.collect extract videos/session-a.mp4 datasets/behavior/local --session session-a --group person-a --split train --every 0.6
python -m perception.behavior_tracker.training.collect prelabel datasets/behavior/local --weights weights/yolo26s.pt
python -m perception.behavior_tracker.training.models train --stage 1 --data datasets/behavior/stage1-reviewed/data.yaml --epochs 12 --batch 8 --device 0 --no-amp
python -m perception.behavior_tracker.training.models export weights/yolo26n-pose.pt weights/yolo26n-pose.onnx --receipt runs/behavior/pose-export.json
python -m perception.behavior_tracker.training.models export runs/behavior/stage1/weights/best.pt weights/behavior_yolo.onnx --receipt runs/behavior/detect-export.json
```

录制时保持摄像头固定，完整保留动作的开始、持续与恢复。单人覆盖七类中适用的动作与困难负样本；双人覆盖乘客单独做动作、两人同时动作、进出 ROI、递物、挥手、短时遮挡、手臂交织和反复遮脸。可用道具模拟抽烟，并在静止环境中模拟干扰。按人分组并隔离 train/val/test；若人数有限，将独立录制会话作为分组。检测标签核对所有人的物体，包括乘客，审核通过后在 `*.review.csv` 设置 `approved=1`。CSV 的 `priority` 可提高典型手持、小目标和部分遮挡样本的保留顺序，`group` 用于检查跨集合泄漏。

第二阶段的来源 manifest 复用公开源并加入 `kind: local` 的自采源，`review` 支持列出各会话 CSV。用 `dataset build MANIFEST OUT --stage 2 --public-per-local 2` 生成适配集。公开数据只从训练子集抽样，验证与测试使用自采独立分组。执行 `models train --stage 2 --data OUT/data.yaml --weights STAGE1_BEST.pt`，默认用较低学习率。可调整 `--epochs`、`--batch`、`--imgsz`、`--device`、`--lr`，并用 `--augmentation` 传增强配置 YAML。中断后用 `models train --resume RUN/weights/last.pt`。先使用 640，再对小目标试验 960 或局部二次检测。

ONNX 使用固定输入 `(1, 3, 640, 640)`、RGB FP32 除以 255、填充 114。实测 Ultralytics 8.4.229 导出的检测输出为 `(1, 1000, 6)`，姿态输出为 `(1, 1000, 57)`。每行前六列是 `xyxy, score, class_id`，姿态后接 17 组 `x, y, confidence`。候选总量由权重导出版本决定。运行时应用置信度过滤并逆变换到原图，YOLO26 的此导出路径自带端到端筛选。

## 评价与消融

- `training.models parity` 接收 detect/pose 的 PT 与 ONNX 路径及实图列表，比较类别、框 IoU、置信度、关键点置信度和原图坐标。
- `training.detection_eval WEIGHTS DATA.yaml --split val --output REPORT.json` 用同一套五类验证标注比较 COCO 基座、公开微调和自采适配模型。输出固定置信阈值下的 Precision、Recall，以及 101 点插值 AP。无真值的类别不进入 mAP 均值。
- 每段视频标注 `person_id,is_driver,label,start_sec,end_sec`，`is_driver` 使用 0 或 1，时间相对视频起点。负例视频保留只有表头的 CSV。可选驾驶员身份校验标注为 `frame_id,visible,x1,y1,x2,y2`。
- `python -m perception.behavior_tracker.evaluate MANIFEST.json` 按时间段匹配已有 Demo JSONL。清单是会话数组，每项含 `id`、`predictions`、`events` 和可选 `driver_frames`（身份校验 CSV）。输出逐类及总体 TP、FP、FN、Precision、Recall、F1、每小时误报、确认延迟、逐类可观测比例、乘客行为误报率、轨迹 ID 变化和经人工身份标注支持的误认次数。
- 直接测视频时在清单中用 `video` 替代 `predictions`，执行下面的批量命令。可选 `conditions` 按光照、距离、左右手、遮挡、乘客对照等条件分别出报告。部分标注的视频用 `scored_labels` 声明确认有人工覆盖的标签，未列出的项目不计入统计。不同机位可提供各会话的 `head_baseline`（正常正视时的 `[pitch, yaw]`，度）。各会话的 JSONL 和汇总报告写入新目录。
- 用 `--objects-only --no-temporal`、`--no-temporal`、默认配置对比物体检测、姿态几何和时序。目标检测基线将手机候选记为 `phone_use`。用 `--no-driver-filter` 对比固定锁定和按帧重选。用 `--interference intrusion|crossing|full` 对比侵入、线段接近、运动与时序。
- 当前开发工作区的本地回归测试放在 `tests/`，通过 `python -m unittest discover -s tests -p test_behavior_tracker.py -v` 运行，覆盖时间戳、遮挡、驾驶员离画期间乘客靠近、各类候选、交互、坐标和数据去重。

```powershell
python -m perception.behavior_tracker.evaluate videos/sessions.json --run-videos runs/behavior/acceptance --with-head
```

```json
[
  {
    "id": "session-a",
    "video": "session-a.mp4",
    "events": "session-a.csv",
    "driver_frames": "session-a-driver.csv",
    "conditions": ["dim", "passenger", "left_hand"],
    "scored_labels": ["head_down", "look_left", "look_right", "phone_call", "driver_interference"]
  }
]
```

首次公开训练使用 548 张训练图、129 张验证图和 13 张 CigDet 留出图。按相同 ONNX 推理和评价脚本，两个模型的验证结果如下。

| 模型 | 五类 mAP50 | 五类 mAP50–95 | 香烟 AP50 |
| --- | ---: | ---: | ---: |
| 官方 COCO 基座 | 0.473 | 0.301 | 0.000 |
| 公开数据首次微调 | 0.335 | 0.170 | 0.322 |

首次微调在 13 张香烟留出图上取得 AP50 0.834、AP50–95 0.396。当前留出图来自公开数据，室内验收效果需要用实际视频和行为标注测量。这次微调建立了香烟检测能力，其他目标的覆盖和标注仍需补充。独立 Demo 的 60 帧视频通过解码、跟踪、ONNX 推理及叠加输出测试。完整五类验证报告、PyTorch/ONNX 对照和训练日志保存在工作区 `runs/behavior/`。
