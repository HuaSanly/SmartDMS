# yf Decision 联调与复现

联调分支基于 `yf` 的 `5168a10`。在已有 `smart-dms` Python 3.10 环境运行，沿用 YuNet + SFace CPU 模型和原识别阈值。启动时通过 `--driver-review-out` 启用联调入口。

Mac 内置摄像头通过局域网接入 Windows 的独立入口、帧率对照与实测结果见 [Mac 摄像头联调报告](MAC_LAN_CAMERA.md)。

## 调用顺序与事件契约

| 顺序 | 输入和输出 | 实现 |
| --- | --- | --- |
| 1 | 视频帧 → 驾驶员身份、SQLite 个人档案和可信来源的基线。未识别或候选切换进入匿名会话 | `YfDriverSession.identify` |
| 2 | 公共感知帧、档案 → `risk_level`、`active_events`、`llm_summary`、`session_changed` | `yf` 的 `FatigueDetector` 与 `RiskDecision` |
| 3 | 当前主风险事件 → 补充 `archive_event_id` → 同步语音 | `YfDriverSession.prepare_event` → `yf` 的 `VoiceManager.sync_risk` |
| 4 | 事件变化、带 `event_id` 和 `playback_id` 的语音终态 → SQLite | `YfDriverSession.record_frame` |
| 5 | 过滤后的状态和归属已确认的历史 → DeepSeek 或本地答案；SQLite 行程统计 → 本地报告和可选 DeepSeek 摘要 | `YfDriverSession.answer` / `report` |

- 一级事件可落库，二级提醒由 `VoiceManager` 根据 Decision 给出的 `voice_id` 和优先级调度。一次连续疲劳过程的一级、二级共用事件 ID，各级只写一次检测记录。事件类型沿用 Decision 的胜出类型，疲劳等级升级使用统一的 `fatigue` 归档类型，原类型保存在记忆记录中。
- 风险级别为有效的 `0`、身份或数据流切换、主风险类型变化或行程结束时结案。缺测或 Decision 恢复期内空事件列表保留已有事件。用 `playback_id` 去重语音回执，同一事件可以有多个真实播报。
- `risk_audit.sqlite3` 保存风险事件及语音回执，`trip.sqlite3` 保存按身份及数据来源隔离的会话和记忆。每次联调使用新的输出目录。固定身份库可复用独立的驾驶记忆库。传入 `--identity-db` 可复用已有注册档案。问答在本次回放结束前读取会话快照，报告在关闭会话后生成。实时语音问答见下方联调记录，跨行程提醒查询见下方记录。
- DeepSeek 问答和摘要分别授权，仅发送按用途构造的固定类别。联调中的真实录像使用本地问答。程序记录播放结果和上报时间，驾驶员是否实际听到及其响应需要独立验证。

## 事件依据与追问

本地报告的事件编号按开始时间排列。JSON 中的 `decision_basis` 记录达到最高等级时命中的规则，包含可用的观测时长和门槛。事件结案时间包含恢复观察期，不能用来推算行为持续时间。旧记录缺少这些字段时，问答只使用已保存的依据。

使用 `--review-chat` 在报告生成后进入终端复盘。可以先问“第二条为什么这么判”，再问“为什么是2级”。复盘只查本人事件，换驾后清除追问上下文。

实时语音中，`--live-dialogue --cloud-intent --qa-driver-id <ID>` 可单独确认是否将本地无法匹配的完整问句发送给 DeepSeek 分类。分类结果只用于选择本地查询，默认关闭。语音识别、普通问答与报告摘要的授权均独立。

## 复现

PowerShell 在仓库根目录执行，使用已有 `smart-dms` 环境：

```powershell
python -m unittest discover -s tests -p test_yf_driver_integration.py
python -m unittest discover -s tests -p test_risk.py
```

以下命令使用已授权的注册照片和独立录像。YuNet/SFace 使用此前验证的 OpenCV Zoo 权重，文件名与 SHA-256 可查 [identity/model.py](../identity/model.py)。`--head-model` 指向团队已验证的 MediaPipe 权重。缺少团队视线和行为模型时可使用 `--cpu-review`，保留真实头部及眼嘴几何观测。输出目录需为新路径。

```powershell
python main.py --driver-review-out tests/results/yf_driver_video `
  --video 'C:/path/replay.mp4' --register 'C:/path/enrollment.jpg' `
  --head-model 'C:/path/face_landmarker.task' --models 'C:/path/opencv-models' `
  --cpu-review --ask '我现在的状态怎么样？'
```

## 本地资源补齐与风险抢占复测

2026-12-27，Windows 11，smart-dms Python 3.10，CPU。沿用已验证的 YuNet、SFace 和授权注册照。测试在独立 `interaction` 工作树内完成。权重、语音库、素材、数据库和回放结果均保留在本地。

### 本地资源

- 复用已有 `face_landmarker.task`。按 [行为模块说明](../perception/behavior_tracker/README.md) 下载官方 `hand_landmarker.task`，SHA-256 与仓库记录一致。
- 从 [团队 weights-v1](https://github.com/HuaSanly/SmartDMS/releases/tag/weights-v1) 下载 `l2cs_gaze360.onnx`、`yolo26n-pose.onnx` 和 `behavior_yolo.onnx`。视线输出为两组 90 维有限值，姿态输出为 1×1000×57，五类检测输出为 1×300×6。五类权重校验值与 main 一致。下载中断后通过同一来源重试成功。
- 默认配置使用 `behavior_coco.onnx`。按 [仓库启动说明](../README.md) 从官方 YOLO26s 权重导出，用隔离目录中的 Ultralytics 8.4.0 和本机已有 PyTorch 2.0.1 在 CPU 上完成。训练依赖清单推荐 PyTorch 2.10，此次仅验证导出与部署。输出为 1×300×6，80 类元数据完整。导出记录在 `tests/results/coco-export.json`。
- 使用本机 Windows SAPI 生成默认库 32 条提醒。逐条通过库内校验和 WAV 校验，24 kHz、单声道、16 位，时长 2.885 至 5.809 秒。A05 为 3.284 秒。

| 权重 | 本机 SHA-256 |
| --- | --- |
| face_landmarker.task | 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff |
| hand_landmarker.task | fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 |
| l2cs_gaze360.onnx | 84b12d3b1698f26c8b6e670b8683799dc1f4b82797e0dfc2cfa8ca6e12589e37 |
| yolo26n-pose.onnx | fb202e5e15565898ab7a6ea9172a97fe926cbf69e91d76b226d14b5a8e9532c4 |
| behavior_yolo.onnx | 187b6460e6502582067773bc9e91babc7e03b929c0b672c1fa03135f51c7e570 |
| behavior_coco.onnx | 9c589870001fc63718b224947c1d0a4e52dba28bf0d0f7726de28769cf28c737 |

### 风险抢占

`--default-library` 通过实际 VoiceManager 读取默认库 A05，以 Pygame 播放。受控身份和眼部输入先睁眼后持续闭眼，真实 Decision 升至二级，触发 A05。普通回答原长 5.245 秒，已播放约 0.873 秒时触发。相对首个二级风险输入帧开始处理的时间，播放器在 0.651 ms 返回取消，3.089 ms 开始调用 A05 播放，3264.836 ms 返回完成。旧排队回答没有播放，风险期间的新回答被拒绝。风险恢复后结案，SQLite 有 1 个事件和 1 条关联的 `played` 回执，0 次失败。这里测量的是程序端时序，未测扬声器声学延迟。

在仓库根目录运行，采用下方语音回归的 Python 环境。首次建库仅在默认库缺失时执行。

```powershell
@'
from interaction import VoiceManager
from utils import load_params
from interaction.library import default_texts, validate_wav
manager = VoiceManager(load_params()["interaction"])
try:
    if not manager.library.list_voice_libraries():
        manager.create_default_library().result(timeout=150)
    lengths = [validate_wav(manager.library.resolve_clip(code, preview="default")[-1]) for code in default_texts()]
    print(len(lengths), min(lengths), max(lengths))
finally:
    manager.close()
'@ | python -
python -m tests.test_yf_voice_preemption --out "tests/results/library_$([guid]::NewGuid().ToString('N'))" --default-library
```

### 录像回放与回归

在本地同一段 6.367 秒的授权录像上分别使用默认 COCO 和团队五类模型。两次均使用 CPU，未传 `--cpu-review`。首次五类试跑时视线模型尚未就绪，补齐后重跑。以下为完整配置结果。

| 指标 | 默认 COCO | 团队五类 |
| --- | ---: | ---: |
| 处理帧数 | 192 | 192 |
| 有效视线帧 | 131 | 131 |
| 行为模块返回帧 | 192 | 192 |
| 匹配并加载档案 / 相似度不足 | 149 / 43 | 149 / 43 |
| 风险未知 / 0 级 / 1 级 / 2 级 | 2 / 103 / 87 / 0 | 2 / 103 / 87 / 0 |
| 一级分心事件记录 / 播放回执 | 4 / 0 | 4 / 0 |

头部、手部、视线、物体、姿态模块均初始化。有效眼部观测峰值 4.667 秒，低于疲劳判定的 5 秒门槛。Decision 在 190 帧使用行为证据。4 条记录中，3 条以 `identity_or_stream_changed` 结案，1 条在行程结束时结案，不能直接据此认定 4 次独立分心。两次本地问答均返回一级预警和 EAR 0.348。一级预警不触发二级语音提醒。录像未验证真人风险抢占，未启用麦克风、摄像头或 DeepSeek。退出时出现 MediaPipe Clearcut 发送失败日志，程序仍正常退出并生成报告。

默认模型回放使用下方复现命令，省略 `--cpu-review`，使用新的输出目录。在本机 ONNX Runtime 仅提供 CPU 推理。对照组通过进程内配置将 `behavior_tracker.detect_path` 指向 `weights/behavior_yolo.onnx`。本地结果分别见 `tests/results/video_coco_01/trip_report.md` 与 `tests/results/video_assets_02/trip_report.md`。两次测试均使用估算内参。当前分支按下方语音回归命令执行全量测试，**151 项通过，0 失败，0 跳过**。

## 最新 main 合并预演与双路径启动

2026-12-27 在 Windows 11 的 smart-dms Python 3.10 环境测试。本地 `interaction` 为 `8577b04`，远端 `main` 为 `d8b90a1`。使用 Git 2.56 预演，分支未合并。复现时先核对远端版本。

```powershell
git ls-remote origin refs/heads/main
git fetch --no-tags --no-write-fetch-head --refmap= origin refs/heads/main
git merge-tree --write-tree --messages d8b90a1 8577b04
```

预演退出码 1，唯一冲突文件为 `interaction/voice_manager.py`。在 `play_llm_voice` 和 `play_llm_text` 中，双方都保留显式请求 ID，缺省时生成 UUID。临时副本采用 main 的 `key = _reply_key(request_id)`，保留联调分支的 `event_id`、`playback_id` 及回执逻辑。公共管线和语音测试自动合并。正式合并仍需处理这两处冲突。

将预演输出的树 `9064cfa3` 用 `git archive` 导出至独立目录，按上述方式解决两处冲突。首次回归因临时目录缺少唤醒样本跳过 1 项。补齐本地 `weights/asr` 和 `weights/kws` 后，按下方语音回归命令重跑，**154 项通过，0 失败，0 跳过**。

### 启动验证

在原分支和临时副本分别执行两条路径。每次均开启 OpenCV 调试界面，使用同一段授权录像（1280×720、30 fps）、估算内参和 CPU。两组结果一致，行程 Markdown 逐字相同。

| 路径 | 退出码 | 帧数 | 驾驶员会话与档案 | 问答及报告 |
| --- | --- | --- | --- | --- |
| 默认入口 | 0 | 192 | 未启用个性化会话，0 帧加载档案 | 无个性化报告 |
| 个性化入口 | 0 | 192 | 149 帧匹配并加载 D-01，43 帧相似度不足 | 本地回答风险未知、当前 EAR 0.348，生成 SQLite 和行程报告 |

四次运行均到达录像末尾并释放视频源。每帧均有头部与眼部模块返回值，Decision 和 VoiceManager 均已初始化。摄像头 0 无法打开，默认启动复测仅在进程内指定录像和头部权重。个性化入口使用 `--cpu-review`。默认路径因缺少视线与行为权重自动降级，保留眼部开合计算。两条路径均未开启麦克风或云端请求。

本地语音库为空。全程 192 帧风险未知，峰值有效眼部观测 4.667 秒，低于疲劳判定的 5 秒门槛。事件与播报均为 0，无法据此判断驾驶安全或验证实际提醒。新环境需先按 [语音库说明](README.md) 准备本地音频。多人同框、真实摄像头及完整行为模型另需验证。

### 复现启动

在待测试版本根目录执行。将四个路径替换为本地授权材料与已验证模型。默认入口使用临时加载函数替换输入路径，并在真实 `process_frame` 返回后计数。个性化入口使用同一计数方式及正式命令行参数。两次均不改仓库配置。

```powershell
$env:SMOKE_VIDEO = 'C:/path/replay.mp4'
$env:SMOKE_HEAD = 'C:/path/face_landmarker.task'
$env:SMOKE_PHOTO = 'C:/path/enrollment.jpg'
$env:SMOKE_MODELS = 'C:/path/opencv-models'
$target = "tests/results/smoke_$([guid]::NewGuid().ToString('N'))"
$script = @'
import os, sys, json, runpy
from collections import Counter
from pathlib import Path
import utils.config, pipeline
original = utils.config.load_params
def local_params(path=None):
    config = original(path)
    config["camera"].update(source=os.environ["SMOKE_VIDEO"], video_loop=False)
    config["head_tracker"]["model_path"] = os.environ["SMOKE_HEAD"]
    return config
utils.load_params = local_params
process = pipeline.SmartDMSPipeline.process_frame
stats = Counter()
def count(self, *args, **kwargs):
    state = process(self, *args, **kwargs)
    stats["frames"] += 1
    for key in ("head", "eye_gaze", "profile"):
        stats[key] += bool(state.get(key))
    for key in ("driver_session","interaction","decision","driver_dialogue"):
        stats[key] += getattr(self,key) is not None
    stats["risk_"+str(state.get("risk_level"))] += 1
    return state
pipeline.SmartDMSPipeline.process_frame = count
sys.argv[0] = "main.py"
try:
    runpy.run_path("main.py", run_name="__main__")
finally:
    print("SMOKE", json.dumps(stats))
'@
$script | python - --show-ui
$script | python - --show-ui --driver-review-out $target --video $env:SMOKE_VIDEO `
  --register $env:SMOKE_PHOTO --head-model $env:SMOKE_HEAD --models $env:SMOKE_MODELS `
  --cpu-review --ask "我现在的状态怎么样？"
```

## 语音回归修复

本次全量回归 **151 项通过，0 失败，0 跳过**。其中语音套件 23 项全部通过。下方各阶段统计保留当时的结果。

- 队列优先级和合成超时测试曾因默认请求 ID 冲突失败。本机连续读取 10000 次 `monotonic_ns()` 只得到一个值。音频与文本提交现用 UUID 生成默认 ID。两项回归固定时钟读数，验证驾驶问答先于普通聊天播放，且过期回答被跳过。显式请求 ID 的去重及原超时期限仍有效。
- 原生中文语音测试曾缺少 `pythoncom`。本次将 `pywin32 312` 安装到独立测试目录，实测用 Windows SAPI 合成 A05 并通过 WAV 校验。该项验证合成结果，扬声器听感另行验收。

在已有 smart-dms Python 3.10 环境及本页语音模型和依赖就绪后，可在仓库根目录执行以下命令。仅在本机独立安装时需要设置这些路径。已将依赖装入 Python 环境的成员可直接运行测试。

```powershell
python -m pip install --target tests/results/pywin32_local pywin32==312
$runtime = (Resolve-Path tests/results/pywin32_local).Path
$env:PYTHONPATH = "$runtime;$runtime/win32;$runtime/win32/lib;$runtime/pywin32_system32;$((Resolve-Path tests/results/voice_runtime).Path);$((Resolve-Path tests/results/voice_core).Path)"
python -m unittest tests.test_voice -v
python -c "from personalization.driver_dialogue import prepare_speech_runtime; import unittest; prepare_speech_runtime(); unittest.main(module=None)" discover -s tests -p "test_*.py"
```

## 跨行程驾驶记忆

在不同运行中使用同一份 `--identity-db` 和新的 `--driver-review-out`。默认记忆文件位于身份库旁，文件名为原文件名加 `.memory.sqlite3`。可通过 `--memory-db` 指定同一份独立记忆库。临时 `--register` 每次独立建库。共用记忆库绑定原身份库路径，避免不同注册库中相同编号混用。

`memory_trips` 记录行程顺序及完成状态，`memory_sessions.trip_id` 将换驾片段关联至行程。历史查询按驾驶员和来源取上一趟已结束行程的最后一条实际播报回执。即使新录像时钟从零开始，也能查到上一趟较晚的提醒。上一趟只有检测记录时，回答没有已播出的提醒。无依据时明确说明，匿名和未结束行程不提供历史。旧库保留原记录，缺少行程边界的记录不自动归入新行程。

```powershell
python -m unittest tests.test_yf_trip_memory -v
python -m tests.test_yf_trip_memory tests/results/yf_cross_trip_demo
```

演示使用新输出目录。两个独立 Python 进程先后打开相同的身份库和记忆库。第一程用真实 Decision 与 VoiceManager 配合受控感知和播放器生成 A05、B01 回执，第二程经受控唤醒、识别、语音桥和播放器询问「我上次开车为什么被提醒？」。首程最后事件发生在 14.9 秒，新程首问在 6.5 秒。

| 第二程状态 | 验证结果 |
| --- | --- |
| A | 疲劳提醒，依据为持续闭眼 |
| 匿名 | 当前尚未确认驾驶员身份 |
| B | 使用手机提醒，未读取 A 的记录 |
| B 单独重新授权 | 模拟 HTTP 只收到意图、类别、上次行程、依据四项 |
| B 模拟断网 | 本地回答与授权前一致 |
| 切回 A | 恢复 A 的记录，无新增网络请求 |

首程曾授权 A，第二程默认零请求。第二程本地报告为 0 起事件，摘要预览为 0 次提醒。三个新增测试均通过，覆盖重启、未结束行程和旧库兼容。全量 151 项中 148 通过，3 项既有语音失败详见云端授权章节。此次只验证合成驾驶员、受控语音输入与模拟 HTTP，真人跨行程语音与真实云端请求仍待验收。

## 实时驾驶员语音问答

`SmartDMSPipeline.start_driver_dialogue()` 在已注入 `YfDriverSession` 的管线上显式绑定 `DriverDialogueBridge`，复用现有唤醒、流式 ASR、VoiceManager 合成及播放。默认入口保持原有行为。只有明确启用 `--live-dialogue` 且出现已确认驾驶员，才启动监听。已有外部桥时拒绝覆盖。每轮冻结身份、会话、观测和近期帧，SQLite 查询和可选网络调用在后台执行。换人、风险状态变化、撤销授权及退出使过期结果失效。二级提醒沿用原来的本地优先级。

五项档案查询在本机回答。普通语气可采用已保存的语音偏好。实时云端问答需同时指定 `--cloud-qa --qa-driver-id <ID>`，停车时确认一次，只对首位匹配的指定驾驶员生效。风险未知时仅使用本地问答。报告仍单独授权。退出或换驾后需重新授权，真实车机停车信号尚未接入。

### 复现

```powershell
python -m unittest tests.test_yf_live_dialogue -v
python -m tests.yf_live_dialogue_demo --out tests/results/mic_check --microphone 20 --seconds 60
```

上述麦克风演示使用合成司机和真实本地唤醒、识别及 TTS。换成当前设备的编号，使用新目录。等待 READY 后说「你好小安」，停半秒再问「我的个人基线是多少」。预期测试档案 A 的 EAR 为 0.218。启动公共管线时，在本页回放命令中加入 `--live-dialogue --dialogue-mic 20`。省略视频时使用相机配置。短录像会在回放结束时关闭语音，独立麦克风演示无需摄像头。

Windows 需按[语音对话要求](dialogue/README.md)配置模型与依赖，包含 `sherpa-onnx-core==2.0.4`。本机用单独目录安装 Python 包，通过进程内 PYTHONPATH 加载。启动前从该包加载原生 ONNX Runtime，解决系统 DLL 的 API 17 与 Sherpa 需要的 API 28 冲突。识别模型来自[官方权重说明](../weights/README.md)和[模型作者发布页](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23)，编码器已核对 SHA-256。运行环境、权重、录音和转写均未随提交发布。

### 验收结果

- 5 项实时联调测试通过。合成身份特征、受控语音输入与播放器、真实 SQLite 和 Decision。A 的 EAR 为 0.218，B 为 0.327。换驾后 B 读取不到 A 的疲劳历史。受控闭眼触发二级风险，原回答停止，A05 进入播放，系统暂停监听。模拟 HTTP 验证授权后仅发送限定字段，换人后丢弃迟到的回答。
- 队友的真实模型录音样本回归通过。真人测试首轮默认 USB 输入未唤醒，后续使用同一 USB 麦克风的 WASAPI 入口，能完成播报，但前三次未命中目标档案问答。经授权临时核对转写，发现「基线」被识别为近音词。补充限定问句匹配后，真人复测命中 0.218 并完成播报，随后恢复监听。测试未保存录音或转写。
- 全量 148 项，145 通过，3 项原有语音失败。具体失败项见云端数据授权章节。当前真人测试使用合成驾驶员档案和合成感知，未调用真实 DeepSeek。真人驾驶中换人和风险抢占、真实车机授权及完整车内环境下的识别率仍待验证。

## 云端数据授权与出站验证

本地是默认路径。`--deepseek` 仅启用客户端。普通问答和报告分别使用 `--cloud-qa` 与 `--cloud-report`。交互式终端输入 YES 才确认对应操作，非交互执行、拒绝或没有密钥时使用本地结果。默认录像入口在回放结束后询问，实时语音入口见上一节。车机授权界面仍需接入。

| 入口 | 本机条件 | 可发送的业务字段 |
| --- | --- | --- |
| 普通问答 | `authorize_questions(user_id)` 绑定当前已验证驾驶员和会话。仅在风险为 0 时使用。风险未知或升高暂停，换驾、失去确认、撤回、结束或流重置使授权失效 | `intent`、`category`、`period`、`evidence`。只取最近的一项匹配事件。依据不足时保留未知 |
| 行程摘要 | 先执行 `close()` 与 `report()`，然后由最后确认的驾驶员调用 `preview_report(user_id)`。风险为 0 且存在本人已结束片段时才提供预览。确认一份预览后调用 `share_report(preview)`，预览只使用一次 | `duration`、`reminders`、`category`、`coverage`。按本人会话汇总，排除匿名和其他司机。提醒数按播放完成回执计 |

`revoke_cloud()` 可撤销问答授权和待确认的报告。请求前及返回时重新检查状态，过期回答返回空文本和 `discarded`。完整行程报告保留在本地，云端摘要只覆盖已确认的本人片段。驾驶员身份、问题原文、录音、图像、特征、档案、精确数值、事件时间线和情绪标签留在本地。审计日志记录策略版本、用途和结果。DeepSeek 仅在两种表述顺序中选择 A 或 B，正文由本机填入核实过的事实，异常输出回退到本地。普通回答继续使用本地语气选择。

### 模拟 HTTP 验收

```powershell
python -m unittest tests.test_yf_cloud_policy -v
python -m unittest discover -s tests -p "test_*.py"
```

本轮使用合成输入、真实 SQLite 和 `httpx.MockTransport`，无外网 API 请求。以下为截获的两类请求中 `messages[1].content` 解析后的字段。

```json
{"intent":"解释最近提醒","category":"注意力","period":"最近一分钟","evidence":"依据不足"}
{"duration":"不足10分钟","reminders":"1至2次","category":"使用手机","coverage":"部分观测缺失"}
```

- 12 项隐私测试通过。默认零请求，单次问答授权可连续使用。合成姓名、车牌、地址、特征、个人基线、语音偏好及标识符未出现在测试请求和审计日志里。
- A → 匿名 → B 场景中，本地报告共 3 起事件，B 的预览只统计本人片段。重复确认、过期预览和取消均不会再次发送。换驾、风险上升或撤回后的迟到回复被丢弃。断网、超时、非法回复仍保留本地结果。
- 相关回归 120 项通过、1 项跳过。全量 143 项中 139 项通过、1 项跳过、3 项语音失败。失败项为 `test_serial_priority_and_nonblocking_submit`、`test_native_windows_chinese_speech` 和 `test_synthesis_and_waiting_share_one_expiration_time`，此前在 yf 基线复现。跳过的是缺少模型样本或 sherpa-onnx 的实时对话测试。
- 本次验证覆盖回放和会话服务。车机停车状态、真实语音桥授权、设备加密、密钥轮换以及历史数据删除策略仍需独立验收。下方的真实 DeepSeek 测试属于旧版历史记录。

可选真实 DeepSeek 烟雾测试只使用合成输入。先在本机配置 `DEEPSEEK_API_KEY`，再运行下列命令。该脚本显式模拟两次独立授权，发起问答和报告摘要请求。

```powershell
python -m tests.yf_driver_cloud_smoke --out tests/results/yf_driver_cloud
```

## 本机验证结果

| 验证 | 结果 |
| --- | --- |
| 3 个新增回归测试 | 通过。涵盖一级静默、升级复用事件 ID、缺测保持、恢复结束、SQLite 回执去重、身份切换隔离和 DeepSeek 超时本地降级。播放测试使用受控播放器 |
| 团队回归 | Risk 17 通过，Fatigue 22 通过，Fatigue Scenarios 13 通过，Gaze/Behavior 21 通过，Dialogue 15 通过、1 跳过 |
| 团队 Voice 回归 | 20 通过、3 失败。队列优先级和合成/等待共用过期时间两项失败，在干净的 `5168a10` 上复现。第三项 Windows 中文原生播报因现有环境缺少 pywin32，在同一基线复现 |
| 独立本地样本 | 192 帧，149 帧匹配并加载档案，43 帧低于阈值。单人录像的逐帧结果。眼部有效观测累计峰值 4.667 秒，低于 5 秒门槛，行为模型本轮关闭。192 帧风险均为 `unknown`，无事件和播报记录。生成了 SQLite、本地问答及行程报告 |
| 真实 DeepSeek，合成输入 | 问答与行程摘要均返回。使用真实 Decision 生成一次一级历史疲劳事件和真实 SQLite 记录。真人录像、照片与特征未参与云端测试 |

## 驾驶员档案保存与切换

五项设置在本地身份 SQLite 的 `identity_profiles.profile_json` 下按 `user_id` 保存。已有档案缺少的新字段按空值加载。单项编辑在事务中合并到原档案，保留其余参数及人脸模板。身份确认后才把档案给公共管线。EAR 和眨眼率只在标定来源与数据流一致时进入个性化基线，语音偏好、座椅前后位置和空调设定用于本地读取与展示。座椅单位为百分比，空调目标温度单位为摄氏度。示例不连接真实车机。

```powershell
python -m unittest tests.test_yf_driver_profiles
python -m tests.yf_driver_profile_demo --out tests/results/yf_driver_profiles
python -m identity --db tests/results/yf_driver_profiles/drivers.sqlite3 profile-show --user-id test-B
python -m identity --db tests/results/yf_driver_profiles/drivers.sqlite3 profile-set --user-id test-B --ear-base 0.327 --blink-rate-base 22 --calibration-source synthetic --voice-style warm --seat-position-pct 68 --cabin-temperature-c 25
```

测试使用独立的合成注册和探测特征，实际执行 IdentityService 匹配，并在公共管线中从重开的 SQLite 读取档案。A 加载 EAR 0.218、14 次/分钟、`calm`、35%、22.5°C；B 加载 EAR 0.327、22 次/分钟、`warm`、68%、25°C。候选未确认及未知样本均为匿名，切回 A 后加载其原有设置。相同的合成 EAR 0.18 经原有 EyeState，在 A 的档案下判为睁眼，在 B 的档案下判为闭眼。该结果只验证个人基线确实参与阈值计算，真人眼型泛化仍待验证。

在独立数据库副本中用 CLI 把 B 的空调设定改成 23.5°C，退出后重新查看确认已保存，其他项目保留。相关回归共 73 项通过、1 项跳过。Demo 产生 `DRIVER_PROFILE_DEMO.md`、JSON 和本地 SQLite。数据库与合成模板只用于演示，普通回答已可采用语音偏好，座椅和空调的车机执行仍待后续集成。

## 情绪适配问答

`YfDriverSession.answer(question, emotion=None, upstream=None)` 接受可选的上层情绪标签。回放命令可在原有 `--ask` 后加 `--emotion anxious`，或直接在问题里写「我有点紧张，你为什么提醒我？」。`--emotion` 作用于本次命令的所有问题。省略时只匹配问题中的明确第一人称情绪自述，无可用信号时使用普通语气。

| 上层标签 | 中文自述示例 | 回复语气 |
| --- | --- | --- |
| `neutral` | 无可用自述 | 普通 |
| `anxious` | 我有点紧张 | 平缓解释 |
| `frustrated` | 我有点烦躁 | 直接、平和 |
| `sad` | 我感到难过 | 温和支持 |
| `happy` | 我很开心 | 友好 |

情绪只调整问答措辞。活跃的一级或二级风险保留原有本地回答路径和普通语气，Decision、风险播报与行程报告的事实口径继续沿用现有实现。问答 JSON 返回 `tone` 供上层接入，语气由本机应用，超时或请求失败时保留相同语气的本地回答。当前支持文本自述和上层枚举。离线情绪播报见下一节，语音情绪检测仍待开发。

```powershell
python -m unittest tests.test_yf_answer_tone
python -m tests.yf_driver_cloud_smoke --out tests/results/yf_emotional_answer --emotion anxious
```

本机通过 28 项相关回归。其中 6 项新增问答测试覆盖四种情绪、自然语言自述、未知情绪、DeepSeek 请求和本地回退，以及活跃风险的回答隔离。本地真人录像回放同时生成普通和安抚语气的答案，两条都保留「上游风险状态为未知。当前 EAR 为 0.348」。另用合成驾驶数据调用真实 DeepSeek，成功生成安抚语气的历史问答与行程摘要；真人回放只在本机处理。

## 普通回答的离线情绪播报

四种情绪共用一个中文音色和同一句回答，通过语速、音高、响度和句间停顿形成差异。紧张对应安抚，烦躁对应平和，难过对应温和，开心对应轻快。使用 Windows System.Speech，所选 PowerShell 需能执行仓库里的本地脚本。本机使用现有 PowerShell 7 和 Microsoft Huihui Desktop，无需云服务或更改执行策略。[Microsoft System.Speech 文档](https://learn.microsoft.com/en-us/dotnet/api/system.speech.synthesis.speechsynthesizer?view=netframework-4.6)

| 自述情绪 | 回复语气 | 同句样音时长 | 估计基频中位数 |
| --- | --- | ---: | ---: |
| 紧张 | 安抚，略慢，有停顿 | 6.72 秒 | 195 Hz |
| 烦躁 | 平和，较直接 | 5.18 秒 | 180 Hz |
| 难过 | 温和，声音较轻，停顿较长 | 7.69 秒 | 178 Hz |
| 开心 | 轻快，语速和音高较高 | 4.20 秒 | 218 Hz |

听感对照使用固定句「我找到这次驾驶记录了。我们一起看看。」。合成的四段均为 24 kHz、16 位、单声道 PCM WAV。基频是本机样音中有声帧的估计值，用来说明音频差异。真人听感偏好仍待评估。

### 复现

```powershell
python -m tests.yf_reply_speech_demo --out tests/results/yf_reply_tone_demo --voice 'Microsoft Huihui Desktop'
python -m unittest tests.test_yf_reply_speech tests.test_dialogue
```

合集 `smartdms_reply_tone_demo.wav` 在每段前播报标签，并包含四段独立样音和 `demo_timeline.json`。在本页录像命令末尾加 `--export-answer-wav`，可以把已有 `--ask` 的实际回答导出为 `answer_01.wav` 等文件。已用本地录像和「我有点紧张，我现在状态怎么样？」验证安抚语气的问答音频导出。

外接 `LLMBridge` 可在普通对话的 `Reply` 中传递 `tone`，值沿用问答结果的 `reassuring`、`calm`、`supportive`、`warm`。普通回答仍进原有播放队列，带语气的回答也通过了风险抢占测试。本轮 48 项相关测试通过，1 项跳过。缺少语气或本地情绪合成不可用时沿用普通合成。风险提醒仍使用 Decision 给出的音频编号和原语音库。

## 风险提醒抢占验证

| 场景 | 本机结果 |
| --- | --- |
| 公共管线 + 真实疲劳检测和 Decision + 受控播放器 | 合成眼部输入从睁眼切换到持续闭眼。真实 Decision 升至二级并选中 `A05`。正在播报的回答被取消，旧的排队回答被丢弃，风险期间新回答被拒绝。风险恢复后正常结案，同一事件 ID 只记录一条 `A05` 完成回执 |
| 同一合成输入 + 真实 Pygame 音频设备 | 用 Windows 离线中文语音播固定回答和 `A05`（「请睁开眼睛，看前方！」）。真实音频后端完成一次 `A05` 播放，SQLite 记录一次成功、零次失败 |
| Windows 系统混音核对 | 对 4.60 秒系统混音做本地波形匹配。普通回答开头片段的相关系数约 0.94–0.98，至少四段 `A05` 约 0.96–0.98；普通回答 1.10～1.65 秒的后续片段最高约 0.16。确认音频输出中出现了回答开头和随后播出的提醒，后续片段未匹配 |
| 回归范围 | 本轮 22 项相关测试通过，包括 17 项 Risk、3 项既有联调、1 项队友的 VoiceManager 抢占测试和 1 项新增公共管线抢占测试 |

真实音频设备的一次运行中，从开始处理首次进入二级风险的输入帧到播放器返回取消为 0.819 ms，到调用 `A05` 播放为 0.872 ms。数值为程序端计时。系统混音用于验证实际输出内容。这次没有使用麦克风、真人驾驶或真实 DeepSeek 回答，也未验证物理扬声器现场收听效果。

在仓库根目录运行受控测试：

```powershell
python -m unittest tests.test_yf_voice_preemption
python -m tests.test_yf_voice_preemption --out tests/results/yf_voice_preemption_controlled
```

检查真实音频后端时，准备两个不同的本地 WAV。回答应长于一秒，提醒用与 [默认提示](default_texts.json) 中 `A05` 一致的文本。指定新的输出目录。输出包括 SQLite、行程报告和 `playback_timeline.json`。

```powershell
python -m tests.test_yf_voice_preemption --out tests/results/yf_voice_preemption_device --reply-wav 'C:/path/reply.wav' --reminder-wav 'C:/path/a05.wav'
```

真实多视角、未知司机、真实换人、真人录像中的真实风险触发及物理扬声器现场收听仍待验证。回放中使用估算相机内参。本次仅为独立联调分支的回归，合并前需让团队确认公共入口及 VoiceManager 事件关联字段。
