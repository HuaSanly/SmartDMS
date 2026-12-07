# Smart-DMS 开发与代码融合规范

本规范用于统一团队开发方式，降低模块联调与合并进 `main` 分支的成本。所有准备合入主分支的代码均需满足以下约定。

---

## 1. 环境与依赖规范

1. **统一 Python 3.10 基线**：主系统统一使用 Conda `smart-dms`（Python 3.10）运行，基础依赖见 [requirements.txt](requirements.txt)。
   - 请勿随意升级核心公共库的主版本（尤其是 `opencv-python==4.11.0.86`、`opencv-contrib-python==4.11.0.86` 与 `numpy>=1.26.4,<2`），避免破坏 MediaPipe 与其他模块的 ABI 兼容。
2. **允许扩展推理框架**：不限制推理阶段仅使用 ONNX Runtime。各模块可按需在主环境中扩展安装 `torch`、`torchvision`、`ultralytics` 等依赖（参考 [requirements-train.txt](requirements-train.txt)）。
   - 若模块引入了 `requirements.txt` 之外的新依赖，必须在对应模块的 `README.md` 中写明安装命令、版本范围及硬件要求。
3. **设备自动回退**：使用 GPU（CUDA / Apple MPS）加速的模块，默认应按 `cuda -> mps -> cpu`（或配置指定）自动回退，**禁止在无独显机器上直接报错退出**，确保所有成员都能在本地联调。

---

## 2. 目录结构与导入规范

1. **职责边界**：
   - `configs/`、`camera/`、`utils/`、`pipeline.py`、`main.py` 为公共文件，修改前请在群内同步。
   - 各成员尽量将改动收敛在自己负责的模块目录内（参考 `perception/head_tracker/` 的结构）。
2. **模块内部组织**：
   - 建议在模块根目录通过 `__init__.py` 导出主类与公共符号（定义 `__all__`）。
   - 包含训练与推理的模块，建议划分为 `training/`（数据、训练、导出）与 `inference/`（预处理、推理、后处理）。
   - 不要在子模块目录下新增与根目录重复的 `.gitignore`。
3. **导入规范**：
   - 模块内部统一使用**相对导入**（如 `from .detector import ...`），跨模块从仓库根目录导入（如 `from utils import get_logger, resolve_path`）。
   - **禁止**写依赖 `cd 子目录` 才能运行的扁平导入（如在 `perception/eye_tracker/` 内写 `from gaze_tracking import ...`）。

---

## 3. 配置、权重与日志规范

1. **配置驱动**：所有可调参数（开关、模型路径、阈值、抽帧步长等）统一写在 [configs/params.yaml](configs/params.yaml) 对应模块节点下，模块初始化接收 `config: Mapping[str, Any] | None = None` 并为缺省项提供合理默认值。
2. **权重统一管理**：
   - 所有推理权重统一存放在根目录 `weights/` 下，通过 `utils.resolve_path(cfg["model_path"])` 解析路径，**禁止硬编码绝对路径或散落在模块目录内**。
   - 权重文件严禁提交至 Git（根目录 [.gitignore](.gitignore) 已忽略 `.onnx` / `.pt` / `.pth` / `.pkl` / `.task` / `.ckpt` / `.weights`）。
   - 新增或更新权重时，同步更新 [weights/README.md](weights/README.md)（写明相对路径与获取方式）及 [configs/params.yaml](configs/params.yaml)。
   - 权重文件缺失时抛出明确的 `FileNotFoundError`，便于 `pipeline.py` 优雅降级而不阻塞其他模块运行。
3. **统一日志**：使用 `from utils import get_logger; logger = get_logger(__name__)` 输出日志，避免在主流程中散落大量 `print()`。

---

## 4. 模块接口与接入 `pipeline.py` 规范

1. **遵循数据契约**：各模块的调用入口与输入输出字段以 [README.md](README.md#模块交互与数据契约) 为准。
   - 固定返回约定的字典结构，当前帧无法计算或未检测到的字段统一填 `None`（列表类返回 `[]`）。
   - **复用上游结果**：下游模块（如 `eye_tracker`、`behavior_tracker`）应直接复用 `head_tracker` 输出的 `face_bbox`、`landmarks_2d`、`roi_bboxes` 等信息，不要重复打开摄像头（`cv2.VideoCapture`）或重复做人脸检测。
   - **不破坏原图**：感知模块不得在传入的 `frame` 原图上直接画框或文字；可视化叠加统一放到 `ui/`（`DebugView`）中处理。
2. **生命周期方法**：持有模型句柄、会话或后台线程的模块，应提供 `close(self) -> None` 方法，`SmartDMSPipeline.close()` 会在退出时自动调用。

### 最小模块实现模板（参考 `perception/head_tracker/`）

```python
"""模块示例：展示标准初始化、单帧推理与资源释放接口。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

from utils import get_logger, resolve_path

__all__ = ["ExampleTracker"]

logger = get_logger(__name__)


class ExampleTracker:
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        cfg = config if config is not None else {}
        model_rel = cfg.get("model_path", "weights/example_model.pt")
        self.model_path = resolve_path(model_rel)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型权重：{self.model_path}")
        # 按需加载模型（建议支持 cuda -> mps -> cpu 自动回退）
        self._model = self._load_model(self.model_path)

    def _load_model(self, path: Any) -> Any:
        ...

    def run(
        self,
        frame: NDArray[np.uint8],
        head: Mapping[str, Any] | None,
        profile: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """接收原图 BGR 帧与上游状态，返回契约字典，缺失字段填 None。"""
        if not head or not head.get("detected"):
            return {"gaze_vector_3d": None, "is_fatigued": False}
        # 使用 head["roi_bboxes"] / head["landmarks_2d"] 推理，不修改 frame 原图
        return {
            "gaze_vector_3d": None,
            "is_fatigued": False,
        }

    def close(self) -> None:
        """释放模型或后台资源。"""
        self._model = None
```

在 [pipeline.py](pipeline.py) 中接入时，参照 `head_tracker` 的写法捕获 `FileNotFoundError`，确保缺少单个权重时其余管线仍可启动：

```python
if is_module_enabled("eye_tracker", self.params):
    try:
        self.eye_tracker = EyeTracker(get_module_config("eye_tracker", self.params))
    except FileNotFoundError as error:
        logger.warning("眼部追踪未启动：%s。其余管线继续运行", error)
```

---

## 5. 调试、测试与 Demo 存放

- 个人联调脚本、单模块测试脚本请放在根目录 `tests/` 下（已纳入 `.gitignore`，不会污染主干）。
- 尚处于算法调研阶段的独立摄像头 Demo，请保留在个人开发分支，**不要直接合并进 `main`**；完成契约封装并接入 `pipeline.py` 后再提合并请求。
- 提交前建议在项目根目录运行 `python main.py --show-ui` 验证端到端联调效果，并确认在 `configs/params.yaml` 中将本模块 `enabled` 设为 `false` 时主流程不受影响。

---

## 6. Git 工作流与 Commit 规范

1. **分支管理**：
   - `main` 为受保护主分支，只合入可运行、符合契约的模块代码。
   - 开发新功能前从最新 `main` 拉出分支（命名如 `成员名-main` 或 `feat/模块名`），提合并前先拉取最新 `main` 并在本地解决冲突。
2. **Commit Message 格式**：统一采用 Conventional Commits：
   - `feat(模块名): 新增功能描述`（如 `feat(eye_tracker): add gaze estimation and EAR/MAR metrics`）
   - `fix(模块名): 修复问题描述`
   - `docs: 文档更新`
   - `refactor(模块名): 代码重构`
   - `chore: 依赖、配置或工程杂项`

---

## 7. 合并进 `main` 前自检清单

提 PR / 申请合并前，请逐项确认：

- [ ] 已从最新 `main` 同步代码并无合并冲突
- [ ] 已封装为符合 [README.md](README.md#模块交互与数据契约) 契约的模块入口（非独立 Demo 脚本）
- [ ] 从项目根目录执行 `python main.py --show-ui` 可正常运行，且本模块 `enabled: false` 时不影响其他模块
- [ ] 未硬编码本地路径，权重统一配置在 `configs/params.yaml` 并置于 `weights/` 下
- [ ] 未将任何模型权重、数据集、虚拟环境或临时音视频文件提交进 Git
- [ ] 若新增第三方依赖（如 `torch` / `ultralytics` 等），已在模块 `README.md` 写明安装步骤，且 GPU 推理具备 CPU 回退
- [ ] 未直接修改上游传入的 `frame` 原图，且未重复打开摄像头
- [ ] Commit 信息清晰规范，改动范围聚焦在目标模块
