# SmartDMS 驾驶员模块评审说明

**评审范围：公共 pipeline 已用模拟 Decision 完成端到端录像联调。** 本版包含 YuNet/SFace 身份识别、档案加载、SQLite 行程记忆、本地提醒交接、可选 DeepSeek 问答和行程摘要。正式 Decision 由团队后续在 `evaluate(state)` 接口替换。

## 从新克隆复现

1. 使用项目的 Python 3.10 `smart-dms` Conda 环境。新环境按根目录 [README](../../README.md#搭建开发环境) 安装公共依赖。
2. 按[权重说明](../../weights/README.md)准备 YuNet 2023mar 和 SFace 2021dec 两份 ONNX 文件，放入 `weights`。程序会核对两份权重的 SHA-256。
3. 在仓库外准备一张已获同意的注册照片，以及独立拍摄的同一人测试视频。视频需超过 2.5 秒才能覆盖模拟事件的结束。将下面的路径改成自己的素材路径。

~~~powershell
conda activate smart-dms
python -B main.py --driver-demo-out tests/review-offline --video "../local-media/verification.mp4" --register "../local-media/enrollment.jpg" --models weights --ask "刚才为什么提醒我？"
~~~

要验证真实 DeepSeek，在仓库根目录的本地 `.env` 填写 `DEEPSEEK_API_KEY`，把输出改为一个新的目录，并在同一条命令末尾添加 `--deepseek`。此入口发送显式文本问题、按白名单筛选的状态与风险历史摘要，以及行程汇总统计。录像和注册照片保留在本机。语音播报采用内存记录器，便于安静地复现提醒交接。

运行后查看输出目录的 `trip_report.md` 和 `trip_report.json`。以下命令用本机生成的报告和审计库核对提醒统计。若换了输出目录，请相应修改路径。

~~~powershell
@'
from contextlib import closing
import json
from pathlib import Path
import sqlite3

folder = Path("tests/review-offline")
report = json.loads((folder / "trip_report.json").read_text(encoding="utf-8"))
audit = (folder / "trip.delivery.sqlite3").resolve()
with closing(sqlite3.connect(audit.as_uri() + "?mode=ro", uri=True)) as conn:
    handoffs = conn.execute(
        "SELECT COUNT(*) FROM attempts WHERE outcome='handed_off'"
    ).fetchone()[0]
assert handoffs == report["delivery"]["handoff_count"]
assert report["risk_evidence"] == "synthetic"
print("frames", report["frames"], "profiles", report.get("verified_profile_frames", {}))
print("events", report["unique_detected_events"], "handoffs", handoffs)
print("answer sources", report["answer_sources"])
'@ | python -B -
~~~

## 评审验收

| 检查 | 已测结果或复现口径 |
| --- | --- |
| 公共入口与档案 | 原单人录像 192 帧，149 帧加载注册档案，43 帧保持匿名。新材料的身份匹配帧数会变化。 |
| 模拟风险时间线 | 1.000 秒一级提醒，1.200 秒模拟 Decision 缺测，之后恢复，1.500 秒二级提醒，2.500 秒结束。一次事件用同一 ID。 |
| 提醒和 SQLite | 原录像按该时间线记录 1 个模拟风险事件、2 次提醒交接。报告值与 SQLite 查询一致；新素材若恰好在提醒前后改变身份，交接结果可能变化。 |
| DeepSeek 和断网 | 已验证真实文本问答和模拟行程摘要。模拟 API 不可用时保留本地问答与完整统计。关闭 `--deepseek` 可以完全离线复现。 |
| 代码回归 | 本地 54 项离线检查通过，覆盖身份、历史隔离、事件升级、重复提醒、缺测、异步回答取消及公共替换接口。团队约定的个人测试目录留在本机。 |

公共接入位置和正式 Decision 的替换方式见[公共管线说明](PUBLIC_PIPELINE_REPLAY.md)及[Decision 接口表](DECISION_INTERACTION_CONTRACT.md)。真实风险规则、真人换人、实际扬声器播放和实时吞吐仍待联调。密钥、权重、人脸素材、数据库及本地验收产物不随本分支分发。
