# 模块 4 · 身份识别与个性化校准

负责人为成员 6。建议入口 `identity.identify(frame)`，接收 OpenCV BGR 原始帧，在冷启动或驾驶员离开后重新出现时调用，返回驾驶员配置字典/对象（如 `user_id`、`name`、基线参数及 `voice_style`）。当前联调使用 YuNet 五点检测及 SFace 128 维特征，在 CPU 上执行余弦匹配。团队早期文档曾提出 InsightFace `buffalo_s`，该路径保留为备选，向量不可跨模型比较。[联调复现](../interaction/YF_DRIVER_INTEGRATION.md)

## 冷启动与 5 秒校准

1. 未检测到驾驶员时使用 `NO_DRIVER`，检测到人脸后进入 `IDENTIFYING`。
2. 已注册用户加载个人数据后进入 `MONITORING`。新驾驶员在 `CALIBRATING` 阶段正视前方 5 秒，过滤眨眼、遮挡及丢失追踪的样本，取得有效的 `ear_base` 与 `pitch_base`。可同时采集 `mar_base`、`yaw_base`，按模块 2 确认的字段与单位保存。
3. 注册流程将人脸特征、基线参数和语音风格关联到稳定的 `user_id`。身份或基线未确认时使用访客默认值，访客参数可用于当前会话。

## SQLite 对接

架构师提供连接与 WAL 并发管理封装。成员 6 维护人脸特征、个性化参数和预警日志的表结构及 CRUD。身份结果只在 `DriverProfile` 中暴露业务所需字段。模块 2、3 新增的可扩展参数经双方确认后可放入 `extra_params`，持久化值应可进行 JSON 序列化。[持久化约定](../storage/README.md)

## 个人档案设置

`SQLiteIdentityRepository.get_profile(user_id)` 可读取已注册档案，`update_settings(user_id, changes, calibration_source=...)` 可单独更新 EAR、眨眼率、语音偏好、座椅前后位置和空调温度。修改设置时保留已有模板。首次保存有效基线时，指明 `synthetic` 或 `perception` 来源。CLI 的 `profile-show`、`profile-set` 可直接操作已有的身份 SQLite，并支持用 `--clear` 清空指定字段，例如 `--clear cabin_temperature_c`。

[双驾驶员档案切换 Demo 与复现](../interaction/YF_DRIVER_INTEGRATION.md#驾驶员档案保存与切换)

## Phase 2 本地调用

`IdentityService.register(profile, samples)` 显式注册一个驾驶员，支持多张仅含一张脸的 BGR 图片。样本全部通过后才写入本地 SQLite。重复 ID 默认报错，可用 `replace=True` 显式替换当前模型的模板。使用独立 Phase 2 数据库。

`recognize(frame)` 返回每帧状态、按驾驶员排列的候选分数、检测数和分别计时的模型匹配/SQLite 读取。只有匹配通过时返回档案。`identify(frame)` 保留管线所需的 dict 或 None 形式。默认余弦阈值 0.50，多个已注册驾驶员时要求前两名分差至少 0.10。公共管线的可选录像联调入口使用 `recognize(frame)`。

模型文件和哈希见[权重说明](../weights/README.md)。桌面端、注册页、主流程和 CLI 共用 `identity.model_dir`。默认在 `weights/` 查找两份 ONNX 文件，也兼容已有的 `weights/identity/` 目录。CLI 可用 `--models` 覆盖目录。CLI 帮助为 `python -B -m identity --help`。

档案 JSON 沿用驾驶员分支的 `DriverProfile` 结构。座椅和空调偏好写入 `extra_params`，读取时也兼容早期保存在顶层的偏好字段。注册和监测共用 `identity.database_path`，默认路径为 `storage/drivers.sqlite3`。行程记忆库默认与身份库同目录，报告默认保存在 `storage/trips/`。

换驾沿用驾驶员分支的 `IdentityGate`。首次匹配立即加载档案，换人时要求在 0.5 秒内连续两次匹配到同一驾驶员。待确认期间清空当前个人参数。
