# 模块 4 · 身份识别与个性化校准

负责人为成员 6。建议入口 `identity.identify(frame)`，接收 OpenCV BGR 原始帧，在冷启动或驾驶员离开后重新出现时调用，返回 `DriverProfile`。InsightFace 使用 `buffalo_s` 模型包提取 512 维人脸特征，通过余弦相似度匹配本地注册身份。已识别用户以 `user_id` 为键读取 SQLite 中的历史基线与 `voice_style`。[数据契约](../schemas.py)、[权重说明](../weights/README.md)

## 冷启动与 5 秒校准

1. 未检测到驾驶员时使用 `NO_DRIVER`，检测到人脸后进入 `IDENTIFYING`。
2. 已注册用户加载个人数据后进入 `MONITORING`。新驾驶员在 `CALIBRATING` 阶段正视前方 5 秒，过滤眨眼、遮挡及丢失追踪的样本，取得有效的 `ear_base` 与 `pitch_base`。可同时采集 `mar_base`、`yaw_base`，按模块 2 确认的字段与单位保存。
3. 注册流程将人脸特征、基线参数和语音风格关联到稳定的 `user_id`。身份或基线未确认时使用访客默认值，访客参数可用于当前会话。

## SQLite 对接

架构师提供连接与 WAL 并发管理封装。成员 6 维护人脸特征、个性化参数和预警日志的表结构及 CRUD。身份结果只在 `DriverProfile` 中暴露业务所需字段。模块 2、3 新增的可扩展参数经双方确认后可放入 `extra_params`，持久化值应可进行 JSON 序列化。[持久化约定](../storage/README.md)
