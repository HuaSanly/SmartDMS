# 持久化层 · SQLite

SQLite 数据库路径后续在 `configs/params.yaml` 中统一配置。架构师提供基础连接、事务使用约定与 WAL 并发管理封装，统一数据库路径、连接生命周期及线程使用方式。成员 6 基于该封装维护以下表结构与 CRUD。[全局参数配置](../configs/params.yaml)

| 数据 | 持久化约定 |
| --- | --- |
| 人脸特征 | 以 `user_id` 关联驾驶员，保存 InsightFace 特征向量，并记录反序列化所需的维度与数据类型。 |
| 个性化参数 | 以 `user_id` 加载 `DriverProfile` 的基线与语音风格，`extra_params` 用于保存经模块确认的扩展参数。 |
| 预警日志 | 保存 `AlertEvent` 的类型、等级、触发 Unix 时间、消息与指标快照，通过 `user_id` 关联驾驶员。 |

感知模块通过 `DriverProfile` 取得基线。交互与 HUD 通过 `AlertEvent` 和 `DriverFrameState` 消费预警信息。本地数据库文件及 WAL、SHM 等运行时旁文件严禁提交至 Git。[数据契约](../schemas.py)
