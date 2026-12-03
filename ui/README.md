# 模块 7 · 调试视图与正式 UI 预留

正式 PySide6 车机界面与 PyQtGraph 实时曲线本阶段暂缓。联调阶段计划使用 OpenCV HUD，叠加在当前原图 BGR 帧上。需要调试显示时启用 `ui.enabled`（具体显示参数后续补充至 `configs/params.yaml`）。[全局参数配置](../configs/params.yaml)

视图消费同一帧的原图和 `DriverFrameState`。HUD 可显示采集源画面、原图人脸与行为框、头姿、EAR/PERCLOS、视线落点、会话阶段、风险级别和模块耗时。`eye_gaze` 或关键点等可选数据缺失时跳过对应项，按 `frame_id` 对齐帧与状态。后续正式界面可继续消费该契约，在 UI 线程更新视图。[数据契约](../schemas.py)
