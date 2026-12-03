# 模块 7 · 调试视图与正式 UI 预留

正式 PySide6 车机界面与 PyQtGraph 实时曲线本阶段暂缓。联调阶段计划使用 OpenCV HUD，叠加在当前原图 BGR 帧上。需要调试显示时启用 `ui.enabled`（具体显示参数后续补充至 `configs/params.yaml`）。[全局参数配置](../configs/params.yaml)

视图消费同一帧的原图和 `pipeline.py` 输出的状态字典 `state`。HUD 可显示采集源画面、原图人脸与行为框、头姿、EAR/PERCLOS、视线落点、会话阶段、风险级别和模块耗时。可选字段缺失时跳过对应项，后续正式界面可继续复用同一套输出结构。
