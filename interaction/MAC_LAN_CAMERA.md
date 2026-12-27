# Mac 内置摄像头与 Windows SmartDMS 联调

Mac 浏览器采集画面，Windows 运行完整 CPU 管线。入口为 [interaction.mac_lan](mac_lan.py)，使用 [本地采集页](mac_camera.html)。通过 `SmartDMSPipeline.process_frame` 处理实时帧，沿用身份匹配、档案、风险判断、语音管理和本地报告。普通启动仍使用原来的相机入口。

## 准备

- Windows 11，Python 3.10，已有项目运行环境。实测使用 Python 3.10.22、OpenCV 4.11.0、ONNX Runtime CPU 1.23.2。无需独显。Mac 只需支持摄像头的浏览器。
- 在 Windows 仓库根目录激活 `smart-dms`。额外依赖为 aiohttp 3.14.5 和 Pillow 12.3.0，使用环境内的 OpenSSL 3。若环境已具备依赖，可直接运行。
- 按 [权重说明](../weights/README.md) 准备 `face_landmarker.task`、`hand_landmarker.task`、`l2cs_gaze360.onnx`、`behavior_coco.onnx` 和 `yolo26n-pose.onnx`。YuNet 与 SFace 放在独立目录，文件名和校验值见 [identity/model.py](../identity/model.py)。可按 [语音库说明](README.md) 准备本地风险提醒。
- 使用已获授权的独立注册照。照片和录像放在仓库以外。每轮在 `tests/results/mac_lan/` 下新建独立目录，保存注册特征、SQLite 行程记录、报告和运行统计。该目录由 Git 忽略。页面只请求摄像头，画面不落盘，不启用麦克风或云端请求。

```powershell
conda activate smart-dms
python -m pip install 'aiohttp==3.14.5' 'Pillow==12.3.0'
openssl version
Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | Select-Object InterfaceAlias, IPv4Address
```

如果 OpenSSL 找不到配置文件，先核实 `$env:CONDA_PREFIX\Library\ssl\openssl.cnf` 存在，再在当前 PowerShell 窗口执行 `$env:OPENSSL_CONF = "$env:CONDA_PREFIX\Library\ssl\openssl.cnf"`。

## 实时联调

两台设备连接同一可信局域网。将下方占位值替换为本机路径和 Windows 的 Wi-Fi IPv4 地址。只在指定地址监听。启动后会显示一次性链接和临时证书的 SHA-256 指纹，等待连接最长 7 分钟。

```powershell
$models = 'C:/local/identity-models'
$photo = 'C:/local/enrollment.jpg'
$address = '替换为 Windows 的 Wi-Fi IPv4 地址'
python -m interaction.mac_lan --bind $address --port 8443 --models $models --register $photo
```

1. 在 Mac 上打开完整临时链接。若出现证书提示，核对 Windows 控制台显示的指纹，仅在一致时为本次访问继续。若浏览器无法核对或要求修改系统信任设置，停止本轮。不要公开链接。
2. 点击「开始传输」，允许摄像头，保持页面在前台。正视镜头后自然转头，等待 40 秒自动结束。可提前点击「结束」。Windows 的预览窗口关闭后仍会接收，使用 `--no-preview` 可关闭预览。
3. 查看控制台输出目录内的 `lan_stats.json` 和 `trip_report.md`。若无法访问，检查是否使用了本轮地址、端口、局域网隔离和现有入站规则。接收器不修改系统防火墙。

页面以约 10 帧/秒发送 640×480 JPEG，使用 HTTPS 和加密 WebSocket。仅接受同源、一次性连接码验证通过的单个发送端。收到的最新帧替换尚未处理的旧帧。统计中的 `dropped` 是接收端覆盖的帧数，不能据此计算网络丢包率。

## 受控对照与回归

使用同一段至少 187 帧的授权本地视频，注册照独立于测试画面。三组共用同样的 32 帧，每隔 6 帧取样，缩放为 640×480 后以 JPEG 质量 82 编解码。模拟相邻处理帧时间间隔 0.4 秒，排除前 2 帧预热。每组重新初始化管线。

```powershell
$video = 'C:/local/independent-test.mp4'
python -m interaction.mac_lan --replay $video --models $models --register $photo
python -m unittest tests.test_mac_lan -v
```

- `baseline` 使用间隔为 4 的输入帧号，模拟网络接收快于推理时的跳号，OpenCV 16 线程。
- `sequential` 使用连续处理帧号，OpenCV 1 线程。保留原有时间戳、行为模型步长 2 和缓存过期规则。
- `parallel` 在上一组基础上并行执行同帧身份识别和必要的行为推理。跟踪、档案和事件更新仍按帧顺序执行。仅在本次实例内预取，调用结束后恢复原方法。此适配依赖当前行为追踪器的内部缓存字段，升级该模块后需复测。

三组均使用 4 个 ONNX 推理线程，沿用同一套权重与识别阈值。回放 FPS 为 1000 除以管线平均处理耗时（毫秒）。实时 FPS 为处理帧数除以接收时长。两种指标均不代表端到端显示延迟。

## 测试报告

**真人实时联调**。Windows CPU，Mac 内置摄像头，估算内参。两次现场试验的时长与面部动作不同，不能把速度差异全部归因于优化。数据来自本地联调原型，整理后的入口另做了下方回放与本机传输复测。

| 指标 | 初次联调 | 优化后完整联调 |
| --- | ---: | ---: |
| 时长 | 约 9.5 秒 | 40.031 秒 |
| 收到 / 处理 / 覆盖 | 93 / 25 / 68 | 384 / 140 / 244 |
| 实际处理 FPS | 约 2.6 | 3.497 |
| 处理 P50 / P95 | 391.58 / 430.58 ms | 277.50 / 343.43 ms |
| 匹配并加载档案 / 有效视线 | 25 / 24 | 140 / 134 |
| 未知 / 0 级 / 1 级 / 2 级 | 1 / 7 / 17 / 0 | 2 / 138 / 0 / 0 |

首轮提前结束原因未确认。完整联调中行为模型运行 70 次，眼部有效观测累计峰值 32.126 秒，疲劳观测仍为部分数据模式。没有风险事件或语音播报。单人结果不能推断通用识别准确率，当前帧率可能漏掉短眨眼，未验证眨眼率精度或实际驾驶风险。

**整理后入口的受控回放**。Windows CPU，同一段 192 帧授权录像，按上述命令测量 30 帧。此处只公开汇总结果，复现时用自己的授权素材。

| 模式 | 行为推理次数 | 平均耗时 | P50 / P95 | FPS |
| --- | ---: | ---: | ---: | ---: |
| baseline | 30 | 441.59 ms | 441.19 / 483.76 ms | 2.265 |
| sequential | 15 | 345.76 ms | 347.90 / 478.21 ms | 2.892 |
| parallel | 15 | 280.88 ms | 282.84 / 362.38 ms | 3.560 |

三组均为 22 帧加载档案、20 帧有效视线、14 帧 0 级、16 帧 1 级。计数一致不能证明逐帧结果完全相同。另一次原型回放测得 4.71 帧/秒，速度随主机负载变化。并行后的行为模块计时只包含主线程等待和状态更新，不能直接解释为模型推理耗时。

**本机传输与回归**。通过回环地址和临时证书指纹校验发送 15 张无脸合成 JPEG。实际处理 10 帧，覆盖 5 帧，未加载档案。行程报告标注实时摄像头来源。新增 3 项测试覆盖错误连接码、单发送端、最新帧替换、非法图像和推理调度恢复。全量 154 项通过，0 失败，0 跳过。
