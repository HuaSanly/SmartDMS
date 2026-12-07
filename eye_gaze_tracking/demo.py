import os

# MPS 不支持的算子允许回退至 CPU
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from math import hypot
from pathlib import Path
import time
import cv2
import torch
from l2cs import Pipeline, gazeto3d
from l2cs.vis import draw_bbox

CWD = Path(__file__).resolve().parent


def draw_gaze_trails(frame, results):
    """在双眼关键点上绘制共享同一视线方向的圆点轨迹。"""
    for bbox in results.bboxes:
        draw_bbox(frame, bbox)

    for pitch, yaw, bbox, landmarks in zip(
        results.pitch, results.yaw, results.bboxes, results.landmarks
    ):
        eyes = [(round(float(x)), round(float(y))) for x, y in landmarks[:2]]
        face_width = max(1.0, float(bbox[2]) - max(0.0, float(bbox[0])))
        gaze_x, gaze_y, _ = gazeto3d((pitch, yaw))
        dx, dy = face_width * gaze_x, face_width * gaze_y

        # 视线接近正前方时减少点数，避免圆点挤成一团。
        steps = min(5, int(hypot(dx, dy) / 9))
        for step in range(steps + 1):
            fraction = step / max(steps, 1)
            offset_x, offset_y = round(dx * fraction), round(dy * fraction)
            radius = round(2 + 2 * fraction)
            brightness = round(160 + 95 * fraction)
            color = (brightness, brightness, 0)  # OpenCV 使用 BGR。
            for eye_x, eye_y in eyes:
                center = (eye_x + offset_x, eye_y + offset_y)
                cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)


# 自动选择设备
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"推理设备: {device}")

# 初始化 Pipeline，保留 CPU 人脸检测
gaze_pipeline = Pipeline(
    weights=CWD / "models" / "L2CSNet_gaze360.pkl",
    arch="ResNet50",
    device=torch.device("cpu")
)

# 将视线估计模型移动到 MPS
gaze_pipeline.model.to(device)
gaze_pipeline.model.eval()

# 同步修改内部张量和推理设备
gaze_pipeline.device = device
gaze_pipeline.idx_tensor = gaze_pipeline.idx_tensor.to(device)

print("模型设备:", next(
    gaze_pipeline.model.parameters()
).device)

# 打开摄像头
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

# 降低摄像头分辨率，减少人脸检测开销
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    raise RuntimeError("无法打开摄像头")

try:
    with torch.inference_mode():
        while True:
            start = time.perf_counter()

            ret, frame = cap.read()

            if not ret:
                break

            try:
                # 视线估计
                results = gaze_pipeline.step(frame)

                # 绘制双眼圆点轨迹
                draw_gaze_trails(frame, results)

            except ValueError as e:
                # 兼容原版 Pipeline 未检测到人脸时
                # np.stack() 处理空数组的异常
                if "need at least one array to stack" not in str(e):
                    raise

            # 计算 FPS
            fps = 1 / max(
                time.perf_counter() - start, 1e-6
            )

            cv2.putText(
                frame,
                f"Device: {device} | FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow("L2CS-Net MPS", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()
