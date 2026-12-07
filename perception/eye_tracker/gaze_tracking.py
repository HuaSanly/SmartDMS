import time
from math import hypot
from pathlib import Path

import cv2
import torch
from l2cs import Pipeline, gazeto3d
from l2cs.vis import draw_bbox

WEIGHTS_PATH = Path(__file__).resolve().parent / "models" / "L2CSNet_gaze360.pkl"


def load_pipeline(device):
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"找不到模型权重 {WEIGHTS_PATH}。请按 README 下载。")
    return Pipeline(weights=WEIGHTS_PATH, arch="ResNet50", device=device)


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


def run_preview(pipeline, camera_backends):
    for backend in camera_backends:
        camera = cv2.VideoCapture(0, backend)
        if camera.isOpened():
            break
        camera.release()
    else:
        raise RuntimeError("无法打开摄像头，请检查权限和占用情况。")

    try:
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)

        fps = 0.0
        frame_count = 0
        interval_start = time.perf_counter()
        with torch.inference_mode():
            while True:
                ok, frame = camera.read()
                if not ok:
                    break

                try:
                    results = pipeline.step(frame)
                except ValueError as error:
                    # 固定版本的 L2CS-Net 在没有检测到人脸时会尝试堆叠空数组。
                    if str(error) != "need at least one array to stack":
                        raise
                else:
                    draw_gaze_trails(frame, results)

                cv2.putText(
                    frame, f"Device: {pipeline.device} | FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
                cv2.imshow("L2CS-Net Gaze Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                frame_count += 1
                now = time.perf_counter()
                elapsed = now - interval_start
                if elapsed >= 1.0:
                    fps = frame_count / elapsed
                    frame_count = 0
                    interval_start = now
    finally:
        camera.release()
        cv2.destroyAllWindows()
