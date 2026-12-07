import cv2
import torch

from gaze_tracking import load_pipeline, run_preview


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用。请检查 NVIDIA 驱动，并按 README 安装 CUDA 版 PyTorch。")

    device = torch.device("cuda:0")
    print(f"推理设备: {device} | {torch.cuda.get_device_name(device)}")

    # 在构造时传入 CUDA，让 L2CS-Net 和 RetinaFace 都在 GPU 上初始化。
    pipeline = load_pipeline(device)
    run_preview(pipeline, (cv2.CAP_DSHOW, cv2.CAP_MSMF))


if __name__ == "__main__":
    main()
