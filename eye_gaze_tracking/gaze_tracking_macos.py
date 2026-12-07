import os

import cv2


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    import torch
    from gaze_tracking import load_pipeline, run_preview

    # 人脸检测留在 CPU，视线估计优先使用 Apple MPS。
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pipeline = load_pipeline(torch.device("cpu"))
    pipeline.model.to(device)
    pipeline.idx_tensor = pipeline.idx_tensor.to(device)
    pipeline.device = device

    print(f"人脸检测: cpu | 视线估计: {device}")
    run_preview(pipeline, (cv2.CAP_AVFOUNDATION,))


if __name__ == "__main__":
    main()
