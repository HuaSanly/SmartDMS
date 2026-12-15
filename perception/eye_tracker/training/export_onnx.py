"""在训练环境中将官方 Gaze360 ResNet-50 checkpoint 导出为 ONNX。"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn
from torchvision.models import resnet50


class L2CSNet(nn.Module):
    """重建官方 checkpoint 中用于视线推理的骨干和两个预测头。"""

    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        self.backbone = resnet50(weights=None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.yaw_head = nn.Linear(features, 90)
        self.pitch_head = nn.Linear(features, 90)

        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict({
            name: value for name, value in state.items() if not name.startswith("fc_")
        })
        self.yaw_head.load_state_dict({
            name: state[f"fc_yaw_gaze.{name}"] for name in ("weight", "bias")
        })
        self.pitch_head.load_state_dict({
            name: state[f"fc_pitch_gaze.{name}"] for name in ("weight", "bias")
        })

    def forward(self, face: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(face)
        return self.yaw_head(features), self.pitch_head(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="官方 L2CSNet_gaze360.pkl 路径")
    parser.add_argument("output", type=Path, help="输出 ONNX 路径")
    args = parser.parse_args()

    model = L2CSNet(args.checkpoint).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / args.output.name
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, 448, 448),),
            str(temporary),
            input_names=["face"],
            output_names=["yaw_logits", "pitch_logits"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(temporary))
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
