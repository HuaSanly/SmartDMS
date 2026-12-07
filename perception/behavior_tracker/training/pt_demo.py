import json

from ..demo import config_for, demo, parser
from ..tracker import BehaviorTracker
from .pt_backend import TorchBackend


def main() -> None:
    cli = parser()
    cli.add_argument("--imgsz", type=int, default=640)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    config = config_for(args)
    backend = TorchBackend(
        args.detect or "weights/yolo26s.pt",
        None if args.objects_only else (args.pose or "weights/yolo26n-pose.pt"),
        imgsz=args.imgsz, device=args.device,
        object_conf=config.get("object_conf", 0.25), pose_conf=config.get("pose_conf", 0.35),
    )
    print(json.dumps(demo(args, BehaviorTracker(config, backend=backend)), indent=2))


if __name__ == "__main__":
    main()
