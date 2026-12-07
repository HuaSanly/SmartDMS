"""Smart-DMS 程序入口。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from camera import CameraCapture
from pipeline import SmartDMSPipeline
from ui import DebugView
from utils import (
    get_logger,
    get_module_config,
    is_module_enabled,
    load_env,
    load_params,
    setup_logging,
)

logger = get_logger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="smart-dms",
        description="Smart-DMS 智能多模态驾驶员监测与情感交互系统",
    )
    parser.add_argument(
        "--show-ui",
        action="store_true",
        help="临时开启 OpenCV 调试视图",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="日志级别：DEBUG / INFO / WARNING / ERROR（默认 INFO）",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="可选日志文件路径（默认仅输出到终端）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """程序主入口。"""
    args = parse_args(argv)
    try:
        setup_logging(level=args.log_level, log_file=args.log_file)
    except ValueError as error:
        setup_logging(level="INFO")
        logger.error("日志配置无效：%s", error)
        return 1

    load_env()

    try:
        params = load_params()
    except Exception:
        logger.exception("加载配置文件失败，程序终止")
        return 1

    if not is_module_enabled("camera", params):
        logger.info("camera.enabled=false，跳过视频采集主循环")
        return 0

    ui_enabled = is_module_enabled("ui", params) or args.show_ui
    camera_cfg = get_module_config("camera", params)
    view: DebugView | None = None

    try:
        with (
            CameraCapture(camera_cfg) as cam,
            SmartDMSPipeline(params, intrinsics=cam.intrinsics) as pipeline,
        ):
            if ui_enabled:
                view = DebugView(intrinsics=cam.intrinsics)
            logger.info("Smart-DMS 启动成功 | ui=%s", ui_enabled)
            while True:
                packet = cam.read()
                if packet is None:
                    logger.info("视频流结束，退出主循环")
                    break

                frame_id, timestamp, frame = packet
                state = pipeline.process_frame(
                    frame, frame_id=frame_id, timestamp=timestamp
                )

                if view is not None and not view.render(frame, state):
                    logger.info("调试视图已关闭，退出主循环")
                    break
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在安全退出")
    except Exception:
        logger.exception("主流程发生异常")
        return 1
    finally:
        if view is not None:
            view.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
