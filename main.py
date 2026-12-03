"""Smart-DMS 程序入口模板。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pipeline import SmartDMSPipeline
from utils import (
    get_logger,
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
        "--config",
        type=str,
        default=None,
        help="参数配置文件路径（默认读取 configs/params.yaml）",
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
        params = load_params(args.config)
    except Exception:
        logger.exception("加载配置文件失败，程序终止")
        return 1

    try:
        with SmartDMSPipeline(params) as pipeline:
            camera_enabled = is_module_enabled("camera", params)
            ui_enabled = is_module_enabled("ui", params)
            logger.info(
                "Smart-DMS 模板初始化完成 | camera=%s | ui=%s",
                camera_enabled,
                ui_enabled,
            )

            # TODO: 接入 camera 和 ui 后在此编写主循环：
            # if camera_enabled:
            #     while True:
            #         frame_id, timestamp, frame = ...
            #         state = pipeline.process_frame(frame, frame_id=frame_id, timestamp=timestamp)
            #         if ui_enabled:
            #             ...
            _ = pipeline
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在安全退出")
    except Exception:
        logger.exception("主流程发生异常")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
