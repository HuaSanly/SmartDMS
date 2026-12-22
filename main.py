"""Smart-DMS 程序入口。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from tempfile import gettempdir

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
    parser.add_argument("--driver-demo-out", type=Path, help="在公共管线启用模拟 Decision 并输出行程报告")
    parser.add_argument("--video", type=Path, help="驾驶员联调使用的本地录像")
    gallery = parser.add_mutually_exclusive_group()
    gallery.add_argument("--register", nargs="+", type=Path, help="授权的独立注册图片")
    gallery.add_argument("--identity-db", type=Path, help="已有的本地注册数据库")
    parser.add_argument("--models", type=Path, help="YuNet/SFace 模型目录")
    parser.add_argument("--ask", action="append", default=[], help="录像结束后运行的文本问答，可重复")
    parser.add_argument("--deepseek", action="store_true", help="允许使用 DeepSeek 处理联调问答和摘要")
    args = parser.parse_args(argv)
    if args.driver_demo_out:
        if not args.video or not (args.register or args.identity_db):
            parser.error("--driver-demo-out 需要 --video 以及 --register 或 --identity-db")
        if args.identity_db and not args.identity_db.is_file():
            parser.error("--identity-db 必须指向已有文件")
        if any(not 0 < len(question.strip()) <= 200 for question in args.ask):
            parser.error("--ask 的每条问题必须为 1–200 字符")
    elif args.video or args.register or args.identity_db or args.models or args.ask or args.deepseek:
        parser.error("联调选项需要 --driver-demo-out")
    return args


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
    if args.driver_demo_out:
        camera_cfg.update(source=str(args.video.resolve()), video_loop=False)
        params["decision"] = {**get_module_config("decision", params), "enabled": True}
        # Keep this local smoke run on the offline identity model and synthetic Decision.
        params["head_tracker"] = {**get_module_config("head_tracker", params), "enabled": False}
    view: DebugView | None = None

    try:
        with ExitStack() as stack:
            cam = stack.enter_context(CameraCapture(camera_cfg))
            demo = None
            decision = None
            if args.driver_demo_out:
                from personalization.demo_decision import DemoDecision
                from personalization.public_demo import PublicDriverDemo

                if not isfinite(cam.fps) or cam.fps <= 0:
                    raise ValueError("本地录像缺少有效帧率")
                demo = stack.enter_context(PublicDriverDemo(
                    directory=args.driver_demo_out, models=args.models or Path(gettempdir()) / "smartdms-phase1-zoo",
                    registration_images=args.register, identity_db=args.identity_db,
                    questions=args.ask, use_cloud=args.deepseek,
                ))
                decision = DemoDecision()
            pipeline = stack.enter_context(SmartDMSPipeline(
                params, intrinsics=cam.intrinsics, decision=decision, driver_hooks=demo,
            ))
            if ui_enabled:
                view = DebugView(intrinsics=cam.intrinsics)
            logger.info("Smart-DMS 启动成功 | ui=%s", ui_enabled)
            while True:
                packet = cam.read()
                if packet is None:
                    logger.info("视频流结束，退出主循环")
                    break

                frame_id, timestamp, frame = packet
                if demo is not None:
                    timestamp = (frame_id - 1) / cam.fps
                state = pipeline.process_frame(
                    frame, frame_id=frame_id, timestamp=timestamp
                )
                if demo is not None:
                    demo.observe_pipeline_time(state)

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

    if args.driver_demo_out:
        path = args.driver_demo_out / "trip_report.md"
        if not path.is_file():
            logger.error("联调未生成行程报告")
            return 1
        logger.info("已保存行程报告：%s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
