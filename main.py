"""Smart-DMS 程序入口。"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import gettempdir

from camera import CameraCapture
from interaction.reply_tone import EMOTION_TONES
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
    parser.add_argument("--driver-review-out", type=Path, help="录制真实 Decision 的驾驶员联调报告")
    parser.add_argument("--video", type=Path, help="本地验证录像")
    register = parser.add_mutually_exclusive_group()
    register.add_argument("--register", nargs="+", type=Path, help="授权的独立驾驶员注册图片")
    register.add_argument("--identity-db", type=Path, help="已有本地身份数据库")
    parser.add_argument("--memory-db", type=Path, help="持久驾驶记忆库，配合已有 --identity-db 使用")
    parser.add_argument("--models", type=Path, help="YuNet 和 SFace 模型目录")
    parser.add_argument("--head-model", type=Path, help="已验证的本地 MediaPipe 权重路径")
    parser.add_argument("--cpu-review", action="store_true", help="保留头部与眼嘴观测，关闭缺少权重的视线和行为模型")
    parser.add_argument("--ask", action="append", default=[], help="结束后询问当前驾驶员历史")
    parser.add_argument("--emotion", choices=EMOTION_TONES, help="为回放问答指定情绪；省略时读取问题中的明确自述")
    parser.add_argument("--export-answer-wav", action="store_true", help="在报告目录导出普通问答的离线中文播报")
    parser.add_argument("--deepseek", action="store_true", help="启用 DeepSeek 客户端，仍需单独授权")
    parser.add_argument("--live-dialogue", action="store_true", help="明确开启麦克风，使用本地唤醒词与流式识别")
    parser.add_argument("--dialogue-mic", type=int, help="实时问答使用的本地麦克风编号")
    parser.add_argument("--qa-driver-id", help="实时问答时，停车确认授权的驾驶员 ID")
    parser.add_argument("--cloud-qa", action="store_true", help="请求本次行程的云端问答授权")
    parser.add_argument("--cloud-report", action="store_true", help="报告生成后预览并单独确认云端摘要")
    args = parser.parse_args(argv)
    if args.driver_review_out:
        if not (args.video or args.live_dialogue) or not (args.register or args.identity_db):
            parser.error("需要 --video 或 --live-dialogue，并指定 --register 或 --identity-db")
        if args.dialogue_mic is not None and (not args.live_dialogue or args.dialogue_mic < 0):
            parser.error("--dialogue-mic 需要 --live-dialogue 和非负设备编号")
        if args.live_dialogue and args.cloud_qa and not args.qa_driver_id:
            parser.error("实时云端问答需要 --qa-driver-id")
        if args.qa_driver_id and not (args.live_dialogue and args.cloud_qa):
            parser.error("--qa-driver-id 仅用于实时云端问答")
        if args.memory_db and not args.identity_db:
            parser.error("--memory-db 需要固定的 --identity-db")
        if args.identity_db and not args.identity_db.is_file():
            parser.error("--identity-db 需要已有文件")
        if args.cloud_qa and not (args.ask or args.live_dialogue):
            parser.error("--cloud-qa 需要至少一个 --ask")
        if (args.emotion or args.export_answer_wav) and not args.ask:
            parser.error("--emotion 和 --export-answer-wav 需要至少一个 --ask")
        if any(not 0 < len(q.strip()) <= 200 for q in args.ask):
            parser.error("--ask 必须含有 1 到 200 个字符")
    elif any((args.video, args.register, args.identity_db, args.memory_db, args.models, args.head_model,
              args.cpu_review, args.ask, args.emotion, args.export_answer_wav, args.deepseek,
              args.cloud_qa, args.cloud_report, args.live_dialogue, args.qa_driver_id, args.dialogue_mic is not None)):
        parser.error("驾驶员联调选项需要 --driver-review-out")
    return args


def confirm_cloud(notice):
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"{notice}\n输入 YES 确认，其他输入仅本地处理。").strip() == "YES"
    except EOFError:
        return False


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
    driver_session = None
    answers = []
    if args.driver_review_out:
        if args.video:
            camera_cfg.update(source=str(args.video.resolve()), video_loop=False)
        risk = get_module_config("decision", params)
        params["decision"] = {**risk, "enabled": True,
                              "risk": {**get_module_config("risk", risk), "enabled": True}}
        voice = get_module_config("interaction", params)
        params["interaction"] = {**voice, "enabled": True,
                                 "dialogue": {**get_module_config("dialogue", voice), "enabled": args.live_dialogue}}
        if args.dialogue_mic is not None:
            params["interaction"]["dialogue"]["microphone"] = args.dialogue_mic
        if args.head_model:
            params["head_tracker"] = {**get_module_config("head_tracker", params),
                                      "enabled": True, "model_path": str(args.head_model.resolve())}
        if args.cpu_review:
            params["eye_tracker"] = {**get_module_config("eye_tracker", params), "gaze_enabled": False}
            params["behavior_tracker"] = {**get_module_config("behavior_tracker", params), "enabled": False}

    if args.live_dialogue:
        from personalization.driver_dialogue import prepare_speech_runtime

        try:
            prepare_speech_runtime()
        except (RuntimeError, OSError) as error:
            logger.warning("语音对话不可用，继续本地监测。%s", error)
            args.live_dialogue = False
            args.cloud_qa = False
    live_grant = None
    if args.live_dialogue and args.cloud_qa and confirm_cloud(
        f"请在停车时确认驾驶员 {args.qa_driver_id} 本次行程的普通问答授权。"
        "仅向 DeepSeek 发送问题意图、事件类别、粗略时间和依据类别，换驾或结束时失效。"
    ):
        live_grant = args.qa_driver_id
    try:
        with ExitStack() as stack:
            cam = stack.enter_context(CameraCapture(camera_cfg))
            if args.driver_review_out:
                from personalization.yf_session import YfDriverSession

                driver_session = YfDriverSession.open_video(
                    args.driver_review_out, args.models or Path(gettempdir()) / "smartdms-phase1-zoo",
                    args.register, args.identity_db, memory_db=args.memory_db,
                    use_cloud=args.deepseek or args.cloud_qa or args.cloud_report,
                )
                stack.callback(driver_session.close)
            pipeline = stack.enter_context(SmartDMSPipeline(
                params, intrinsics=cam.intrinsics, driver_session=driver_session,
            ))
            if ui_enabled:
                view = DebugView(intrinsics=cam.intrinsics)
            logger.info("Smart-DMS 启动成功 | ui=%s", ui_enabled)
            dialogue_started = False
            dialogue_ready = None
            while True:
                packet = cam.read()
                if packet is None:
                    logger.info("视频流结束，退出主循环")
                    break

                frame_id, timestamp, frame = packet
                state = pipeline.process_frame(
                    frame, frame_id=frame_id, timestamp=timestamp
                )

                if args.live_dialogue and state["profile"] and not dialogue_started:
                    dialogue_started = True
                    if live_grant == state["profile"]["user_id"]:
                        driver_session.authorize_questions(live_grant)
                    live_grant = None
                    dialogue_ready = pipeline.start_driver_dialogue()
                if dialogue_ready is not None and dialogue_ready.done():
                    error = dialogue_ready.exception()
                    if error:
                        logger.warning("语音对话启动失败，继续本地监测。错误类型 %s", type(error).__name__)
                    dialogue_ready = None
                if view is not None and not view.render(frame, state):
                    logger.info("调试视图已关闭，退出主循环")
                    break
            if driver_session is not None and driver_session.last_at is not None:
                profile = driver_session.profile
                if args.cloud_qa and not args.live_dialogue and profile and driver_session.cloud and confirm_cloud(
                    "本次行程普通问答可向 DeepSeek 发送问题意图、事件类别、粗略时间和依据类别。"
                    "授权在换驾、撤回或行程结束时失效。"
                ):
                    driver_session.authorize_questions(profile["user_id"])
                answers = [driver_session.answer(question, emotion=args.emotion) for question in args.ask]
                answers = [answer for answer in answers if answer["source"] != "discarded"]
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在安全退出")
    except Exception:
        logger.exception("主流程发生异常")
        return 1
    finally:
        if view is not None:
            view.close()

    if driver_session is not None:
        if driver_session.last_at is None:
            logger.error("未处理可用于联调的录像帧")
            return 1
        driver_session.report(answers)
        if args.cloud_report and driver_session.profile:
            preview = driver_session.preview_report(driver_session.profile["user_id"])
            if preview and confirm_cloud(
                f"仅发送以下本人行程摘要字段给 DeepSeek。\n"
                f"时长 {preview.duration}，提醒 {preview.reminders}，"
                f"主要类别 {preview.category}，{preview.coverage}。"
            ):
                driver_session.share_report(preview)
            else:
                driver_session.revoke_cloud()
        logger.info("联调报告已保存到 %s", args.driver_review_out / "trip_report.md")
        if args.export_answer_wav:
            from interaction.reply_speech import reply_wav

            try:
                for index, answer in enumerate(answers, start=1):
                    audio = reply_wav(answer["text"], tone=answer["tone"])
                    output = args.driver_review_out / f"answer_{index:02d}.wav"
                    output.write_bytes(audio)
                    logger.info("中文问答音频已保存到 %s", output)
            except (OSError, RuntimeError, ValueError) as error:
                logger.error("普通问答音频导出失败：%s", error)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
