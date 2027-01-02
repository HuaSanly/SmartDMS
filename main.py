"""Smart-DMS 程序入口。"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from camera import CameraCapture
from interaction.reply_tone import EMOTION_TONES
from interaction.driver_questions import REVIEW_LABELS, question_intent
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
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--enroll", action="store_true", help="停车后创建驾驶员档案，配合 --video 时为临时演示")
    setup.add_argument("--calibrate", action="store_true", help="停车后确认已有驾驶员身份，校准姿态并开始监测")
    setup.add_argument("--handover", action="store_true", help="使用临时档案测试 A → B → A 换驾")
    register = parser.add_mutually_exclusive_group()
    register.add_argument("--register", nargs="+", type=Path, help="授权的独立驾驶员注册图片")
    register.add_argument("--identity-db", type=Path, help="已有本地身份数据库")
    parser.add_argument("--memory-db", type=Path, help="持久驾驶记忆库，配合已有 --identity-db 使用")
    parser.add_argument("--models", type=Path, help="YuNet 和 SFace 模型目录")
    parser.add_argument("--head-model", type=Path, help="已验证的本地 MediaPipe 权重路径")
    parser.add_argument("--cpu-review", action="store_true", help="保留头部与眼嘴观测，关闭缺少权重的视线和行为模型")
    parser.add_argument("--ask", action="append", default=[], help="结束后询问当前驾驶员历史")
    parser.add_argument("--review-report", type=Path, help="打开已保存的 trip_report.json")
    parser.add_argument("--review-driver-id", help="复盘历史报告时指定已注册驾驶员")
    parser.add_argument("--review-chat", action="store_true", help="行程报告生成后在终端追问本人的风险事件")
    parser.add_argument("--review-voice", action="store_true", help="开启报告语音问答，配置密钥后默认使用 DeepSeek")
    review_mode = parser.add_mutually_exclusive_group()
    review_mode.add_argument("--review-assistant", action="store_true", help="显式确认 DeepSeek 授权，支持临时输入密钥")
    review_mode.add_argument("--review-local", action="store_true", help="本次报告问答仅使用本地复盘")
    parser.add_argument("--review-context", action="store_true", help="兼容旧参数，报告问答默认携带最近两轮对话")
    parser.add_argument("--emotion", choices=EMOTION_TONES, help="为回放问答指定情绪；省略时读取问题中的明确自述")
    parser.add_argument("--export-answer-wav", action="store_true", help="在报告目录导出普通问答的离线中文播报")
    parser.add_argument("--deepseek", action="store_true", help="启用 DeepSeek 客户端，仍需单独授权")
    parser.add_argument("--live-dialogue", action="store_true", help="明确开启麦克风，使用本地唤醒词与流式识别")
    parser.add_argument("--dialogue-mic", type=int, help="实时问答使用的本地麦克风编号")
    parser.add_argument("--qa-driver-id", help="实时问答时，停车确认授权的驾驶员 ID")
    parser.add_argument("--cloud-qa", action="store_true", help="请求本次行程的云端问答授权")
    parser.add_argument("--cloud-asr", action="store_true", help="单独确认是否上传唤醒后的单句音频至 DeepSeek")
    parser.add_argument("--cloud-intent", action="store_true", help="单独确认是否上传本地未匹配的问句以识别意图")
    parser.add_argument("--cloud-vad", action="store_true", help="配合 --cloud-asr 使用语音活动检测判断句末")
    parser.add_argument("--cloud-report", action="store_true", help="报告生成后预览并单独确认云端摘要")
    args = parser.parse_args(argv)
    if args.review_context and (args.review_local or not (args.review_voice or args.review_chat)):
        parser.error("--review-context 需要启用报告问答")
    if args.enroll or args.calibrate or args.handover:
        if (args.calibrate or args.handover) and args.video:
            parser.error("现场校准和换驾需要摄像头，录像请使用 --enroll --video 演示")
        if args.handover and args.identity_db:
            parser.error("--handover 使用独立临时档案，不能指定正式身份库")
        if any((args.register, args.driver_review_out, args.review_report, args.review_voice, args.review_chat,
                args.ask, args.live_dialogue, args.cloud_qa, args.cloud_asr, args.cloud_intent, args.cloud_report,
                args.deepseek, args.memory_db, args.export_answer_wav, args.emotion, args.cpu_review,
                args.dialogue_mic is not None, args.qa_driver_id)):
            parser.error("驾驶员设置仅支持摄像头配置、模型、身份库或注册演示录像")
        if args.video and args.identity_db:
            parser.error("录像演示使用临时档案，不能指定正式身份库")
        return args
    if args.review_report:
        if not args.review_report.is_file() or not args.identity_db or not args.review_driver_id:
            parser.error("--review-report 需要已有报告、--identity-db 和 --review-driver-id")
        if not (args.review_chat or args.review_voice or args.ask):
            parser.error("请指定 --review-chat、--review-voice 或 --ask")
        if any((args.video, args.live_dialogue, args.driver_review_out, args.register, args.cloud_qa,
                args.cloud_asr, args.cloud_intent, args.cloud_report, args.export_answer_wav, args.show_ui,
                args.models, args.head_model, args.cpu_review, args.deepseek)):
            parser.error("历史报告复盘只支持报告问答选项")
    elif args.review_driver_id:
        parser.error("--review-driver-id 需要 --review-report")
    if (args.review_assistant or args.review_local) and not (args.review_voice or args.review_chat):
        parser.error("复盘模式需要 --review-voice 或 --review-chat")
    if args.cloud_vad and not args.cloud_asr:
        parser.error("--cloud-vad 需要 --cloud-asr")
    if args.register and not args.driver_review_out:
        parser.error("--register 需要 --driver-review-out")
    if args.driver_review_out or args.video or args.identity_db or args.live_dialogue or args.review_chat or args.review_voice or args.ask:
        if args.driver_review_out and not (args.video or args.live_dialogue):
            parser.error("--driver-review-out 需要 --video 或 --live-dialogue")
        if args.driver_review_out and not (args.register or args.identity_db):
            parser.error("--driver-review-out 需要 --register 或 --identity-db")
        if args.dialogue_mic is not None and (not (args.live_dialogue or args.review_voice) or args.dialogue_mic < 0):
            parser.error("--dialogue-mic 需要 --live-dialogue 或 --review-voice 和非负设备编号")
        if args.cloud_asr and not args.live_dialogue:
            parser.error("--cloud-asr 需要 --live-dialogue")
        if args.cloud_intent and not args.live_dialogue:
            parser.error("--cloud-intent 需要 --live-dialogue")
        if args.live_dialogue and (args.cloud_qa or args.cloud_asr or args.cloud_intent) and not args.qa_driver_id:
            parser.error("实时云端问答或语音识别需要 --qa-driver-id")
        if args.qa_driver_id and not (args.live_dialogue and (args.cloud_qa or args.cloud_asr or args.cloud_intent)):
            parser.error("--qa-driver-id 仅用于实时云端问答或语音识别")
        if args.identity_db and not args.identity_db.is_file():
            parser.error("--identity-db 需要已有文件")
        if args.cloud_qa and not (args.ask or args.live_dialogue):
            parser.error("--cloud-qa 需要至少一个 --ask")
        if (args.emotion or args.export_answer_wav) and not args.ask:
            parser.error("--emotion 和 --export-answer-wav 需要至少一个 --ask")
        if any(not 0 < len(q.strip()) <= 200 for q in args.ask):
            parser.error("--ask 必须含有 1 到 200 个字符")
    elif any((args.video, args.register, args.identity_db, args.memory_db, args.models, args.head_model,
              args.cpu_review, args.ask, args.review_chat, args.review_voice, args.emotion, args.export_answer_wav, args.deepseek,
              args.cloud_qa, args.cloud_asr, args.cloud_intent, args.cloud_report, args.live_dialogue, args.qa_driver_id,
              args.dialogue_mic is not None)):
        parser.error("请指定录像、驾驶员档案或明确的对话入口")
    return args


def confirm_cloud(notice):
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"{notice}\n输入 YES 确认，其他输入仅本地处理。").strip() == "YES"
    except EOFError:
        return False


def review_chat(session, assistant=None):
    if not sys.stdin.isatty() or not session.profile:
        return
    from personalization.driver_dialogue import DriverDialogueBridge

    bridge = DriverDialogueBridge(session, review=True, assistant=assistant, report_chat=assistant is not None)
    try:
        _read_review_questions(session, bridge)
    finally:
        bridge.close()


def _read_review_questions(session, bridge):
    from time import sleep
    from uuid import uuid4

    print("可询问本次行程的风险事件，直接回车结束。")
    while True:
        try:
            question = input("驾驶员 > ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not question:
            return
        if not bridge.report_chat and question in REVIEW_LABELS.values():
            question = f"为什么说我{question}？"
        if len(question) > 200:
            print("请将问题缩短到 200 个字以内。")
            continue
        key = bridge.submit_text({"user_id": session.profile["user_id"], "request_id": uuid4().hex, "text": question})
        if bridge.finished.is_set():
            return
        while (reply := bridge.poll_reply(key)) is None:
            sleep(.05)
        if reply["status"] != "completed":
            return
        print(reply["text"])


def review_dialogue(driver_session, args, params):
    from personalization.driver_dialogue import REVIEW_KEY_REQUIRED, REVIEW_NOTICE, configured_review_assistant, review_mode_message

    assistant = None
    if args.review_assistant and driver_session.profile and confirm_cloud(REVIEW_NOTICE):
        from interaction.deepseek import DeepSeekClient, local_api_key
        key = local_api_key()
        if not key:
            from getpass import getpass
            key = getpass("DeepSeek API key（仅本次使用，留空仅本地复盘）: ").strip()
        if key:
            assistant = DeepSeekClient(key)
        else:
            logger.warning(REVIEW_KEY_REQUIRED)
            return 1
    elif not args.review_assistant and not args.review_local and driver_session.profile:
        assistant = configured_review_assistant(params["interaction"])
        if assistant is None and params["interaction"].get("review_assistant_enabled", True):
            logger.warning(REVIEW_KEY_REQUIRED)
            return 1
    if args.review_chat:
        print(review_mode_message(assistant), flush=True)
        review_chat(driver_session, assistant)
    if args.review_voice:
        from personalization.driver_dialogue import run_report_voice
        if not driver_session.profile:
            logger.warning("没有已确认的驾驶员，无法开启报告语音问答")
            return 1
        try:
            config = params["interaction"]
            if args.dialogue_mic is not None:
                config = {**config, "dialogue": {**config.get("dialogue", {}), "microphone": args.dialogue_mic}}
            run_report_voice(driver_session, config, assistant=assistant, context=args.review_context)
        except KeyboardInterrupt:
            logger.info("已结束报告语音问答")
        except (RuntimeError, OSError, ValueError) as error:
            logger.error("报告语音问答失败：%s", error)
            return 1
    return 0


def main(argv: Sequence[str] | None = None, *, vehicle=None) -> int:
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

    if args.review_report:
        import sqlite3
        from personalization.yf_session import SavedReport

        try:
            report = SavedReport(args.review_report, args.identity_db, args.review_driver_id, args.memory_db)
            for question in args.ask:
                print(report.answer(question, emotion=args.emotion)["text"])
            return review_dialogue(report, args, params)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, AttributeError) as error:
            logger.error("历史报告读取失败：%s", error)
            return 1

    if not is_module_enabled("camera", params):
        logger.info("camera.enabled=false，跳过视频采集主循环")
        return 0

    ui_enabled = is_module_enabled("ui", params) or args.show_ui
    camera_cfg = get_module_config("camera", params)
    view: DebugView | None = None
    driver_session = None
    answers = []
    if args.video:
        camera_cfg.update(source=str(args.video.resolve()), video_loop=False)
    if args.identity_db:
        params["identity"] = {**get_module_config("identity", params), "enabled": True,
                              "database_path": str(args.identity_db.resolve())}
    if args.models:
        params["identity"] = {**get_module_config("identity", params), "model_dir": str(args.models.resolve())}
    if args.memory_db:
        params["storage"] = {**get_module_config("storage", params), "memory_db": str(args.memory_db.resolve())}
    if args.driver_review_out or args.live_dialogue or args.review_voice:
        risk = get_module_config("decision", params)
        params["decision"] = {**risk, "enabled": True,
                              "risk": {**get_module_config("risk", risk), "enabled": True}}
        voice = get_module_config("interaction", params)
        params["interaction"] = {**voice, "enabled": True,
                                 "dialogue": {**get_module_config("dialogue", voice), "enabled": args.live_dialogue}}
        if args.dialogue_mic is not None:
            params["interaction"]["dialogue"]["microphone"] = args.dialogue_mic
        params["interaction"]["dialogue"]["cloud_vad"] = args.cloud_vad
    if args.head_model:
        params["head_tracker"] = {**get_module_config("head_tracker", params),
                                  "enabled": True, "model_path": str(args.head_model.resolve())}
    if args.enroll or args.calibrate or args.handover:
        params["camera"] = camera_cfg
        if (args.calibrate or args.handover) and isinstance(camera_cfg.get("source"), str):
            logger.error("现场校准和换驾需要摄像头，请检查 camera.source")
            return 1
        try:
            if args.handover:
                from ui.handover import run_handover

                return run_handover(params, vehicle)
            from ui.enrollment import run_enrollment

            result = run_enrollment(params, vehicle, calibrate_only=args.calibrate)
        except (OSError, RuntimeError, ImportError) as error:
            logger.error("驾驶员设置无法打开，请检查 ui/requirements.txt 和本地模型。%s", error)
            return 1
        if isinstance(camera_cfg.get("source"), str) or result not in ("guest", "monitor"):
            return 0
        if result == "guest":
            params["identity"] = {"enabled": False}
            params["storage"] = {"enabled": False}
        else:
            # Reopen the saved gallery and recognize the driver on the first monitoring frame.
            params["identity"] = {**params["identity"], "enabled": True}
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
    speech_client = None
    if args.live_dialogue and args.cloud_asr and confirm_cloud(
        f"请在停车时确认驾驶员 {args.qa_driver_id} 本次行程的云端语音识别授权。"
        "每次唤醒后会向 DeepSeek 上传单句音频，可能包含背景声音。换驾或结束时失效。"
    ):
        from interaction.deepseek import DeepSeekClient, local_api_key

        key = local_api_key()
        if key:
            speech_client = DeepSeekClient(key)
        else:
            logger.warning("未配置 DeepSeek 密钥，使用本地语音识别")
    intent_grant = args.live_dialogue and args.cloud_intent and confirm_cloud(
        f"请在停车时确认驾驶员 {args.qa_driver_id} 的问句分类授权。"
        "本地未匹配的问句会将完整文字发送给 DeepSeek，可能包含个人信息。换驾或结束时失效。"
    )
    live_grant = None
    if args.live_dialogue and args.cloud_qa and confirm_cloud(
        f"请在停车时确认驾驶员 {args.qa_driver_id} 本次行程的普通问答授权。"
        "仅向 DeepSeek 发送问题意图、事件类别、粗略时间和依据类别，换驾或结束时失效。"
    ):
        live_grant = args.qa_driver_id
    try:
        with ExitStack() as stack:
            cam = stack.enter_context(CameraCapture(camera_cfg))
            if args.driver_review_out or is_module_enabled("storage", params):
                from identity.paths import DriverPaths
                from personalization.yf_session import YfDriverSession

                use_cloud = args.deepseek or args.cloud_qa or args.cloud_report or intent_grant
                if args.driver_review_out:
                    driver_session = YfDriverSession.open_video(
                        args.driver_review_out, DriverPaths.from_config(params).models,
                        args.register, args.identity_db, memory_db=args.memory_db, use_cloud=use_cloud,
                    )
                else:
                    driver_session = YfDriverSession.from_config(params, use_cloud=use_cloud)
                if driver_session is not None:
                    stack.callback(driver_session.close)
            pipeline = stack.enter_context(SmartDMSPipeline(
                params, intrinsics=cam.intrinsics, driver_session=driver_session, vehicle=vehicle,
            ))
            driver_session = pipeline.driver_session
            if driver_session is not None:
                driver_session.allow_vehicle_commands = cam.is_live_camera
            if driver_session is None and (args.ask or args.live_dialogue or args.review_chat or args.review_voice):
                raise RuntimeError("驾驶员会话不可用，请配置 storage.report_dir")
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
                    if speech_client and args.qa_driver_id == state["profile"]["user_id"]:
                        driver_session.authorize_transcription(args.qa_driver_id, speech_client)
                    speech_client = None
                    if intent_grant and args.qa_driver_id == state["profile"]["user_id"]:
                        driver_session.authorize_intent(args.qa_driver_id)
                    intent_grant = False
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
                answers = [None if question_intent(question) == "review" else
                           driver_session.answer(question, emotion=args.emotion) for question in args.ask]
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
        driver_session.report([a for a in answers if a and a["source"] != "discarded"],
                              risk_source="本地摄像头感知" if cam.is_live_camera else "本地录像感知")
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
        if any(a is None for a in answers):
            answers = [a if a is not None else driver_session.answer(q, emotion=args.emotion)
                       for q, a in zip(args.ask, answers)]
            driver_session.save_report_answers([a for a in answers if a["source"] != "discarded"])
        answers = [a for a in answers if a["source"] != "discarded"]
        logger.info("驾驶报告已保存到 %s", driver_session.directory / "trip_report.md")
        if (args.review_chat or args.review_voice) and review_dialogue(driver_session, args, params):
            return 1
        if args.export_answer_wav:
            from interaction.reply_speech import reply_wav

            try:
                for index, answer in enumerate(answers, start=1):
                    audio = reply_wav(answer["text"], tone=answer["tone"], rate=answer.get("rate", 0))
                    output = driver_session.directory / f"answer_{index:02d}.wav"
                    output.write_bytes(audio)
                    logger.info("中文问答音频已保存到 %s", output)
            except (OSError, RuntimeError, ValueError) as error:
                logger.error("普通问答音频导出失败：%s", error)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
