"""从项目根目录准备本地语音库。"""

from __future__ import annotations

import argparse
from pathlib import Path

from utils import get_logger, get_module_config, setup_logging

from . import VoiceManager


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart-DMS 本地语音库管理")
    commands = parser.add_subparsers(dest="command", required=True)
    default = commands.add_parser("create-default", help="生成并应用默认中文语音库")
    default.set_defaults(name="default")
    imported = commands.add_parser("import", help="导入并应用已有 WAV 语音库")
    imported.add_argument("name", help="语音库 ID")
    imported.add_argument("source", type=Path, help="包含 32 条 WAV 的文件夹")
    args = parser.parse_args()

    setup_logging()
    logger = get_logger(__name__)
    manager = None
    try:
        manager = VoiceManager(get_module_config("interaction"))
        if args.name not in manager.list_voice_libraries():
            logger.info("正在准备语音库 %s", args.name)
            if args.command == "create-default":
                manager.create_default_library().result()
            else:
                manager.import_voice_library(args.name, args.source).result()
        manager.select_voice_library(args.name)
        logger.info("当前语音库已应用：%s", manager.get_current_library())
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        logger.error("语音库准备失败：%s", error)
        return 1
    finally:
        if manager is not None:
            manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
