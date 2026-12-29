"""在仓库根目录运行 python -m ui.desktop。"""

from __future__ import annotations

import argparse
import signal

from utils import get_logger, is_module_enabled, load_env, load_params, setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart-DMS 本地客户端")
    parser.add_argument("--source", help="仅本次指定摄像头编号或本地视频路径")
    args = parser.parse_args()
    setup_logging(level="INFO")
    logger = get_logger(__name__)
    load_env()
    params = load_params()
    if not is_module_enabled("camera", params):
        logger.warning("camera.enabled=false，未开启视频采集")
        return 0
    if args.source is not None:
        params["camera"]["source"] = int(args.source) if args.source.isdecimal() else args.source
    try:
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtCore import QLocale
        from PyQt6.QtGui import QFont
        from qfluentwidgets import FluentTranslator, Theme, setTheme, setThemeColor
        from .window import MonitorWindow
    except ModuleNotFoundError as error:
        logger.error("缺少依赖 %s，请运行 python -m pip install -r ui/requirements.txt", error.name)
        return 1

    app = QApplication([])
    translator = FluentTranslator(QLocale(QLocale.Language.Chinese, QLocale.Country.China), app)
    app.installTranslator(translator)
    font = QFont()
    font.setFamilies(["Microsoft YaHei UI", "Segoe UI"])
    font.setPixelSize(14)
    app.setFont(font)
    setTheme(Theme.LIGHT, save=False)
    setThemeColor("#007A82")
    window = MonitorWindow(params)
    signal.signal(signal.SIGINT, lambda *_: window.close())
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
