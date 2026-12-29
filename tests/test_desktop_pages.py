"""Qt page contracts with temporary local data and no capture or network devices."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event as ThreadEvent, get_ident
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from qfluentwidgets import SettingCardGroup

from identity import DriverProfile, SQLiteIdentityRepository
from identity.model import TEMPLATE_ID
from identity.service import IdentityResult
from personalization.yf_session import YfDriverSession
from ui.desktop.pages import ProfilePage, ReportPage, SettingsPage
from ui.desktop.session import Event, Session
from ui.desktop.voice import VoiceSession
from ui.desktop.window import MonitorWindow
from utils import load_params


BASIS = {"rule": "duration", "observation": "phone_use", "duration_sec": 3, "threshold_sec": 1.5}


class DesktopPagesTests(unittest.TestCase):
    # Keep one QApplication alive across suites. Fluent's global theme is owned by the first instance.
    app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "drivers.sqlite3"
        self.memory = self.root / "memory.sqlite3"
        self.params = load_params()
        self.params["identity"]["database_path"] = str(self.db)
        self.params["storage"].update(report_dir=str(self.root), memory_db=str(self.memory))
        self.file = self.root / "2026-01-01" / "trip_report.json"
        self.file.parent.mkdir()

    def display(self, widget):
        self.addCleanup(widget.close)
        widget.resize(910, 492)
        widget.show()
        QTest.qWait(25)
        return widget

    def register(self):
        repo = SQLiteIdentityRepository(self.db)
        profile = DriverProfile("A", "测试驾驶员", "calm", extra_params={"learn_baseline": True,
                                "post_alert_assist": False}, seat_position_pct=45, cabin_temperature_c=23)
        repo.register(profile, TEMPLATE_ID, [np.ones(128, dtype=np.float32)])
        return profile

    def test_profile_states(self):
        page = self.display(ProfilePage(None, self.params))
        self.assertFalse(self.db.exists())
        self.assertTrue(page.guest_group.isVisible())
        self.assertTrue(page.driver_section.isHidden())
        self.assertEqual("enroll", page.action)
        page.nickname_input.setText("临时昵称")
        page.apply_nickname()
        self.assertEqual("临时昵称", page.name.text())
        driver = self.register()
        page.show_driver(None, pending=True)
        self.assertEqual("", page.nickname)
        self.assertTrue(page.guest_group.isHidden())
        self.assertTrue(page.library.isVisible())
        self.assertIn("1 位", page.library_hint.text())
        self.assertNotIn(driver.name, page.library_hint.text())
        profile = driver.as_pipeline_mapping()
        profile.update(ear_base=.31, pitch_base=2, yaw_base=1, blink_rate_base=16,
                       calibration_version="3", calibration_source="perception")
        page.show_driver(profile)
        self.app.processEvents()
        self.assertTrue(page.guest_section.isHidden())
        self.assertTrue(page.driver_section.isVisible())
        self.assertEqual("calibrate", page.action)
        self.assertIs(page.name, page.display_name)
        self.assertEqual("0.310", page.values["ear"].text())
        self.assertIn("v3", page.values["source"].text())
        self.assertIn("16", page.values["blink"].text())
        self.assertEqual("已开启", page.values["learn"].text())
        self.assertEqual("已关闭", page.values["assist"].text())
        self.assertEqual("45%", page.values["seat"].text())
        self.assertIn("23", page.values["temperature"].text())
        actions = []
        page.setupRequested.connect(actions.append)
        page.set_available(True, live=True)
        page.primary.click()
        page.manage.click()
        page.show_driver(None)
        page.primary.click()
        self.assertEqual(["calibrate", "manage", "enroll"], actions)
        page.set_available(True, live=False)
        self.assertFalse(page.primary.isEnabled())

    def test_live_decision_keeps_basis_for_event_notification(self):
        session = Session()
        state = dict(timestamp=10, behaviors=[dict(label="phone_use", duration_sec=3)],
                     active_events=[dict(type="phone_use", level=2, decision_basis=BASIS)])
        session.update(state)
        state.update(timestamp=11, active_events=[])
        session.update(state)
        event = session.events[0]
        self.assertEqual(BASIS, event.basis)
        self.assertTrue(event.severe)

    def test_trip_index_filters_cards_and_confirmed_delete(self):
        from time import time
        from ui.desktop.history import TripCard

        page = self.display(ReportPage(None, self.params))
        self.assertTrue(page.empty.isVisible())
        self.file.write_text(json.dumps({
            "trip_id": "demo", "started_at": time() - 12 * 86400, "driver_names": {"abc": "测试驾驶员"},
            "episodes": [{"type": "phone_use", "peak_level": 2, "decision_basis": BASIS}],
        }), encoding="utf-8")
        other = self.root / "guest" / self.file.name
        other.parent.mkdir()
        other.write_text('{"episodes":[]}', encoding="utf-8")
        invalid = self.root / "broken" / self.file.name
        invalid.parent.mkdir()
        for value in ("{", "[]", '{"episodes":[null]}', '{"episodes":[{"type":[]}]}'):
            invalid.write_text(value, "utf-8")
            page.scan()
            self.assertEqual([other, self.file], list(page.entries))
        for text in ("demo", "驾驶员", "ABC", "使用手机", "phone_use"):
            page.search.setText(text)
            self.assertEqual(1, page.cards.count())
        page.period.setCurrentIndex(2)
        self.assertTrue(page.reset.isVisible())
        page.reset.click()
        self.assertEqual(2, page.cards.count())
        for index, count in enumerate([2, 1, 1, 2]):
            page.period.setCurrentIndex(index)
            self.assertEqual(count, page.cards.count())
        for index, count in enumerate([2, 1, 1, 1]):
            page.risk.setCurrentIndex(index)
            self.assertEqual(count, page.cards.count())
        page.reset_filters()
        page.driver.setCurrentIndex(page.driver.findData("abc"))
        self.assertEqual(1, page.cards.count())
        card = page.cards.itemAt(0).widget()
        self.assertIsInstance(card, TripCard)
        card.clicked.emit()
        self.assertIs(page.currentWidget(), page.reader)
        self.assertIn("使用手机", page.document.toPlainText())
        self.assertIn("1.5", page.document.toPlainText())
        page.back.click()
        self.assertIs(page.currentWidget(), page.list_view)
        with patch("ui.desktop.history.MessageBox.exec", side_effect=[False, True]):
            page.delete_trip(self.file)
            self.assertTrue(self.file.exists())
            page.cards.itemAt(0).widget().remove.click()
        self.assertFalse(self.file.parent.exists())
        self.assertTrue(other.exists())
        self.assertTrue(invalid.exists())

    def test_stored_metrics_only_include_valid_samples_and_keep_summary(self):
        profile = self.register()
        session = YfDriverSession(self.file.parent, lambda _: IdentityResult("matched", profile, (), 1, 0),
                                  source="synthetic", memory_db=self.memory)
        try:
            for index, (zone, valid) in enumerate((("road_ahead", True), ("center_console", True), ("unknown", False))):
                phase, current = session.identify(None, index)
                state = dict(timestamp=index, frame_id=index + 1, phase=phase, profile=current,
                             eye_gaze={"gaze_target": zone, "gaze_valid": valid},
                             fatigue=dict(fatigue_level=index, fatigue_score=20 * index,
                                          quality={"data_valid": valid, "valid_observation_sec": index},
                                          metrics={"perclos_60s": .1, "blink_rate": 20,
                                                   "current_eye_closure_sec": 0, "max_eye_closure_sec_10s": .75}),
                             behaviors=[], behavior_observation={"state": "observed"})
                session.prepare_event(state, None)
                session.record_frame(state, None)
        finally:
            session.close()
        report = session.report()
        self.assertLessEqual(report["started_at"], report["ended_at"])
        self.assertEqual({"A": "测试驾驶员"}, report["driver_names"])
        self.assertEqual({}, report["event_counts_by_type"])
        stats = report["fatigue_stats"]
        self.assertEqual({"0": 1, "1": 1}, stats["level_frames"])
        self.assertEqual((2, 10, 20), (stats["valid_frames"], stats["avg_score"], stats["max_score"]))
        self.assertEqual(.1, stats["avg_perclos"])
        self.assertEqual(20, stats["avg_blink_rate"])
        self.assertEqual(.75, stats["max_eye_closure_sec"])
        self.assertEqual(1, stats["valid_eye_seconds"])
        gaze = report["gaze_stats"]
        self.assertEqual((2, 1, 1), (gaze["valid_frames"], gaze["road_ahead_frames"], gaze["off_road_frames"]))
        report["ai_report"] = {"source": "local", "overview": "保留"}
        self.file.write_text(json.dumps(report), "utf-8")
        self.assertEqual(report["ai_report"], session.report()["ai_report"])

    def test_model_priority_and_placeholders(self):
        from ui.desktop.report_ai import configuration

        values = {"LLM_API_KEY": "key", "LLM_MODEL": "your-model-id",
                  "LLM_BASE_URL": "https://example.invalid/v1", "DEEPSEEK_API_KEY": "fallback"}
        with patch.dict("os.environ", {}, clear=True), patch("ui.desktop.report_ai.dotenv_values", return_value=values):
            self.assertEqual(("fallback", "https://api.deepseek.com/chat/completions", "deepseek-chat"), configuration())
            with patch.dict("os.environ", {"LLM_MODEL": "demo", "LLM_BASE_URL": "https://unit.test/v1/"}):
                self.assertEqual(("key", "https://unit.test/v1/chat/completions", "demo"), configuration())
            values["DEEPSEEK_API_KEY"] = ""
            self.assertIsNone(configuration())

    def test_report_metrics_legacy_and_pdf(self):
        from ui.desktop.report_document import export_pdf

        data = {"episodes": [], "fatigue_levels": {"-1": 4}, "deepseek_summary": "原有总结",
                "delivery": {"handoff_count": 5, "failed_count": 1}}
        self.file.write_text(json.dumps(data), "utf-8")
        page = self.display(ReportPage(None, self.params))
        page.open_trip(self.file)
        text = page.document.toPlainText()
        for phrase in ("原有总结", "5 / 1", "— / —", "未记录风险事件"):
            self.assertIn(phrase, text)
        data.update(duration_sec=238, fatigue_stats=dict(avg_score=14, max_score=36, avg_perclos=.13,
                    max_perclos=.16, avg_blink_rate=19, max_eye_closure_sec=1.5, level_frames={"1": 2}),
                    gaze_stats=dict(valid_frames=4, road_ahead_frames=3), risk_frames={"0": 3, "1": 1})
        self.file.write_text(json.dumps(data), "utf-8")
        page.open_trip(self.file)
        QTest.qWait(40)
        text = page.document.toPlainText()
        for phrase in ("14.0 / 36.0", "75.0%", "13.0%", "1.50 秒", "轻度", "00:03:58"):
            self.assertIn(phrase, text)
        self.assertLessEqual(page.document.horizontalScrollBar().maximum(), 2)
        target = self.root / "review.pdf"
        export_pdf(page.entries[self.file], target)
        self.assertTrue(target.read_bytes().startswith(b"%PDF-"))
        self.assertGreater(target.stat().st_size, 2048)
        from PyQt6.QtCore import QBuffer, QIODevice
        from PyQt6.QtPdf import QPdfDocument
        from PyQt6.QtGui import QFontDatabase

        if "Microsoft YaHei UI" in QFontDatabase.families():
            data["episodes"] = [dict(type="phone_use", peak_level=2, start_sec=i, end_sec=i + 2,
                                     decision_basis=BASIS) for i in range(55)]
            self.file.write_text(json.dumps(data), "utf-8")
            page.open_trip(self.file)
            export_pdf(page.entries[self.file], target)
            buffer = QBuffer()
            buffer.setData(target.read_bytes())
            buffer.open(QIODevice.OpenModeFlag.ReadOnly)
            pdf = QPdfDocument(None)
            pdf.load(buffer)
            QTest.qWait(100)
            self.assertGreater(pdf.pageCount(), 1)
            self.assertIn("行程安全复盘报告", pdf.getAllText(0).text())
            self.assertIn("原有总结", pdf.getAllText(pdf.pageCount() - 1).text())
            pdf.close()

    def test_report_summary_cloud_fallback_and_cancellation(self):
        from ui.desktop.report_ai import SECTIONS, generate_summary

        def wait_for_summary():
            for _ in range(100):
                QTest.qWait(20)
                if page.pending is None:
                    return json.loads(self.file.read_text("utf-8"))["ai_report"]
            self.fail("总结任务未完成")

        data = dict(episodes=[dict(type="phone_use", peak_level=2)], extra="keep", driver_names={"A": "测试驾驶员"})
        self.file.write_text(json.dumps(data), "utf-8")
        page = self.display(ReportPage(None, self.params))
        page.open_trip(self.file)
        with patch("ui.desktop.report_ai.configuration", return_value=None):
            page.generate.click()
            local = wait_for_summary()
            self.assertEqual("local", local["source"])
            self.assertIn("手机", local["advice"])
        reply = {key: title + "示例" for key, title in SECTIONS.items()}
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": json.dumps(reply)}}]}
        with patch.dict("os.environ", {"LLM_API_KEY": "unit", "LLM_BASE_URL": "https://unit.test/v1",
                                      "LLM_MODEL": "unit-model"}), patch(
                "ui.desktop.report_ai.httpx.AsyncClient.post", return_value=response) as post:
            page.generate.click()
            cloud = wait_for_summary()
            self.assertEqual("cloud", cloud["source"])
            self.assertEqual("unit-model", cloud["model"])
            self.assertEqual("https://unit.test/v1/chat/completions", post.call_args.args[0])
            self.assertNotIn("测试驾驶员", post.call_args.kwargs["json"]["messages"][1]["content"])
            post.side_effect = OSError("offline")
            self.assertEqual("local", generate_summary(page.entries[self.file], ThreadEvent())["source"])
        self.assertEqual("keep", json.loads(self.file.read_text("utf-8"))["extra"])
        self.assertIn("AI 生成", page.document.toPlainText())
        page.show_list()
        page.open_trip(self.file)
        self.assertIn(reply["overview"], page.document.toPlainText())
        started, release = ThreadEvent(), ThreadEvent()
        main = get_ident()

        def blocked(trip, token):
            self.assertNotEqual(main, get_ident())
            started.set()
            release.wait(3)
            return local

        with patch("ui.desktop.history.generate_summary", side_effect=blocked):
            page.generate.click()
            try:
                self.assertTrue(started.wait(1))
                token = page.pending
                page.back.click()
                self.assertTrue(token.is_set())
                self.assertIsNone(page.pending)
            finally:
                release.set()
            QTest.qWait(50)
        self.assertEqual(cloud, json.loads(self.file.read_text("utf-8"))["ai_report"])

    def test_module_dependencies_and_handover(self):
        settings = self.display(SettingsPage(None, self.params))
        self.assertEqual(4, len(settings.findChildren(SettingCardGroup)))
        modules = settings.modules
        self.assertEqual(9, len(modules))
        for group in settings.findChildren(SettingCardGroup):
            self.assertGreater(group.height(), 0)
        groups = sorted(settings.findChildren(SettingCardGroup), key=lambda card: card.y())
        for above, below in zip(groups, groups[1:]):
            self.assertLess(above.geometry().bottom(), below.y())
        self.assertFalse(settings.apply_modules.isEnabled())
        modules["head_tracker"].setChecked(False)
        self.assertFalse(modules["eye_tracker"].isEnabled())
        self.assertFalse(modules["gaze_enabled"].isEnabled())
        modules["head_tracker"].setChecked(True)
        modules["eye_tracker"].setChecked(False)
        self.assertFalse(modules["gaze_enabled"].isEnabled())
        modules["interaction"].setChecked(False)
        self.assertFalse(settings._selection()["post_alert_assist"])
        self.assertTrue(settings.apply_modules.isEnabled())
        for enabled, live in ((False, True), (True, False), (True, True)):
            settings.set_handover_available(enabled, live=live)
            self.assertEqual(enabled and live, settings.handover.isEnabled())

    def test_stop_and_start_close_real_trips_and_release_camera(self):
        class Camera:
            intrinsics = None
            is_live_camera = True

            def __init__(self, config):
                self.index = 0
                self.released = False
                cameras.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.released = True

            def read(self):
                from time import sleep
                sleep(.01)
                self.index += 1
                return self.index, self.index / 10, np.zeros((90, 160, 3), np.uint8)

        def wait_until(predicate):
            for _ in range(150):
                if predicate():
                    return
                QTest.qWait(20)
            self.fail(window.message)

        cameras = []
        for key in ("head_tracker", "eye_tracker", "behavior_tracker", "interaction", "identity"):
            self.params[key]["enabled"] = False
        self.params["storage"]["enabled"] = True
        with patch("ui.desktop.worker.CameraCapture", Camera):
            window = MonitorWindow(self.params)
            window.show()
            try:
                window.dashboard.reportRequested.emit()
                wait_until(lambda: window.page == 2)
                for button in (window.report.archive, window.titleBar.archive):
                    wait_until(button.isEnabled)
                    previous = window.worker
                    button.click()
                    self.assertFalse(window.titleBar.archive.isEnabled())
                    self.assertFalse(window.report.archive.isEnabled())
                    wait_until(lambda: window.worker is not previous and window.report.archive.isEnabled())
                    self.assertTrue(cameras[-2].released)
                    self.assertEqual(2, window.page)
                    self.assertEqual(0, window.report.currentIndex())
                    self.assertEqual(len(cameras) - 1, len(window.report.entries))
                    latest = next(iter(window.report.entries))
                    self.assertTrue(latest.with_suffix(".md").exists())
                    self.assertIn("fatigue_stats", window.report.entries[latest]["data"])
                window.navigate(0)
                QTest.qWait(300)
                for i in range(2):
                    wait_until(lambda: window.pause.isEnabled() and window.worker is not None)
                    self.assertEqual(window.pause.text(), "监测中")
                    self.assertEqual(len(cameras), i + 3)
                    window.pause.click()
                    self.assertTrue(window.stopping)
                    self.assertFalse(window.pause.isEnabled())
                    self.assertTrue(window.worker.isInterruptionRequested() or window.worker.isFinished())
                    wait_until(lambda: window.worker is None)
                    self.assertTrue(cameras[i + 2].released)
                    self.assertEqual(window.data, {})
                    self.assertIsNone(window._source_size)
                    self.assertEqual(window.name, "访客模式")
                    self.assertEqual(window.pause.text(), "开始监测")
                    self.assertTrue(window.pause.isEnabled())
                    self.assertTrue(window.source_button.isEnabledTo(window.tools.tray))
                    self.assertFalse(window.report.archive.isEnabled())
                    reports = list(self.root.glob("trip-*/trip_report.json"))
                    self.assertEqual(len(reports), i + 3)
                    self.assertEqual(len(window.report.entries), i + 3)
                    self.assertTrue(all(path.with_suffix(".md").exists() for path in reports))
                    if not i:
                        with patch("ui.desktop.window.MessageBox") as box, patch(
                                "ui.desktop.window.run_enrollment", return_value=None):
                            window._request_setup("manage")
                            box.assert_not_called()
                            self.assertIsNone(window.worker)
                        from PyQt6.QtCore import Qt
                        QTest.keyClick(window, Qt.Key.Key_Space)
                        self.assertIsNotNone(window.worker)
                        self.assertFalse(window.data)
                trip_ids = {json.loads(path.read_text("utf-8"))["trip_id"] for path in reports}
                self.assertEqual(len(trip_ids), 4)
            finally:
                window.close()
                wait_until(lambda: window.worker is None)

    def test_window_navigation_and_restart(self):
        with patch.object(MonitorWindow, "_start"):
            window = MonitorWindow(self.params)
        self.addCleanup(window.close)
        window.resize(960, 540)
        window.show()
        window._display_driver({"profile": self.register().as_pipeline_mapping()})
        for index in (1, 2, 3, 0):
            window.navigate(index)
            QTest.qWait(300)
            self.assertEqual(index, window.page)
            current = window.pages[index]
            self.assertGreater(current.height(), 0)
            if index in (1, 3):
                self.assertLessEqual(current.widget().width(), current.viewport().width())
        self.assertFalse(window.titleBar.archive.isEnabled())
        self.assertFalse(window.report.archive.isEnabled())
        worker = Mock(report_path=self.file)
        worker.isRunning.return_value = True
        with patch.object(window, "worker", worker):
            window.data = {"state": {}}
            window.params["storage"]["enabled"] = False
            window._present()
            self.assertFalse(window.titleBar.archive.isEnabled())
            self.assertFalse(window.report.archive.isEnabled())
            window.params["storage"]["enabled"] = True
            window.guest = True
            window._present()
            self.assertFalse(window.titleBar.archive.isEnabled())
            window.guest = False
            window.data = {}
            window._present()
            self.assertFalse(window.titleBar.archive.isEnabled())
        event = Event(100, "phone_use", 3, True, BASIS)
        with patch("ui.desktop.window.InfoBar.info") as info:
            window.dashboard.eventRequested.emit(event)
            self.assertIn("1.5", info.call_args.args[1])
            self.assertEqual(0, window.page)
        window.dashboard.reportRequested.emit()
        QTest.qWait(300)
        self.assertEqual(2, window.page)
        self.assertEqual(0, window.report.currentIndex())
        self.assertFalse(window.report.archive.geometry().intersects(window.report.refresh_button.geometry()))
        with patch.object(window, "restart") as restart:
            window.settings.modules["decision"].setChecked(False)
            window.settings.modules["identity"].setChecked(False)
            window.settings.modules["storage"].setChecked(False)
            window.settings.modules["post_alert_assist"].setChecked(False)
            window.settings.apply_modules.click()
            restart.assert_called_once_with(window.source)
            self.assertFalse(window.risk_enabled)
            self.assertFalse(window.params["interaction"]["post_alert_assist"])
            for name in ("decision", "identity", "storage"):
                self.assertFalse(window.params[name]["enabled"])
        with patch.object(window, "_request_setup") as request:
            window._setup_available(True, live=True)
            window.settings.handover.click()
            request.assert_called_once_with("handover")

    def test_voice_modes_and_preview(self):
        manager = Mock()
        manager.get_dialogue_status.return_value = {"state": "STOPPED"}
        manager.get_playback_status.return_value = {}
        for bridge, pipeline, mode in ((None, None, "仅语音识别"), (Mock(), None, "大模型助手"),
                                       (None, Mock(), "个性化助手")):
            session = VoiceSession(True, bridge)
            with session.attach(manager, pipeline=pipeline):
                self.assertEqual(mode, session.read().mode)
                session.preview("calm")
                manager.play_llm_text.assert_called()
