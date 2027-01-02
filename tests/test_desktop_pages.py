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
        import cv2
        from identity.media import save_registration_photo
        from identity.paths import DriverPaths
        from ui.desktop.pages import DriverSummaryCard

        page = self.display(ProfilePage(None, self.params))
        self.assertFalse(self.db.exists())
        # Guest mode: top bar with both Register & Manage buttons + guest card
        self.assertTrue(page.top_card.isVisible())
        self.assertTrue(page.primary.isVisible())
        self.assertTrue(page.manage_button.isVisible())
        self.assertTrue(page.guest_card.isVisible())
        self.assertTrue(page.detail_view.isHidden())
        self.assertTrue(page.manage_view.isHidden())

        driver = self.register()
        paths = DriverPaths.from_config(self.params)
        photo_file = paths.photo_path(driver.user_id, f"{driver.user_id}.jpg")
        save_registration_photo(np.full((120, 160, 3), 180, dtype=np.uint8), photo_file)
        SQLiteIdentityRepository(self.db).save_profile_metadata(
            driver.user_id, extra_updates={"photo": photo_file.name, "wake_words": ["你好小安", "小智同学"]},
        )
        page.refresh_library()
        self.assertIn("(1)", page.manage_button.text())

        # Pending state keeps guest view with top actions available
        page.show_driver(None, pending=True)
        self.assertEqual("身份识别中", page.name.text())

        # Recognized driver: immediately displays personal profile AND keeps both Register & Manage buttons
        profile = SQLiteIdentityRepository(self.db).get_profile(driver.user_id).as_pipeline_mapping()
        profile.update(ear_base=.31, pitch_base=2, yaw_base=1, blink_rate_base=16,
                       calibration_version="3", calibration_source="perception")
        page.show_driver(profile)
        self.app.processEvents()
        self.assertTrue(page.top_card.isVisible())
        self.assertTrue(page.primary.isVisible())
        self.assertTrue(page.manage_button.isVisible())
        self.assertTrue(page.guest_card.isHidden())
        self.assertTrue(page.detail_view.isVisible())
        self.assertIs(page.name, page.display_name)
        self.assertEqual("0.310", page.values["ear"].text())
        self.assertIn("v3", page.values["source"].text())
        self.assertIn("16", page.values["blink"].text())
        self.assertEqual("已开启", page.values["learn"].text())
        self.assertEqual("已关闭", page.values["assist"].text())
        self.assertEqual("45%", page.values["seat"].text())
        self.assertIn("23", page.values["temperature"].text())
        self.assertEqual("你好小安、小智同学", page.values["wake_words"].text())

        # Photo is shown in detail photo box, while avatar stays default initial (distinct from photo)
        self.assertIsNotNone(page.photo_label.pixmap())
        self.assertFalse(page.photo_label.pixmap().isNull())
        self.assertTrue(page.avatar.isNull())
        self.assertTrue(page.clear_avatar_btn.isHidden())

        # Upload custom avatar file -> avatar becomes non-null image, separate from registration photo
        src_avatar = self.root / "custom_avatar.png"
        ok, encoded = cv2.imencode(".png", np.full((80, 100, 3), (40, 160, 220), dtype=np.uint8))
        self.assertTrue(ok)
        src_avatar.write_bytes(encoded.tobytes())
        updated_events = []
        page.profileUpdated.connect(updated_events.append)
        with patch("ui.desktop.pages.QFileDialog.getOpenFileName", return_value=(str(src_avatar), "")):
            page._upload_avatar()
        self.assertFalse(page.avatar.isNull())
        self.assertTrue(page.clear_avatar_btn.isVisible())
        self.assertEqual(1, len(updated_events))
        self.assertTrue(paths.resolve_avatar(updated_events[-1]).is_file())
        page._clear_avatar()
        self.assertTrue(page.avatar.isNull())
        self.assertIsNone(paths.resolve_avatar(updated_events[-1]))
        # Registration photo remains untouched after clearing avatar
        self.assertTrue(photo_file.is_file())

        # Manage existing profiles view: shows summary card with direct Edit & Delete buttons
        page.manage_button.click()
        self.app.processEvents()
        self.assertTrue(page.manage_view.isVisible())
        self.assertEqual(1, page.cards_layout.count())
        summary_card = page.cards_layout.itemAt(0).widget()
        self.assertIsInstance(summary_card, DriverSummaryCard)

        # Clicking Edit on summary card opens directly in edit mode with zero identity confirmation
        summary_card.edit_button.click()
        self.app.processEvents()
        self.assertTrue(page.detail_view.isVisible())
        self.assertTrue(page._editing)
        page.name_edit.setText("王小明")
        page.wake_edit.setText("小明你好")
        page.seat_edit.setText("60")
        page.temp_edit.setText("24")
        page.assist_edit.setChecked(True)
        page.learn_edit.setChecked(False)
        page._save_edit()
        reloaded = SQLiteIdentityRepository(self.db).get_profile(driver.user_id)
        self.assertEqual("王小明", reloaded.name)
        self.assertEqual(["小明你好"], reloaded.extra_params.get("wake_words"))
        self.assertEqual(60.0, reloaded.seat_position_pct)
        self.assertEqual(24.0, reloaded.cabin_temperature_c)
        self.assertTrue(reloaded.extra_params["post_alert_assist"])
        self.assertFalse(reloaded.extra_params["learn_baseline"])

        # Action signals: enroll (from both home and manage), recalibrate, delete (from manage card)
        actions, recalibrates, deletes = [], [], []
        page.setupRequested.connect(actions.append)
        page.recalibrateRequested.connect(recalibrates.append)
        page.profileDeleteRequested.connect(deletes.append)
        page.set_available(True, live=True)
        page.recalibrate_button.click()
        page.show_manage()
        page.manage_enroll_button.click()
        card_again = page.cards_layout.itemAt(0).widget()
        with patch("ui.desktop.pages.MessageBox.exec", return_value=True):
            card_again.delete_button.click()
        page.show_home()
        page.primary.click()
        self.assertEqual(["enroll", "enroll"], actions)
        self.assertEqual([driver.user_id], recalibrates)
        self.assertEqual([driver.user_id], deletes)
        page.set_available(True, live=False)
        self.assertFalse(page.primary.isEnabled())
        self.assertFalse(page.manage_enroll_button.isEnabled())
        self.assertFalse(page.recalibrate_button.isEnabled())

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
                        with patch(
                                "ui.desktop.window.run_enrollment_session", return_value=(None, None, None)) as setup:
                            window._request_setup("enroll")
                            setup.assert_called_once()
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

    def test_voice_review_waits_for_archive_and_releases_monitor_before_listening(self):
        from time import sleep

        from ui.desktop.worker import MonitorThread

        profile = self.register().as_pipeline_mapping()
        session = Mock(profile=profile)
        released, listening = ThreadEvent(), ThreadEvent()

        def monitor(worker):
            worker.report_path = self.file
            while not worker.isInterruptionRequested():
                sleep(.005)
            worker.archived = True
            worker.review_session = session
            released.set()

        def review(report, config, *, assistant, stop_requested, on_status):
            if released.is_set() and report is session and config["review_tts"]["engine"] == "moss":
                listening.set()
            while not stop_requested():
                sleep(.005)

        def wait_for(predicate):
            for _ in range(100):
                if predicate():
                    return
                QTest.qWait(10)
            self.fail("语音复盘状态切换超时")

        with (patch.object(MonitorThread, "run", monitor),
              patch("ui.desktop.window.MessageBox") as box,
              patch("personalization.driver_dialogue.configured_review_assistant", return_value=Mock()),
              patch("personalization.driver_dialogue.run_report_voice", side_effect=review)):
            window = MonitorWindow(self.params)
            try:
                window.timer.stop()
                wait_for(lambda: window.worker.report_path is not None)
                window.data = {"state": {}}
                window._present()
                self.assertFalse(window.report.voice.isEnabled())
                window.data = {"state": {"profile": profile}}
                window._present()
                box.return_value.exec.return_value = False
                window.report.voice.click()
                self.assertFalse(window.worker.isInterruptionRequested())
                box.return_value.exec.return_value = True
                window.report.voice.click()
                wait_for(listening.is_set)
                self.assertIsNone(window.worker)
                session.capture_report_question.assert_called_once_with(profile["user_id"])
                self.assertFalse(window.pause.isEnabled())
                self.assertEqual(window.report.voice.text(), "结束复盘")
                window.report.voice.click()
                wait_for(lambda: window.review_worker is None)
                self.assertTrue(window.pause.isEnabled())
                self.assertFalse(window.report.voice.isEnabled())
            finally:
                window.close()
                wait_for(lambda: window.worker is None and window.review_worker is None)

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
                self.assertTrue(session.set_wake_words(["小明你好"]))
                manager.set_wake_words.assert_called_with(["小明你好"])

    def test_window_sidebar_avatar_distinct_from_photo_and_wake_word_switch(self):
        import cv2
        from identity.media import save_avatar_file, save_registration_photo
        from identity.paths import DriverPaths

        driver = self.register()
        paths = DriverPaths.from_config(self.params)
        photo_file = paths.photo_path(driver.user_id, f"{driver.user_id}.jpg")
        save_registration_photo(np.full((120, 120, 3), 200, dtype=np.uint8), photo_file)
        repo = SQLiteIdentityRepository(self.db)
        updated = repo.save_profile_metadata(
            driver.user_id,
            extra_updates={"photo": photo_file.name, "wake_words": ["专属小安"]},
        )

        with patch.object(MonitorWindow, "_start"):
            window = MonitorWindow(self.params)
        self.addCleanup(window.close)
        manager = Mock()
        manager.get_dialogue_status.return_value = {"state": "IDLE"}
        manager.get_playback_status.return_value = {}
        voice_session = VoiceSession(True, None)
        with voice_session.attach(manager):
            window.voice.bind(voice_session)
            window._display_driver({"profile": updated.as_pipeline_mapping()})
            # Sidebar avatar does NOT show the camera registration photo
            self.assertTrue(window.account.avatar.isNull())
            manager.set_wake_words.assert_called_with(["专属小安"])

            # Uploading an avatar updates sidebar avatar
            src = self.root / "up.png"
            _, encoded = cv2.imencode(".png", np.full((64, 64, 3), (20, 120, 180), dtype=np.uint8))
            src.write_bytes(encoded.tobytes())
            avatar_dest = paths.avatar_path(driver.user_id, f"{driver.user_id}.png")
            save_avatar_file(src, avatar_dest)
            with_avatar = repo.save_profile_metadata(driver.user_id, extra_updates={"avatar": avatar_dest.name})
            window._display_driver({"profile": with_avatar.as_pipeline_mapping()})
            self.assertFalse(window.account.avatar.isNull())

            # Returning to guest restores default wake words and clears custom sidebar avatar
            window._display_driver({})
            self.assertTrue(window.account.avatar.isNull())
            manager.set_wake_words.assert_called_with(list(window._default_wake_words))

            # Duplicate face result navigates directly to existing profile detail
            with patch("ui.desktop.window.run_enrollment_session", return_value=("existing", None, driver.user_id)):
                window._request_setup("enroll")
            self.assertEqual(1, window.page)
            self.assertFalse(window.profile.detail_view.isHidden())
            self.assertEqual(driver.user_id, window.profile._selected_id)

            # Deleting profile removes DB record, registration photo and uploaded avatar
            window._request_delete_profile(driver.user_id)
            self.assertIsNone(repo.get_profile(driver.user_id))
            self.assertFalse(photo_file.exists())
            self.assertFalse(avatar_dest.exists())
            self.assertFalse(window.profile.list_view.isHidden())

    def test_enrollment_auto_countdown_duplicate_and_two_step_save(self):
        import cv2
        from identity.model import FaceObservation
        from identity.paths import DriverPaths
        from ui.enrollment import COUNTDOWN_SECONDS, EnrollmentView

        template_a = np.eye(1, 128, dtype=np.float32)[0]
        template_b = np.eye(2, 128, dtype=np.float32)[1]
        current_vec = {"vec": template_a}
        frame_bgr = np.full((240, 320, 3), 120, dtype=np.uint8)

        class FakeEncoder:
            def __init__(self, _models):
                pass

            def analyze(self, frame):
                face = np.array([80, 40, 120, 120] + [0] * 11, dtype=np.float32)
                return FaceObservation("embedded", (face,), 1.0, None, current_vec["vec"])

            def cosine(self, a, b):
                return float(np.dot(a, b))

        class FakeCamera:
            intrinsics = None
            is_running = True

            def __init__(self, _cfg):
                self._t = 0.0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.is_running = False

            def stop(self):
                self.is_running = False

            def read(self, timeout=0.015):
                self._t += 0.25
                return 1, self._t, frame_bgr

        class FakeHead:
            def __init__(self, *args, **kwargs):
                pass

            def run(self, frame, timestamp_ms=0):
                return {"detected": True, "other_face_bboxes": [], "landmarks_2d": None,
                        "euler_angles": {"pitch": 2.0, "yaw": -1.0, "roll": 0.0}}

            def close(self):
                pass

        class FakeEyes:
            def __init__(self, *args, **kwargs):
                pass

            def measure(self, landmarks, gaze, timestamp):
                return {"eyes_closed": False, "eye_occluded": False, "ear_avg": 0.30}

        # Pre-register driver A so duplicate detection triggers first
        existing = self.register()
        SQLiteIdentityRepository(self.db).register(existing, TEMPLATE_ID, [template_a], replace=True)

        with patch("ui.enrollment.FaceEncoder", FakeEncoder), \
                patch("ui.enrollment.CameraCapture", FakeCamera), \
                patch("ui.enrollment.HeadTracker", FakeHead), \
                patch("ui.enrollment.EyeState", FakeEyes):
            view = EnrollmentView(self.params)
            self.addCleanup(view.close)
            view._open_camera_and_start()
            view.capture_timer.stop()

            # 1) Same face as existing driver -> duplicate prompt + view existing button
            view.update_camera()
            self.assertEqual("duplicate", view.stage)
            self.assertEqual(existing.user_id, view.existing_profile_id)
            self.assertIn("已有档案", view.message.text())

            # 2) New driver B -> auto countdown -> calibration -> Step 2 preferences
            current_vec["vec"] = template_b
            view._resume_detecting()
            view.capture_timer.stop()
            view.update_camera()
            self.assertEqual("countdown", view.stage)
            view._countdown_started -= COUNTDOWN_SECONDS + 0.1
            view.update_camera()
            self.assertEqual("calibrating", view.stage)
            for _ in range(22):
                if view.stage != "calibrating":
                    break
                view.update_camera()
            self.assertTrue(hasattr(view, "wake_input"))
            self.assertTrue(hasattr(view, "name"))

            # 3) No checkboxes in registration Step 2; fill options + upload avatar -> save
            from qfluentwidgets import CheckBox
            self.assertEqual([], view.findChildren(CheckBox))
            src = self.root / "enroll_avatar.png"
            _, encoded = cv2.imencode(".png", np.full((64, 64, 3), (80, 180, 90), dtype=np.uint8))
            src.write_bytes(encoded.tobytes())
            view.avatar_source = src
            view.name.setText("李四")
            view.wake_input.setText("你好小李")
            view.seat.setText("55")
            view.temperature.setText("22")
            view.save()

            self.assertEqual("monitor", view.result_code)
            self.assertIsNotNone(view.saved_profile)
            paths = DriverPaths.from_config(self.params)
            self.assertEqual("李四", view.saved_profile.name)
            self.assertEqual(["你好小李"], view.saved_profile.extra_params.get("wake_words"))
            self.assertTrue(paths.resolve_photo(view.saved_profile).is_file())
            self.assertTrue(paths.resolve_avatar(view.saved_profile).is_file())
            self.assertNotEqual(paths.resolve_photo(view.saved_profile), paths.resolve_avatar(view.saved_profile))

            # 4) Recalibrating a chosen profile works directly without requiring prior identity match
            current_vec["vec"] = np.eye(3, 128, dtype=np.float32)[2]
            recal = EnrollmentView(self.params, calibrate_only=True, target_user_id=existing.user_id)
            self.addCleanup(recal.close)
            recal._open_camera_and_start()
            recal.capture_timer.stop()
            recal.update_camera()
            self.assertEqual("countdown", recal.stage)
            recal._countdown_started -= COUNTDOWN_SECONDS + 0.1
            recal.update_camera()
            self.assertEqual("calibrating", recal.stage)
            for _ in range(22):
                if recal.stage != "calibrating":
                    break
                recal.update_camera()
            self.assertEqual("monitor", recal.result_code)
            self.assertIsNotNone(SQLiteIdentityRepository(self.db).get_profile(existing.user_id).calibration.ear_base)
