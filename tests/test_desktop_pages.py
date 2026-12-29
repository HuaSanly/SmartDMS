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

from decision import RiskDecision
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

    def test_live_decision_and_selection_follow_new_rows(self):
        session = Session()
        state = dict(timestamp=10, behaviors=[dict(label="phone_use", duration_sec=3)],
                     active_events=[dict(type="phone_use", level=2, decision_basis=BASIS)])
        session.update(state)
        state.update(timestamp=11, active_events=[])
        session.update(state)
        event = session.events[0]
        self.assertEqual(BASIS, event.basis)
        page = self.display(ReportPage(None, self.params))
        page.refresh((event,), 1)
        page.tabs.setCurrentItem("history")
        page.filter.setCurrentItem("severe")
        page.locate(event)
        self.assertEqual("live", page.tabs.currentRouteKey())
        self.assertIn("1.5", page.detail.text())
        page.refresh((Event(12, "eating", 1), event), 2)
        self.assertEqual(1, page.table.currentRow())
        self.assertIn("1.5", page.detail.text())
        page.refresh((), 0)
        self.assertIn("点击", page.detail.text())

    def test_history_invalid_and_guest_review(self):
        self.file.write_text(json.dumps({
            "trip_id": "sample", "episodes": [{"report_number": 1, "type": "phone_use",
            "peak_level": 2, "decision_basis": BASIS}], "delivery": {"handoff_count": 5, "failed_count": 1},
        }), encoding="utf-8")
        bad = self.root / "broken" / self.file.name
        bad.parent.mkdir()
        bad.write_text("{", encoding="utf-8")
        page = self.display(ReportPage(None, self.params))
        page.tabs.setCurrentItem("history")
        history = page.history
        self.assertEqual(1, history.trips.count())
        self.assertFalse(history.load_report(bad))
        for payload in ([], {"episodes": [None]}, {"episodes": [{"type": []}]}):
            bad.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(history.load_report(bad))
        self.assertTrue(history.load_report(self.file))
        self.assertIn("5 次", history.summary.text())
        self.assertIn("使用手机", history.table.item(0, 1).text())
        self.assertIn("1.5", history.table.item(0, 3).text())
        self.assertFalse(history.cloud.isEnabled())
        for i, button in enumerate(history.questions):
            button.click()
            self.assertIn("1.5" if i < 2 else "1 条", history.answer.text())
        QTest.qWait(60)
        self.assertGreater(history.answer.visibleRegion().boundingRect().height(), 0)
        self.assertEqual(0, history.table.horizontalScrollBar().maximum())
        self.assertFalse(self.db.exists())

    def test_verified_memory_and_cloud_revocation(self):
        profile = self.register()
        driver = YfDriverSession(self.file.parent, lambda _: IdentityResult(
            "matched", profile, (), 1, 0), source="synthetic", gallery_key=str(self.db), memory_db=self.memory)
        try:
            phase, loaded = driver.identify(None, 0.)
            state = dict(timestamp=0., frame_id=1, phase=phase, profile=loaded,
                         fatigue={"fatigue_level": 2, "quality": {"data_valid": True}}, behaviors=[],
                         behavior_observation={"state": "observed"})
            result = RiskDecision().evaluate(state)
            state.update(result)
            driver.prepare_event(state, result)
            driver.record_frame(state, None)
        finally:
            driver.close()
        driver.report()
        page = self.display(ReportPage(None, self.params))
        self.addCleanup(page.history.revoke)
        history = page.history
        history.set_owner("A")
        with patch("ui.desktop.history.local_api_key", return_value="unit-test"):
            page.tabs.setCurrentItem("history")
            self.assertIsNotNone(history.saved)
            self.assertEqual(1, len(history.events))
            self.assertFalse(history.cloud.isChecked())
            history.questions[1].click()
            self.assertIn("第1条", history.answer.text())
            started, release = ThreadEvent(), ThreadEvent()
            main = get_ident()
            threads = []

            def reply(*args, **kwargs):
                threads.append(get_ident())
                started.set()
                release.wait(2)
                return "旧行程回复"

            with patch("ui.desktop.history.DeepSeekClient.assistant_reply", side_effect=reply), \
                    patch("ui.desktop.history.MessageBox.exec", side_effect=[0, 1]):
                history.cloud.click()
                self.assertFalse(history.cloud.isChecked())
                history.cloud.click()
                self.assertTrue(history.cloud.isChecked())
                history.ask("第一条为什么提醒？")
                try:
                    self.assertTrue(started.wait(1))
                    self.assertNotEqual(main, threads[0])
                    page.tabs.setCurrentItem("live")
                    self.assertFalse(history.cloud.isChecked())
                    self.assertIsNone(history.pending)
                finally:
                    release.set()
                QTest.qWait(40)
                self.assertNotIn("旧行程回复", history.answer.text())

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
                for i in range(2):
                    wait_until(lambda: window.pause.isEnabled() and window.worker is not None)
                    self.assertEqual(window.pause.text(), "监测中")
                    self.assertEqual(len(cameras), i + 1)
                    window.pause.click()
                    self.assertTrue(window.stopping)
                    self.assertFalse(window.pause.isEnabled())
                    self.assertTrue(window.worker.isInterruptionRequested() or window.worker.isFinished())
                    wait_until(lambda: window.worker is None)
                    self.assertTrue(cameras[i].released)
                    self.assertEqual(window.data, {})
                    self.assertIsNone(window._source_size)
                    self.assertEqual(window.name, "访客模式")
                    self.assertEqual(window.pause.text(), "开始监测")
                    self.assertTrue(window.pause.isEnabled())
                    self.assertTrue(window.source_button.isEnabledTo(window.tools.tray))
                    self.assertEqual(window.report.table.rowCount(), 0)
                    reports = list(self.root.glob("trip-*/trip_report.json"))
                    self.assertEqual(len(reports), i + 1)
                    self.assertEqual(len(window.report.history.entries), i + 1)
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
                self.assertEqual(len(trip_ids), 2)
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
            if index:
                self.assertLessEqual(current.widget().width(), current.viewport().width())
        for section in (window.profile.driver_section, window.profile.avatar, window.report.live):
            self.assertGreater(section.height(), 0)
        for first, second in ((window.profile.primary, window.profile.manage),
                              (window.report.tabs, window.report.live)):
            self.assertFalse(first.geometry().intersects(second.geometry()))
        event = Event(100, "phone_use", 3, True, BASIS)
        window.data = dict(events=(event,), count=1)
        window.report.tabs.setCurrentItem("history")
        window.dashboard.eventRequested.emit(event)
        QTest.qWait(300)
        self.assertEqual(2, window.page)
        self.assertEqual(0, window.report.table.currentRow())
        self.assertGreater(window.report.detail.visibleRegion().boundingRect().height(), 0)
        self.assertIn("1.5", window.report.detail.text())
        self.assertIn("测试驾驶员", window.report.driver.text())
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
