import gzip
import json
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gs_usb.constants import GS_CAN_MODE_HW_TIMESTAMP, GS_CAN_MODE_LISTEN_ONLY
from piperx_toolkit.runtime.windows_candle import CandleBus, LOW_SPEED_IDS, Profile, Session, SessionLog


class RecordingBus:
    def __init__(self):
        self.sent = []
        self.modes = []

    def set_listening(self, listening):
        self.modes.append(listening)

    def send(self, address, payload):
        self.sent.append((address, payload))


class UsbLifecycleTests(unittest.TestCase):
    def test_disconnect_releases_usb_handle_and_can_be_repeated(self):
        flags = GS_CAN_MODE_HW_TIMESTAMP | GS_CAN_MODE_LISTEN_ONLY
        adapter = Mock(device_capability=SimpleNamespace(feature=flags, fclk_can=80_000_000), device_flags=flags)
        with patch("ui.piper_debug_core.scan_adapters", return_value=[adapter]), \
                patch("ui.piper_debug_core.usb.util.dispose_resources") as release:
            bus = CandleBus(0, listening=True)
            bus.close()
            bus.close()
        adapter.stop.assert_called_once()
        adapter.set_bitrate.assert_called_once_with(1_000_000)
        release.assert_called_once_with(adapter.gs_usb)

    def test_failed_startup_releases_usb_handle(self):
        adapter = Mock(device_capability=SimpleNamespace(feature=0))
        with patch("ui.piper_debug_core.scan_adapters", return_value=[adapter]), \
                patch("ui.piper_debug_core.usb.util.dispose_resources") as release:
            with self.assertRaisesRegex(RuntimeError, "硬件监听"):
                CandleBus(0, listening=True)
        adapter.stop.assert_not_called()
        release.assert_called_once_with(adapter.gs_usb)

    def test_mode_changes_use_same_usb_handle_until_disconnect(self):
        listen = GS_CAN_MODE_HW_TIMESTAMP | GS_CAN_MODE_LISTEN_ONLY
        adapter = Mock(device_capability=SimpleNamespace(feature=listen, fclk_can=80_000_000))
        adapter.start.side_effect = lambda flags: setattr(adapter, "device_flags", flags)
        with patch("ui.piper_debug_core.scan_adapters", return_value=[adapter]) as scan, \
                patch("ui.piper_debug_core.usb.util.dispose_resources") as release:
            bus = CandleBus(0, listening=True)
            bus.set_listening(False)
            bus.set_listening(True)
            self.assertEqual([call.args[0] for call in adapter.start.call_args_list],
                             [listen, GS_CAN_MODE_HW_TIMESTAMP, listen])
            release.assert_not_called()
            bus.close()
        scan.assert_called_once()
        release.assert_called_once_with(adapter.gs_usb)

    def test_candlelight_48mhz_uses_75_percent_sample_point_at_1mbit(self):
        flags = GS_CAN_MODE_HW_TIMESTAMP | GS_CAN_MODE_LISTEN_ONLY
        adapter = Mock(device_capability=SimpleNamespace(feature=flags, fclk_can=48_000_000),
                       device_flags=flags, gs_usb=SimpleNamespace(idVendor=0x1D50, idProduct=0x606F))
        with patch("ui.piper_debug_core.scan_adapters", return_value=[adapter]), \
                patch("ui.piper_debug_core.usb.util.dispose_resources"):
            bus = CandleBus(0, listening=True)
            self.assertEqual(bus.sample_point, 75.0)
            bus.close()
        adapter.set_timing.assert_called_once_with(1, 10, 4, 1, 3)
        adapter.set_bitrate.assert_not_called()


class DebugSessionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.leader = Profile("leader", 0, 0, 0x10)
        self.follower = Profile("follower", 0x10, 0x10, 0)
        self.follower_id = self.follower.joint_ids[0]
        self.leader_id = self.leader.joint_ids[0]

    def session(self, *profiles, control_id=None):
        by_id = {profile.joint_ids[0]: profile for profile in profiles}
        session = Session(0, by_id, log_dir=self.directory)
        session.log = SessionLog(self.directory)
        self.addCleanup(session.log.close)
        session.bus = RecordingBus()
        session.control_id = control_id
        return session

    def follower_reports(self, session, at, joint_6=0, enabled=True):
        profile = self.follower
        for address, pair in zip(profile.joint_ids, ((0, 0), (0, 0), (0, joint_6))):
            session.receive(at, "rx", address, pack(">ii", *pair))
        session.receive(at, "rx", 0x2A1 + profile.feedback, bytes(8))
        for address in LOW_SPEED_IDS:
            session.receive(at, "rx", address, bytes((0, 0, 0, 0, 0, 0x40 if enabled else 0, 0, 0)))

    def limit_reports(self, session, at):
        for axis in range(1, 7):
            session.receive(at, "rx", 0x473, pack(">Bhh", axis, 800, -800) + bytes(3))
        session.advance(at)

    def test_listening_discovers_complete_groups_without_profiles_and_cannot_send(self):
        session = self.session()
        at = monotonic()
        self.assertEqual(session.view(at)["rows"], {})
        session.receive(at, "rx", self.leader_id, bytes(8))
        self.assertEqual(session.view(at)["rows"], {self.leader_id: None})
        self.assertEqual(session.view(at + 0.5)["silent_leaders"], set())
        for address in self.leader.joint_ids:
            session.receive(at + 0.6, "rx", address, bytes(8))
        self.assertEqual(session.view(at + 0.6)["rows"], {self.leader_id: [0.0] * 6})
        at += 1
        self.follower_reports(session, at)
        view = session.view(at)
        self.assertEqual(view["rows"], {self.follower_id: [0.0] * 6})
        self.assertEqual(view["silent_leaders"], {self.leader_id})
        stale = session.view(at + 1)
        self.assertEqual(stale["rows"], {})
        self.assertEqual(stale["silent_leaders"], {self.leader_id})
        self.follower_reports(session, at + 2)
        self.assertEqual(session.view(at + 2)["rows"], {self.follower_id: [0.0] * 6})
        for action, arg in (("write_profile", self.follower), ("enable", None),
                            ("zero", None), ("master_home", None), ("emergency", None)):
            with self.subTest(action=action), self.assertRaisesRegex(RuntimeError, "未启用"):
                session.handle(action, arg, at, self.follower_id)
        self.assertEqual(session.bus.sent, [])

    def test_isolated_config_has_fixed_id_and_leader_home_does_not_use_jointctrl(self):
        session = self.session(control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        session.view(at)
        session.handle("write_profile", self.leader, at, self.follower_id)
        self.assertEqual(session.bus.sent, [(0x470, bytes((0xFA, 0, 0, 0x10, 0, 0, 0, 0)))])
        for address in self.leader.joint_ids:
            session.receive(at, "rx", address, bytes(8))
        session.advance(at)
        self.assertEqual(list(session.view(at)["rows"]), [self.leader_id])
        self.assertEqual(session.control_id, self.leader_id)
        session.handle("master_home", None, at, self.leader_id)
        self.assertEqual(session.bus.sent[-1], (0x191, bytes((1, 1, 1, 0, 0, 0, 0, 0))))
        session.advance(at + 15)
        session.handle("master_resume", None, at + 15, self.leader_id)
        self.assertEqual(session.bus.sent[-1], (0x191, bytes((1, 0, 0, 0, 0, 0, 0, 0))))
        with self.assertRaisesRegex(RuntimeError, "仅限从臂"):
            session.handle("nudge", (5, 0.5), at, self.leader_id)

    def test_b_follower_uses_shifted_control_and_checks_actual_feedback(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at, enabled=False)
        with self.assertRaisesRegex(RuntimeError, "使能"):
            session.handle("nudge", (5, 0.5), at, self.follower_id)
        session.handle("enable", None, at, self.follower_id)
        self.assertEqual([address for address, _ in session.bus.sent], [0x472] * 6)
        session.bus.sent.clear()
        self.limit_reports(session, at)
        self.assertEqual([address for address, _ in session.bus.sent],
                         [0x161, 0x165, 0x166, 0x167] + [0x471] * 6)
        session.bus.sent.clear()
        self.follower_reports(session, at)
        session.handle("nudge", (5, 0.5), at, self.follower_id)
        session.advance(at)
        self.assertEqual([address for address, _ in session.bus.sent], [0x161, 0x165, 0x166, 0x167])
        self.assertEqual(session.bus.sent[-1][1], pack(">ii", 0, 500))
        self.assertIsNotNone(session.motion)
        for elapsed in (0.15, 0.45):
            self.follower_reports(session, at + elapsed, joint_6=500)
            session.advance(at + elapsed)
        self.assertIsNone(session.motion)
        events = [json.loads(line) for line in session.log.path.read_text(encoding="utf-8").splitlines()]
        result = next(event for event in events if event["event"] == "motion_result")
        self.assertEqual((result["outcome"], result["actual"][-1]), ("reached", 0.5))

    def test_old_and_external_frames_block_motion(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        with self.assertRaisesRegex(RuntimeError, "无反馈"):
            session.handle("zero", None, at + 1, self.follower_id)
        session.receive(at, "rx", 0x169, bytes(8))
        with self.assertRaisesRegex(RuntimeError, "外部"):
            session.handle("zero", None, at, self.follower_id)
        self.assertEqual(session.bus.sent, [])

    def test_single_j4_probe_sends_full_five_degree_goal_and_holds_other_axes(self):
        session=self.session(self.follower,control_id=self.follower_id)
        at=monotonic()
        self.follower_reports(session,at)
        session.limits_requested=at
        self.limit_reports(session,at)
        session.receive(at,'rx',self.follower.joint_ids[1],pack('>ii',0,35000))
        session.handle('probe_joint',(3,5.),at,self.follower_id)
        session.advance(at)
        self.assertEqual(session.motion.target,[0.,0.,0.,40.,0.,0.])
        self.assertEqual([a for a,_ in session.bus.sent],[0x161,0x165,0x166,0x167])
        self.assertEqual(session.bus.sent[2][1],pack('>ii',0,40000))
        self.assertEqual(session.bus.sent[1][1],bytes(8))
        self.assertEqual(session.bus.sent[3][1],bytes(8))

    def test_single_j4_probe_rejects_other_axes_and_more_than_ten_degrees(self):
        session=self.session(self.follower,control_id=self.follower_id)
        at=monotonic();self.follower_reports(session,at);session.limits_requested=at;self.limit_reports(session,at)
        for arg in [(2,5.),(3,10.1),(3,0.)]:
            with self.assertRaises(ValueError):session.handle('probe_joint',arg,at,self.follower_id)
        self.assertEqual(session.bus.sent,[])

    def test_single_j4_probe_does_not_ignore_existing_joint_limit_violations(self):
        session=self.session(self.follower,control_id=self.follower_id)
        at=monotonic();self.follower_reports(session,at);session.limits_requested=at;self.limit_reports(session,at)
        session.limits[3]=(-170.,0.)
        session.receive(at,'rx',self.follower.joint_ids[1],pack('>ii',976,35000))
        with self.assertRaisesRegex(ValueError,'超出限位'):
            session.handle('probe_joint',(3,5.),at,self.follower_id)
        self.assertEqual(session.bus.sent,[])

    def test_reading_limits_for_homing_does_not_enable_or_move_the_arm(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at, enabled=False)
        with self.assertRaisesRegex(RuntimeError, "使能"):
            session.handle("read_limits", None, at, self.follower_id)
        self.assertEqual(session.bus.sent, [])
        self.follower_reports(session, at)
        session.handle("read_limits", None, at, self.follower_id)
        self.assertFalse(session.view(at)["limits_ready"])
        self.limit_reports(session, at)
        self.assertTrue(session.view(at)["limits_ready"])
        self.assertEqual([address for address, _ in session.bus.sent], [0x472] * 6)

    def test_homing_reports_the_out_of_limit_start_joint_without_sending_motion(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        session.limits_requested = at
        self.limit_reports(session, at)
        session.limits[3] = (-170., 0.)
        session.receive(at, "rx", self.follower.joint_ids[1], pack(">ii", 552, 35882))
        with self.assertRaisesRegex(ValueError, "当前位置超出限位.*J3=0.552°.*-170.0°～0.0°"):
            session.handle("zero", None, at, self.follower_id)
        self.assertIsNone(session.motion)
        self.assertEqual(session.bus.sent, [])
        events = [json.loads(line) for line in session.log.path.read_text(encoding="utf-8").splitlines()]
        event = next(item for item in events if item["event"] == "joint_limit_violation")
        self.assertEqual(event["violations"][0]["axis"], 3)
        self.assertEqual(event["position"], "当前位置")

    def test_homing_reports_an_invalid_zero_target_separately(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        session.limits_requested = at
        self.limit_reports(session, at)
        session.limits[2] = (10., 180.)
        session.receive(at, "rx", self.follower.joint_ids[0], pack(">ii", 0, 20000))
        with self.assertRaisesRegex(ValueError, "目标位置超出限位.*J2=0.000°"):
            session.handle("zero", None, at, self.follower_id)
        self.assertIsNone(session.motion)
        self.assertEqual(session.bus.sent, [])

    def test_recent_can_errors_block_homing_before_any_motion(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        session.limits_requested = at
        self.limit_reports(session, at)
        session.receive(at, "error", 0x00C, bytes.fromhex("00 00 04 00 00 00 00 02"))
        with self.assertRaisesRegex(RuntimeError, "CAN 总线错误"):
            session.handle("zero", None, at, self.follower_id)
        self.assertIsNone(session.motion)
        self.assertEqual(session.bus.sent, [])

    def test_isolated_rejects_multiple_groups_or_stale_selection(self):
        session = self.session(self.follower, control_id=self.follower_id)
        at = monotonic()
        self.follower_reports(session, at)
        with self.assertRaisesRegex(RuntimeError, "未启用"):
            session.handle("master_home", None, at, self.leader_id)
        session.receive(at, "rx", self.leader_id, bytes(8))
        with self.assertRaisesRegex(RuntimeError, "多组"):
            session.handle("write_profile", self.leader, at, self.follower_id)
        self.assertEqual(session.bus.sent, [])

    def test_control_uses_partial_id_to_enter_and_returns_to_listening(self):
        session = self.session(self.follower)
        at = monotonic()
        session.receive(at, "rx", 0x2B1, bytes(8))
        session.receive(at, "rx", self.leader_id, bytes(8))
        with self.assertRaisesRegex(RuntimeError, "多组"):
            session.handle("start_control", None, at, self.follower_id)
        at += 1
        session.receive(at, "rx", 0x2B1, bytes(8))
        self.assertEqual(session.view(at)["rows"][self.follower_id], None)
        session.handle("start_control", None, at, self.follower_id)
        self.assertEqual(session.control_id, self.follower_id)
        self.assertEqual(session.bus.modes, [False])
        with self.assertRaisesRegex(RuntimeError, "无反馈"):
            session.handle("enable", None, at, self.follower_id)
        session.handle("stop_control", None, at, self.follower_id)
        self.assertIsNone(session.control_id)
        self.assertEqual(session.bus.modes, [False, True])
        self.assertEqual(session.bus.sent, [])

    def test_idle_follower_discovered_from_unsolicited_pose_or_gripper_feedback(self):
        session = self.session()
        at = monotonic()
        for address in (0x2B4, 0x2B8):
            session.receive(at, "rx", address, bytes(8))
            self.assertEqual(session.view(at)["rows"], {self.follower_id: None})
            at += 1
        self.assertEqual(session.view(at)["rows"], {})
        self.assertEqual(session.bus.sent, [])

    def test_log_records_displayed_ids_at_start_of_each_error_burst(self):
        session = self.session()
        at = monotonic()
        session.displayed_groups = (("0x155", "0x2A5"), ("0x2A5",))
        session.receive(at, "error", 0x00C, bytes(8))
        session.displayed_groups = (("0x155", "0x2A5", "0x2B5"), ())
        session.receive(at + 0.1, "error", 0x00C, bytes(8))
        session.receive(at + 1.2, "error", 0x00C, bytes(8))
        session.summarize()
        events = [json.loads(line) for line in session.log.path.read_text(encoding="utf-8").splitlines()]
        bursts = [event for event in events if event["event"] == "can_error_started"]
        self.assertEqual([event["displayed_id_count"] for event in bursts], [2, 3])
        self.assertEqual(bursts[0]["displayed_ids"], ["0x155", "0x2A5"])
        self.assertEqual(bursts[0]["online_ids"], ["0x2A5"])
        self.assertEqual(events[-1]["displayed_id_count"], 3)
        self.assertEqual(events[-1]["online_id_count"], 0)

    def test_raw_capture_records_errors_and_echoes_without_using_them_as_feedback(self):
        session = self.session()
        filename = session.log.start_capture()
        at = monotonic()
        session.receive(at, "error", 0x88, bytes((1, 2)), hardware_us=120)
        session.receive(at, "echo", 0x2B5, bytes(8))
        session.receive(at, "rx", 0x2B6, bytes(8))
        session.summarize()
        self.assertEqual(session.view(at)["rows"], {self.follower_id: None})
        self.assertEqual((session.total_errors, session.total_rx), (1, 1))
        session.log.finish_capture("test")
        with gzip.open(self.directory / filename, "rt", encoding="utf-8") as raw:
            self.assertIn("\t120\terror\t0x088\t0\t0\t0\t01 02\n", raw.read())
        rows = [json.loads(line) for line in session.log.path.read_text(encoding="utf-8").splitlines()]
        sample = next(event for event in rows if event["event"] == "bus_sample")
        self.assertEqual((sample["errors"], sample["rx"]), ({"0x088": 1}, {"0x2B6": 1}))
