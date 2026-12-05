import struct
from tempfile import TemporaryDirectory
from pathlib import Path
from time import time
import unittest
from threading import Event, Thread
from unittest.mock import Mock, patch
from types import SimpleNamespace

from piperx_toolkit.capture import CaptureSettings, Monitor
from piperx_toolkit.sync_episode import EpisodeStore, sample_view
from piperx_toolkit.sync_monitor import CAMERA_NAMES, CameraMatcher, Frame, GripperSample, JointAssembler, JointSample, camera_time


def frame(t, number=1):
    return Frame(t, number, b"jpeg bytes", "global_time")


def joints(t, value=0):
    return JointSample(t, (float(value),) * 6, 0.003)


class CameraMatcherTests(unittest.TestCase):
    def test_each_front_frame_selects_nearest_joint_after_looking_on_both_sides(self):
        matcher = CameraMatcher(("front",), ("left",), max_skew=0.035)
        matcher.push_joint("left", joints(10.000, 2))
        matcher.push_gripper("left", GripperSample(10.026, 40.0))
        self.assertEqual(matcher.resolve(100.0), [])
        matcher.push_frame("front", frame(10.025), 100.001)
        self.assertEqual(matcher.resolve(100.005), [])
        matcher.push_joint("left", joints(10.032, 3))
        [match] = matcher.resolve(100.008)
        self.assertEqual(match.anchor.timestamp, 10.025)
        self.assertEqual(match.joints["left"].axes[0], 3)
        self.assertAlmostEqual(match.grippers["left"].timestamp, 10.026)
        matcher.push_frame("front", frame(10.025), 100.009)
        for i in range(1, 10):
            matcher.push_joint("left", joints(10.032 + i * 0.005))
        self.assertEqual(matcher.resolve(100.060), [])

    def test_dual_arm_and_wrist_frames_use_same_front_anchor(self):
        matcher = CameraMatcher(CAMERA_NAMES, ("left", "right"), max_skew=0.020)
        for arm in ("left", "right"):
            matcher.push_joint(arm, joints(12.005, value=1 if arm == "left" else 2))
            matcher.push_gripper(arm, GripperSample(12.009, 33.0))
        matcher.push_frame("left_wrist", frame(11.995, 7), 200)
        matcher.push_frame("right_wrist", frame(12.010, 21), 200)
        matcher.push_frame("front", frame(12.000, 2), 200)
        self.assertEqual(matcher.resolve(200.01), [])
        matcher.push_frame("left_wrist", frame(12.011, 8), 200.02)
        [match] = matcher.resolve(200.02)
        self.assertTrue(match.paired)
        self.assertEqual(match.cameras["left_wrist"].number, 7)
        self.assertEqual(match.cameras["right_wrist"].number, 21)
        self.assertEqual([match.joints[arm].axes[0] for arm in ("left", "right")], [1, 2])

    def test_retains_rejected_anchor_and_does_not_fabricate_missing_data(self):
        matcher = CameraMatcher(CAMERA_NAMES, ("left", "right"), max_skew=0.02, max_gripper_skew=0.04)
        matcher.push_frame("front", frame(12.0, 2), 200)
        matcher.push_frame("left_wrist", frame(12.001, 8), 200)
        matcher.push_joint("left", joints(12.001, 7))
        matcher.push_gripper("left", GripperSample(11.90, 35.0))
        matcher.push_frame("right_wrist", frame(12.060, 12), 200)
        self.assertEqual(matcher.resolve(200.010), [])
        [match] = matcher.resolve(200.300)
        self.assertFalse(match.paired)
        self.assertEqual(match.anchor.number, 2)
        self.assertEqual(set(match.missing), {"right_wrist", "left_gripper", "right_joints", "right_gripper"})
        self.assertEqual(match.joints["left"].axes[0], 7)
        self.assertIsNone(match.cameras["right_wrist"])
        self.assertIsNone(match.grippers["left"])

    def test_can_decoder_separates_joint_group_and_gripper_and_preserves_units(self):
        arm = JointAssembler(id_offset=0x10)
        grip = arm.feed(0x2B8, struct.pack(">i4x", 37500), 20.000)
        self.assertEqual(grip, GripperSample(20.000, 37.5))
        angle = arm.feed(0x2B8, struct.pack(">i3xB", 12500, 1), 20.000)
        self.assertEqual(angle, GripperSample(20.000, 12.5, "deg"))
        self.assertIsNone(arm.feed(0x2B8, struct.pack(">i3xB", 12500, 255), 20.000))
        self.assertIsNone(arm.feed(0x2B5, struct.pack(">ii", -12000, 1000), 20.001))
        self.assertIsNone(arm.feed(0x2B6, struct.pack(">ii", 2000, -3000), 20.002))
        sample = arm.feed(0x2B7, struct.pack(">ii", 0, 10000), 20.003)
        self.assertEqual(sample.axes, (-12.0, 1.0, 2.0, -3.0, 0.0, 10.0))
        self.assertAlmostEqual(sample.timestamp, 20.002)

    def test_rejects_stale_or_incomplete_can_group(self):
        arm = JointAssembler(max_span=0.015)
        joint = b"\0" * 8
        arm.feed(0x2A5, joint, 3.001)
        arm.feed(0x2A6, joint, 3.003)
        arm.feed(0x2A5, joint, 3.004)
        self.assertIsNone(arm.feed(0x2A7, joint, 3.005))
        self.assertIsNone(arm.feed(0x2A6, joint, 3.050))
        self.assertEqual(arm.skipped, 2)

    def test_leader_targets_decode_their_own_ids_and_gripper_units(self):
        arm = JointAssembler(id_offset=0x10, leader=True)
        self.assertIsNone(arm.feed(0x2B5, struct.pack(">ii", 9, 9), 5.0))
        for index, address in enumerate((0x165, 0x166, 0x167)):
            sample = arm.feed(address, struct.pack(">ii", index * 1000, -(index + 1) * 1000), 5 + index * .001)
        self.assertEqual(sample.axes, (0., -1., 1., -2., 2., -3.))
        for status, unit in ((1, "mm"), (5, "deg")):
            grip = arm.feed(0x169, struct.pack(">i2xBx", 13500, status), 5.004)
            self.assertEqual(grip, GripperSample(5.004, 13.5, unit))

    def test_hardware_clock_is_not_compared_directly_with_can(self):
        self.assertEqual(camera_time(1000, "hardware_clock", 123456.0), (123456.0, "host_arrival"))
        self.assertEqual(camera_time(123455980, "global_time", 123456.0), (123455.98, "global_time"))
        self.assertEqual(camera_time(1000, "system_time", 123456.0), (123456.0, "host_arrival"))


class EpisodeTests(unittest.TestCase):
    def make_match(self, number=1):
        matcher = CameraMatcher(("front",), (), max_skew=0.035)
        matcher.push_frame("front", frame(time(), number), 10)
        return matcher.resolve(11)[0]

    def save_one(self, store):
        writer = store.start({"cameras": ["front"], "arms": [], "mock": True})
        writer.submit(self.make_match())
        writer.stop()
        self.assertTrue(writer.done.wait(3))
        self.assertTrue(writer.status()["saved"])
        return writer

    def assert_discarded(self, writer):
        self.assertTrue(writer.done.wait(3))
        status = writer.status()
        self.assertTrue(status["discarded"])
        self.assertFalse(status["saved"])
        self.assertFalse(status["active"])
        self.assertIsNone(status["error"])
        self.assertFalse(writer.path.exists())
        self.assertFalse(writer.pending_path.exists())
        self.assertFalse(writer.submit(self.make_match(9)))

    def test_replays_diagnostics_from_separate_directory(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            saved = self.save_one(EpisodeStore(root / "diagnostics"))
            store = EpisodeStore(root)
            self.assertFalse(list(root.glob("episode-*.sqlite3")))
            self.assertEqual([item["id"] for item in store.list()], [saved.id])
            self.assertEqual(store.read_frame(saved.id, 0)["sample"]["front_number"], 1)

    def test_discard_stops_pending_writes_and_keeps_previous_episodes(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            saved = self.save_one(store)
            entered, release = Event(), Event()
            def delayed_sample(match):
                entered.set()
                if not release.wait(3):
                    raise ValueError("test writer was not released")
                return sample_view(match)
            with patch("piperx_toolkit.sync_episode.sample_view", side_effect=delayed_sample):
                writer = store.start({"mock": True})
                try:
                    writer.submit(self.make_match())
                    self.assertTrue(entered.wait(3))
                    for i in range(2, 20):
                        writer.submit(self.make_match(i))
                    writer.discard()
                    self.assertTrue(writer.status()["discarding"])
                    writer.stop()  # Closing the app/saving cannot resurrect discarded data.
                finally:
                    release.set()
                self.assert_discarded(writer)
            self.assertEqual([item["id"] for item in store.list()], [saved.id])
            self.assertEqual(store.read_frame(saved.id, 0)["sample"]["front_number"], 1)

    def test_discard_empty_or_already_saved_current_episode(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            empty = store.start({"mock": True})
            empty.discard()
            self.assert_discarded(empty)
            writer = self.save_one(store)
            writer.discard()
            self.assert_discarded(writer)
            writer.discard()
            self.assertTrue(writer.done.is_set())
            self.assertEqual(store.list(), [])
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_discard_racing_save_rename_removes_the_finished_file(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            entered, release = Event(), Event()
            original = Path.replace
            def delayed_replace(path, target):
                entered.set()
                if not release.wait(3):
                    raise OSError("test rename was not released")
                return original(path, target)
            with patch.object(Path, "replace", delayed_replace):
                writer = store.start({"mock": True})
                writer.submit(self.make_match())
                writer.stop()
                try:
                    self.assertTrue(entered.wait(3))
                    discard = Thread(target=writer.discard)
                    discard.start()
                finally:
                    release.set()
                discard.join(3)
                self.assertFalse(discard.is_alive())
                self.assert_discarded(writer)
            self.assertEqual(store.list(), [])

    def test_failed_delete_is_reported_and_can_be_retried(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            writer = self.save_one(store)
            with patch.object(Path, "unlink", side_effect=PermissionError("file in use")):
                writer.discard()
                self.assertTrue(writer.done.wait(3))
                self.assertFalse(writer.status()["saved"])
                self.assertFalse(writer.status()["discarded"])
                self.assertIn("删除本次录制失败", writer.error)
                self.assertTrue(writer.path.exists())
            writer.discard()
            self.assert_discarded(writer)

    def test_episode_roundtrip_keeps_image_associations_rejections_and_frame_order(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            writer = store.start({"cameras": ["front"], "arms": ["left"], "mock": True})
            matcher = CameraMatcher(("front",), ("left",), max_skew=0.02)
            matcher.push_joint("left", joints(10.004, 5))
            matcher.push_gripper("left", GripperSample(10.002, 28.0))
            matcher.push_joint("left", joints(10.003, 6), leader=True)
            matcher.push_gripper("left", GripperSample(10.001, 29.0), leader=True)
            matcher.push_frame("front", frame(10.000, 8), 100.0)
            matcher.push_frame("front", frame(10.037, 9), 100.037)
            matches = matcher.resolve(100.5)
            for match in matches:
                self.assertTrue(writer.submit(match))
            writer.stop()
            self.assertTrue(writer.done.wait(3))
            self.assertIsNone(writer.error)
            [metadata] = store.list()
            self.assertEqual((metadata["frames"], metadata["matched"]), (2, 1))
            item = store.read_frame(metadata["id"], 0)
            self.assertEqual(item["sample"]["cameras"]["front"]["jpeg"], "anBlZyBieXRlcw==")
            self.assertEqual(item["sample"]["arms"]["left"]["axes"], [5.0] * 6 + [28.0])
            self.assertEqual(item["sample"]["targets"]["left"]["axes"], [6.0] * 6 + [29.0])
            desktop = store.read_frame(metadata["id"], 0, desktop=True)
            self.assertEqual(desktop["history"][0]["targets"]["left"], [6.0] * 6 + [29.0])
            self.assertAlmostEqual(item["next_delay_ms"], 37.0)
            partial = store.read_frame(metadata["id"], 1)
            self.assertFalse(partial["sample"]["paired"])
            self.assertEqual(partial["sample"]["front_number"], 9)
            self.assertEqual(len(partial["history"]), 2)
            with self.assertRaises(IndexError):
                store.read_frame(metadata["id"], 2)
            with self.assertRaises(FileNotFoundError):
                store.read_frame("../somewhere", 0)


class LiveMonitorTests(unittest.TestCase):
    def test_discard_current_episode_allows_immediate_new_recording(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            monitor = Monitor(CaptureSettings(), ("front",), (), store)
            with self.assertRaises(RuntimeError):
                monitor.discard_episode()
            monitor.add_frame("front", frame(time(), 1))
            discarded = monitor.start_episode()
            monitor.add_frame("front", frame(time(), 2))
            monitor.discard_episode()
            monitor.stop_episode()
            self.assertTrue(monitor.writer.done.wait(3))
            self.assertTrue(monitor.snapshot()["recording"]["discarded"])
            new = monitor.start_episode()
            monitor.add_frame("front", frame(time(), 3))
            monitor.stop_episode()
            self.assertTrue(monitor.writer.done.wait(3))
            self.assertNotEqual(new["id"], discarded["id"])
            self.assertEqual([item["id"] for item in store.list()], [new["id"]])
            self.assertEqual(store.read_frame(new["id"], 0)["sample"]["front_number"], 3)

    def test_desktop_discard_targets_live_recording_not_playback(self):
        from piperx_toolkit.desktop import CaptureApp
        app = CaptureApp.__new__(CaptureApp)
        app.session = SimpleNamespace(monitor=Mock())
        app.refresh_controls = Mock()
        app.replay = {"id": "historical-episode"}
        app.discard_recording()
        app.session.monitor.discard_episode.assert_not_called()
        app.replay = None
        app.discard_recording()
        app.session.monitor.discard_episode.assert_called_once_with()
        app.refresh_controls.assert_called_once()

    def test_live_preview_ignores_missing_sources_and_pending_sync(self):
        with TemporaryDirectory() as temp:
            monitor = Monitor(CaptureSettings(), CAMERA_NAMES, ("left", "right"), EpisodeStore(Path(temp)))
            stamp = time()
            monitor.add_can("left", joints(stamp, 42))
            monitor.add_frame("front", frame(stamp))
            monitor.add_frame("right_wrist", frame(stamp + .05))
            snapshot = monitor.snapshot()
            self.assertEqual(snapshot["counts"]["paired"], 0)
            self.assertTrue(snapshot["record_ready"])
            self.assertEqual(snapshot["sample"]["cameras"]["front"]["jpeg"], b"jpeg bytes")
            self.assertIsNone(snapshot["sample"]["cameras"]["left_wrist"])
            self.assertEqual(snapshot["sample"]["cameras"]["right_wrist"]["jpeg"], b"jpeg bytes")
            self.assertEqual(snapshot["history"][-1]["axes"]["left"][0], 42)
            self.assertIsNone(snapshot["history"][-1]["axes"]["right"][0])

    def test_camera_only_recording_and_arm_only_preview(self):
        with TemporaryDirectory() as temp:
            store = EpisodeStore(Path(temp))
            monitor = Monitor(CaptureSettings(), ("front",), (), store)
            monitor.add_frame("front", frame(time(), 1))
            episode = monitor.start_episode()
            monitor.add_frame("front", frame(time(), 2))
            monitor.stop_episode()
            self.assertTrue(monitor.writer.done.wait(3))
            self.assertEqual(store.read_frame(episode["id"], 0)["sample"]["arms"], {})
            monitor = Monitor(CaptureSettings(), (), ("left",), store)
            monitor.add_can("left", joints(time(), 7), leader=True)
            snapshot = monitor.snapshot()
            self.assertFalse(snapshot["record_ready"])
            self.assertEqual(snapshot["history"][-1]["targets"]["left"][0], 7)


if __name__ == "__main__":
    unittest.main()
