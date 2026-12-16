"""Regression coverage for a driver which never returns during startup."""
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch

from piperx_toolkit.capture import (
    CaptureSettings, Monitor, _camera_capture_loop, camera_worker,
)
from piperx_toolkit.sync_episode import EpisodeStore
from piperx_toolkit.sync_monitor import Frame


def stalled_driver(name, serial, args, messages, stop):
    # Deliberately ignore shutdown, like a stuck native SDK call.
    time.sleep(60)


def streaming_driver(name, serial, args, messages, stop):
    messages.put(('status', 'test camera', None))
    messages.put(('frame', Frame(time.time(), 7, b'jpeg', 'global_time', 123)))
    stop.wait(60)


def restarting_driver(name, serial, args, messages, stop):
    messages.put(('frame', Frame(time.time(), 1, b'jpeg', 'global_time', 123)))


class CameraProcessTests(unittest.TestCase):
    def run_worker(self, target, condition, timeout):
        with TemporaryDirectory() as temporary:
            monitor = Monitor(CaptureSettings(), ('front',), (), EpisodeStore(Path(temporary)))
            stop = Event()
            before = {p.pid for p in mp.active_children()}
            worker = Thread(target=camera_worker,
                            args=('front', 'missing', CaptureSettings(), monitor, stop),
                            kwargs={'process_target': target, 'timeout': timeout}, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    snapshot = monitor.snapshot()
                    if condition(snapshot):
                        return snapshot
                    time.sleep(.05)
                self.fail('worker did not report a frame or timeout')
            finally:
                stop.set()
                worker.join(5)
                self.assertFalse(worker.is_alive(), 'shutdown blocked on the camera driver')
                self.assertEqual({p.pid for p in mp.active_children()} - before, set())

    def test_stalled_native_start_is_timed_out_and_reaped(self):
        self.run_worker(stalled_driver,
                        lambda s: '响应超时' in (s['sources']['front']['error'] or ''), .5)

    def test_child_frames_reach_preview_and_recording_monitor(self):
        snapshot = self.run_worker(streaming_driver, lambda s: s['record_ready'], 8)
        image = snapshot['sample']['cameras']['front']
        self.assertEqual(image['jpeg'], b'jpeg')
        self.assertEqual(snapshot['sources']['front']['label'], 'test camera')

    def test_child_restart_keeps_recording_frame_ids_increasing(self):
        snapshot = self.run_worker(restarting_driver, lambda s: s['counts']['received'] >= 2, 8)
        self.assertEqual(snapshot['sample']['cameras']['front']['number'], 2)
        self.assertEqual(snapshot['counts']['paired'], 2)

    def test_absent_configured_serial_never_starts_pipeline(self):
        stop = Event()
        class Status:
            def set_status(self, name, label, error):
                self.error = error
                stop.set()
        monitor = Status()
        with patch('piperx_toolkit.capture._camera_devices', return_value={'actual': 'D435'}), \
             patch('piperx_toolkit.capture.RealSenseCamera') as camera:
            _camera_capture_loop('front', 'old', CaptureSettings(), monitor, stop)
        camera.assert_not_called()
        self.assertIn('old', monitor.error)

    def test_capture_loop_disables_internal_reader_thread(self):
        stop = Event()

        class Status:
            def set_status(self, name, label, error=None):
                pass

            def add_frame(self, name, frame):
                pass

        class FakeCam:
            class FakePipeline:
                def try_wait_for_frames(self, timeout_ms):
                    stop.set()
                    return False, None

            def __init__(self):
                self.pipeline = self.FakePipeline()

            def connect(self):
                pass

            def close(self):
                pass

        with patch('piperx_toolkit.capture._camera_devices', return_value={'s1': 'D435'}), \
             patch('piperx_toolkit.capture.RealSenseCamera', return_value=FakeCam()) as camera:
            _camera_capture_loop('front', 's1', CaptureSettings(), Status(), stop)

        camera.assert_called_once()
        self.assertIs(camera.call_args.kwargs.get('threaded'), False)


if __name__ == '__main__':
    unittest.main()
