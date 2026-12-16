import tempfile
import unittest
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from piperx_toolkit.can_input import can_frames, socketcan_ports
from piperx_toolkit.desktop import CameraPreview, CaptureApp
from piperx_toolkit.runtime.device_mapping import CURRENT_PROFILE, NEW_PROFILE, load_device_settings, save_device_settings


class LinuxCaptureTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux sysfs USB layout')
    def test_usb_mapping_survives_interface_renumbering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            net = root / 'net'
            net.mkdir()
            usb = root / 'usb'
            interface = usb / '1-3:1.0'
            interface.mkdir(parents=True)
            (usb / 'serial').write_text('adapter-serial')
            channel = net / 'can0'
            channel.mkdir()
            (channel / 'type').write_text('280')
            (channel / 'device').symlink_to(interface)
            self.assertEqual(socketcan_ports(net), {'usb-adapter-serial': 'can0'})
            channel.rename(net / 'can1')
            self.assertEqual(socketcan_ports(net), {'usb-adapter-serial': 'can1'})

    def test_socketcan_uses_kernel_timestamp_and_skips_transmit_echo(self):
        common = dict(is_error_frame=False, is_remote_frame=False,
                      is_extended_id=False, arbitration_id=0x2B5,
                      data=bytearray(8), timestamp=1234.25)
        echo = SimpleNamespace(**common, is_rx=False)
        received = SimpleNamespace(**common, is_rx=True)
        with patch('piperx_toolkit.can_input.socketcan_ports', return_value={'usb-a': 'can1'}), \
             patch('can.Bus') as bus:
            bus.return_value.__enter__.return_value.recv.side_effect = [echo, received]
            with can_frames('usb-a', Event(), lambda label: None) as frames:
                self.assertEqual(next(frames), (0x2B5, bytes(8), 1234.25))
            bus.assert_called_once_with(interface='socketcan', channel='can1', receive_own_messages=False)

    def test_follower_feedback_can_be_configured_without_leader(self):
        cameras, arms = CaptureApp.assignments(None, {
            'front': 'camera-serial', 'left': 'usb-a:2B5',
            'right': 'usb-b:2A5', 'right_target': '0x155',
        })
        self.assertEqual(cameras, {'front': 'camera-serial'})
        self.assertEqual(arms, {'left': ('usb-a', 0x10, None), 'right': ('usb-b', 0, 0)})

    def test_socketcan_reports_clean_disconnect_when_ifindex_disappears(self):
        with patch('piperx_toolkit.can_input.socketcan_ports', return_value={'usb-a': 'can1'}), \
             patch('piperx_toolkit.can_input.Path.is_file', return_value=True), \
             patch('piperx_toolkit.can_input.Path.read_text', side_effect=['7', FileNotFoundError('gone')]), \
             patch('can.Bus') as bus:
            bus.return_value.__enter__.return_value.recv.return_value = None
            with can_frames('usb-a', Event(), lambda label: None) as frames:
                with self.assertRaisesRegex(RuntimeError, 'SocketCAN · can1 已断开'):
                    next(frames)

    def test_save_and_load_device_settings_atomic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'desktop.json'
            payload = {
                'front': '243322073498',
                'left_wrist': '254522076192',
                'right_wrist': '949122070379',
                'left': 'usb-002700304648570A20303731:2A5',
                'right': 'usb-0050003B4648570920363032:2A5',
            }
            saved = save_device_settings(payload, path)
            self.assertEqual(saved, path)
            self.assertEqual(load_device_settings(path), payload)
            self.assertFalse(path.with_name(f'.{path.name}.tmp').exists())

    def test_capture_app_save_current_settings_persists_and_switches_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'desktop.json'
            state_values = []
            profile_values = []
            app = SimpleNamespace(
                active_profile=NEW_PROFILE,
                pending_profile=None,
                selection_error='',
                settings_path=path,
                settings={'front': '243322073498', 'left': 'usb-a:2A5'},
                draft={'front': '243322073498', 'left': 'usb-a:2A5'},
                errors=[],
                recording=lambda: False,
                assignments=lambda settings: CaptureApp.assignments(None, settings),
                refresh_profiles=lambda: None,
                refresh_controls=lambda: None,
                profile=SimpleNamespace(set=profile_values.append),
                state=SimpleNamespace(set=state_values.append),
            )
            CaptureApp.save_current_settings(app)
            self.assertEqual(load_device_settings(path), app.settings)
            self.assertEqual(app.active_profile, CURRENT_PROFILE)
            self.assertIsNone(app.draft)
            self.assertEqual(profile_values, [CURRENT_PROFILE])
            self.assertEqual(state_values[-1], '已保存本机设备配置')

    def test_camera_preview_fit_size_scales_up_and_down_preserving_aspect(self):
        self.assertEqual(CameraPreview.fit_size((640, 480), (900, 700)), (900, 675))
        self.assertEqual(CameraPreview.fit_size((640, 480), (1000, 600)), (800, 600))
        self.assertEqual(CameraPreview.fit_size((640, 480), (320, 300)), (320, 240))


if __name__ == '__main__':
    unittest.main()
