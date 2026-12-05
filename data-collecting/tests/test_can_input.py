import tempfile
import unittest
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from piperx_toolkit.can_input import can_frames, socketcan_ports
from piperx_toolkit.desktop import CaptureApp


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


if __name__ == '__main__':
    unittest.main()
