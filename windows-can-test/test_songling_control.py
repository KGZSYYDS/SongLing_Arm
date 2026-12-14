"""Transport and command checks using an in-memory bus; no physical CAN access."""
import struct
import unittest
from unittest.mock import patch

import can
from piper_sdk import C_PiperInterface_V3
from songling_control import Connection


class WindowsEntryTests(unittest.TestCase):
    def setUp(self):
        self.peer = can.Bus(interface="virtual", channel="songling_test")
        original = C_PiperInterface_V3.CreateCanBus

        def virtual_bus(arm, *args, **kwargs):
            original(arm, "songling_test", bustype="virtual", judge_flag=False)

        with patch("songling_control.GsUsb.scan", return_value=[object()]), patch.object(
            C_PiperInterface_V3, "CreateCanBus", virtual_bus
        ):
            self.connection = Connection()

    def tearDown(self):
        self.connection.close()
        self.peer.shutdown()

    def feedback(self):
        for can_id in (0x2A5, 0x2A6, 0x2A7):
            self.peer.send(can.Message(arbitration_id=can_id, data=struct.pack(">ii", 1000, 2000), is_extended_id=False))

    def test_passive_feedback_decodes_without_sending(self):
        self.feedback()
        self.assertEqual(self.connection.joints(), [1000, 2000]*3)
        self.assertIsNone(self.peer.recv(0.01))

    def test_missing_feedback_blocks_motion(self):
        with patch.object(self.connection.arm, "GetArmEnableStatus", return_value=[True]*6):
            with self.assertRaises(RuntimeError):
                self.connection.jog(1, 0.5)
        self.assertIsNone(self.peer.recv(0.01))

    def test_invalid_steps_block_motion(self):
        for joint, step in [(0, .5), (7, .5), (1, 5), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                self.connection.jog(joint, step)
        self.assertIsNone(self.peer.recv(0.01))


if __name__ == "__main__":
    unittest.main()
