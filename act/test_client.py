"""Regression checks for ACT/VLA model separation and image compatibility."""
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("act_live_test", ROOT / "act/live_inference_windows.py")
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class ClientContractTests(unittest.TestCase):
    def test_deployment_keeps_collector_assignments_with_swapped_ports(self):
        settings = dict(front='f', left_wrist='l', right_wrist='r', feedback_only=True,
                        left='usb-b:2B5', left_target='0x165', right='usb-a:2A5', right_target='0x155')
        common = client.common
        with TemporaryDirectory() as tmp, patch.object(common, 'load_device_settings', return_value=settings), \
             patch.object(common, 'CaptureSession') as session, patch.object(common, 'LatestArtifactWriter'), \
             patch.object(threading.Thread, 'start'):
            args = SimpleNamespace(output=Path(tmp), host='localhost', port=8003, execute=True,
                                   trajectory_speed_deg_s=0, auto_home=True, home_speed_ratio=5,
                                   execution_rows=None, output_hz=50., log_file=Path(tmp)/'test.log')
            runtime = common.LiveInference(args)
            runtime.control.stop_output(close=True)
        self.assertEqual(session.call_args.args[1], dict(front='f', left_wrist='l', right_wrist='r'))
        self.assertEqual(session.call_args.args[2], {'left': ('usb-b', 16, 16), 'right': ('usb-a', 0, 0)})

    def test_hardware_error_takes_priority_over_homing_and_other_waits(self):
        right = dict(label='右臂', wait_reason='等待关节限位（已收 5/6，缺 J4）')
        control = dict(arms={'right': right}, enabled=True, mode='homing', homing=dict(resume_after=True))
        self.assertIn('缺 J4', client.common.control_message(control))
        control['arms']['left'] = dict(error='左臂（2:1 · 0x2A5）已断开')
        control['enabled'] = False
        message = client.common.control_message(control)
        self.assertIn('左臂（2:1 · 0x2A5）已断开', message)
        self.assertIn('重新打开', message)
        self.assertNotIn('回零中', message)
        self.assertNotIn('缺 J4', message)

    def test_direct_act_launch_uses_model_timing(self):
        from deploy_policy import deployment_args
        with patch.object(client.common, "configure_logging"), \
             patch.object(client.common, "show_preview"), \
             patch.object(client, "ACTLiveInference") as runtime:
            client.main(deployment_args([]))
        args = runtime.call_args.args[0]
        self.assertTrue(args.execute)
        self.assertEqual(args.trajectory_speed_deg_s, 0.0)
        self.assertIsNone(args.execution_rows)
        self.assertTrue(args.auto_home)
        self.assertEqual(args.home_speed_ratio, 5)

    def test_client_preserves_training_pixels_and_camera_order(self):
        runtime = object.__new__(client.ACTLiveInference)
        runtime.validate_server_metadata({"model_type":"act", "action_horizon":50,
            "joint_unit":"radian", "gripper_unit":"meter", "image_size":[240,320]})
        rng = np.random.default_rng(42)
        images = {name:rng.integers(0,256,(3,480,640),dtype=np.uint8)
                  for name in ("cam_high","cam_left_wrist","cam_right_wrist")}
        observation = {"state":np.arange(14,dtype=np.float32),"images":images}
        result = runtime.prepare_request(observation)
        self.assertIs(result["state"],observation["state"])
        for name, image in images.items():
            expected = cv2.resize(image.transpose(1,2,0), (320,240),
                                  interpolation=cv2.INTER_AREA).transpose(2,0,1)
            np.testing.assert_array_equal(result["images"][name],expected)
            self.assertTrue(result["images"][name].flags.c_contiguous)

    def test_act_client_rejects_vla_server_and_wrong_units(self):
        runtime = object.__new__(client.ACTLiveInference)
        with self.assertRaises(ValueError):
            runtime.validate_server_metadata({"action_horizon":50,"config":"pi05_piper_lora_30k"})
        with self.assertRaises(ValueError):
            runtime.validate_server_metadata({"model_type":"act","action_horizon":50,
                "joint_unit":"degree","gripper_unit":"meter","image_size":[240,320]})


class AutomaticModelTests(unittest.TestCase):
    def setUp(self):
        from piperx_toolkit.deploy.windows_policy_control import WindowsPolicyControl
        self.args = SimpleNamespace(host=None, port=None, execute=True)
        with patch.object(client.common.LiveInference, "__init__", return_value=None):
            self.runtime = client.ACTLiveInference(self.args)
        self.runtime.args = self.args
        self.runtime.stop = threading.Event()
        self.runtime.lock = threading.Lock()
        self.runtime.control = WindowsPolicyControl()
        self.runtime.error = ""
        self.reply = {"model_type": "act", "checkpoint_step": 10000,
                      "actions": np.zeros((50, 14), np.float32)}
        self.ws = Mock()
        self.ws.recv.return_value = client.common.msgpack_numpy.packb(self.reply)

    def test_gpu_first_and_fixed_endpoint_override(self):
        self.assertEqual((self.args.host, self.args.port), client.IML)
        result = self.runtime.read_prediction(self.ws, time.time())
        np.testing.assert_array_equal(result["actions"], self.reply["actions"])
        args = SimpleNamespace(host=None, port=8002, execute=True)
        with patch.object(client.common.LiveInference, "__init__", return_value=None):
            fixed = client.ACTLiveInference(args)
        self.assertFalse(fixed.automatic)
        self.assertEqual(args.port, 8002)

    def test_failed_prediction_discards_trajectory_and_requires_fresh_observation(self):
        runtime = self.runtime
        stamp = time.time() - 1
        runtime.control.submit_prediction(self.reply["actions"], stamp)
        runtime.latest = self.reply
        with self.assertRaises(TimeoutError):
            runtime.read_prediction(self.ws, stamp)
        runtime.retry_model()
        self.assertEqual((self.args.host, self.args.port), client.LOCAL)
        self.assertIsNone(runtime.latest)
        self.assertIsNone(runtime.control.packet)
        self.assertIsNone(runtime.control.trajectory.pending)
        self.assertFalse(runtime.control.submit_prediction(self.reply["actions"], stamp))
        self.assertIsNone(runtime.read_prediction(self.ws, stamp))
        self.assertIsNotNone(runtime.read_prediction(self.ws, time.time()))

    def test_failed_gpu_does_not_resume_stopped_arms(self):
        self.runtime.control.stop_output()
        self.ws.recv.return_value = "ACT inference failed"
        with self.assertRaises(RuntimeError):
            self.runtime.read_prediction(self.ws, time.time())
        self.runtime.retry_model()
        self.assertFalse(self.runtime.control.inference_allowed())
        self.assertEqual(self.runtime.control.mode, "stopped")

    def test_close_during_cpu_startup_releases_only_the_spawned_child(self):
        runtime = self.runtime
        self.args.host, self.args.port = client.LOCAL
        with TemporaryDirectory() as tmp, patch.object(client.subprocess, "Popen") as spawn, \
             patch.object(client.subprocess, "CREATE_NO_WINDOW", 0, create=True), \
             patch.object(client.common.LiveInference, "connect_model", side_effect=ConnectionRefusedError), \
             patch.object(client.common.LiveInference, "close", side_effect=runtime.stop.set):
            self.args.log_file = Path(tmp) / "run.log"
            with patch.object(runtime.stop, "wait", return_value=True), self.assertRaises(InterruptedError):
                runtime.connect_model()
            self.assertEqual(spawn.call_args.kwargs["stdin"], client.subprocess.PIPE)
            self.assertEqual(spawn.call_args.kwargs["env"]["SONGLING_ACT_MANAGED"], "1")
            runtime.close()
            with self.assertRaises(InterruptedError):
                runtime.connect_model()
            spawn.assert_called_once()
            spawn.return_value.stdin.close.assert_called_once()
            spawn.return_value.wait.assert_called_once_with(timeout=3)

    def test_cpu_failure_releases_child_before_retrying_iml(self):
        self.args.host, self.args.port = client.LOCAL
        child = self.runtime.cpu_process = Mock()
        with patch.object(self.runtime.stop, "wait"):
            self.runtime.retry_model()
        self.assertEqual((self.args.host, self.args.port), client.IML)
        self.assertIsNone(self.runtime.cpu_process)
        child.stdin.close.assert_called_once()
        child.wait.assert_called_once_with(timeout=3)

    def test_existing_local_server_is_borrowed(self):
        self.args.host, self.args.port = client.LOCAL
        with patch.object(client.subprocess, "Popen") as spawn, \
             patch.object(client.common.LiveInference, "connect_model", return_value=self.ws), \
             patch.object(client.common.LiveInference, "close"):
            self.assertIs(self.runtime.connect_model(), self.ws)
            self.runtime.close()
        spawn.assert_not_called()
        self.assertIsNone(self.runtime.cpu_process)

    def test_cleanup_still_runs_when_common_close_fails(self):
        child = self.runtime.cpu_process = Mock()
        with patch.object(client.common.LiveInference, "close", side_effect=RuntimeError("disconnect")), \
             self.assertRaisesRegex(RuntimeError, "disconnect"):
            self.runtime.close()
        child.stdin.close.assert_called_once()
        child.wait.assert_called_once_with(timeout=3)

    def test_wrong_checkpoint_is_rejected(self):
        self.ws.recv.return_value = client.common.msgpack_numpy.packb(dict(self.reply, checkpoint_step=30000))
        with self.assertRaises(ValueError):
            self.runtime.read_prediction(self.ws, time.time())

    def test_iml_reports_the_actual_inference_device(self):
        metadata = dict(model_type="act", config="act_piper_10k", checkpoint_step=10000,
                        action_dim=14, action_horizon=50, image_size=[240,320], fps=30,
                        camera_names=list(client.common.CAMERAS), action_type="absolute_joint_position",
                        joint_unit="radian", gripper_unit="meter",
                        state_order="left_joint_1..6,left_gripper,right_joint_1..6,right_gripper")
        for device, label in (("cuda", "IML GPU"), ("cpu", "IML CPU"), (None, "IML")):
            self.runtime.validate_server_metadata(dict(metadata, device=device))
            self.assertEqual(self.runtime.server_name, label)


if __name__ == "__main__":
    unittest.main()
