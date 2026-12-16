"""Regression checks for ACT/VLA model separation and image compatibility."""
import importlib.util
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("act_live_test", ROOT / "deploy/windows/live_inference_act.py")
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


class ClientContractTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
