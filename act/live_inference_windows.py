"""ACT adapter: reuse verified capture/CAN/GUI with ACT's exact image transform."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data-collecting/scripts"))
# Import by file name to avoid this adapter shadowing the shared module.
import importlib.util
spec = importlib.util.spec_from_file_location("songling_live_common", ROOT / "data-collecting/scripts/live_inference_windows.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

import cv2
import numpy as np


class ACTLiveInference(common.LiveInference):
    def validate_server_metadata(self, metadata):
        if metadata.get("model_type") != "act" or metadata.get("action_horizon") != 50:
            raise ValueError("ACT client requires the ACT server on port 8002")
        if metadata.get("joint_unit") != "radian" or metadata.get("gripper_unit") != "meter":
            raise ValueError("ACT server uses incompatible physical units")
        self.image_height, self.image_width = metadata["image_size"]

    def prepare_request(self, observation):
        # Training uses OpenCV INTER_AREA to resize 640x480 -> 320x240 RGB.
        # Resizing here preserves that transform while reducing LAN traffic.
        images = {
            name: np.ascontiguousarray(cv2.resize(
                image.transpose(1, 2, 0), (self.image_width, self.image_height),
                interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
            for name, image in observation["images"].items()}
        return {**observation, "images": images}


def main(argv=None):
    return common.main(argv, runtime_class=ACTLiveInference, defaults={
        "port": 8002, "output": ROOT / ".work/live-act-inference",
        "policy_label": "ACT", "log_directory": ROOT / "logs/deployment-act",
        "inference_hz": 30.,
    })


if __name__ == "__main__":
    main()
