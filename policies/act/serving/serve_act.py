"""GPU ACT inference server; no CAN or robot-control dependencies."""
import argparse
import json
import logging
from pathlib import Path
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
POLICY_ROOT = HERE.parent
PROJECT = HERE.parents[2]
def _resolve_default_training() -> Path:
    candidates = (
        POLICY_ROOT / "training",
        PROJECT / "act_training",
        PROJECT.parent / "songling_training_act_30000steps",
    )
    for cand in candidates:
        if (cand / "upstream_act").is_dir():
            return cand
    for cand in candidates:
        if cand.exists():
            return cand
    return POLICY_ROOT / "training"


DEFAULT_TRAINING = _resolve_default_training()
for _client_src in (
    PROJECT / "policies/openpi/packages/openpi-client/src",
    PROJECT / "vla/packages/openpi-client/src",
):
    if _client_src.is_dir() and str(_client_src) not in sys.path:
        sys.path.insert(0, str(_client_src))

import cv2
import numpy as np
import torch
from openpi_client import msgpack_numpy
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ORDER = "left_joint_1..6,left_gripper,right_joint_1..6,right_gripper"


def prepare_observation(observation, config):
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("state must be finite [14], joints radians and grippers meters")
    h, w = config["image_height"], config["image_width"]
    images = []
    for name in CAMERA_KEYS:
        image = np.asarray(observation["images"][name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"{name} must be RGB uint8 [3,H,W]")
        if not 0 < min(image.shape[1:]) <= max(image.shape[1:]) <= 4096:
            raise ValueError("Invalid image dimensions")
        if image.shape[1:] != (h, w):
            image = cv2.resize(image.transpose(1, 2, 0), (w, h),
                               interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
        images.append(image)
    return state[None], np.ascontiguousarray(np.stack(images)[None])


def make_handler(policy, metadata):
    lock = threading.Lock()

    def handler(connection):
        connection.send(msgpack_numpy.packb(metadata))
        count = 0
        try:
            for message in connection:
                try:
                    if not isinstance(message, bytes):
                        raise ValueError("Send binary msgpack observations")
                    start = time.perf_counter()
                    state, images = prepare_observation(msgpack_numpy.unpackb(message), policy.config)
                    with lock, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        inference_start = time.perf_counter()
                        actions = policy.predict(state, images)[0].float().cpu().numpy()
                    if actions.shape != (50, 14) or not np.isfinite(actions).all():
                        raise RuntimeError("ACT returned invalid actions")
                    result = {"actions": actions, "server_timing": {
                        "inference_ms": (time.perf_counter()-inference_start)*1000,
                        "total_ms": (time.perf_counter()-start)*1000},
                        "model_type": "act", "checkpoint_step": metadata["checkpoint_step"]}
                    connection.send(msgpack_numpy.packb(result))
                    count += 1
                    if count == 1 or count % 100 == 0:
                        logging.info("predictions=%d total_ms=%.2f", count, result["server_timing"]["total_ms"])
                except (KeyError, ValueError, TypeError) as exc:
                    connection.send(f"Invalid observation: {exc}")
                except Exception:
                    logging.exception("ACT inference failed")
                    connection.send("ACT inference failed; inspect server log")
        except ConnectionClosed:
            pass
    return handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING)
    ap.add_argument("--checkpoint", type=Path, default=PROJECT / "models/act_piper_30k/best.pt")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8002)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.path.insert(0, str(args.training_root))
    from act_policy import ACTInference
    if not torch.cuda.is_available():
        raise RuntimeError("ACT server requires the server CUDA environment")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    cv2.setNumThreads(1)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = {"model_type": "act", "config": "act_piper_30k", "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_step": ckpt["step"], "validation": ckpt.get("validation"),
                "action_dim": 14, "action_horizon": 50, "fps": 30, "state_order": ORDER,
                "joint_unit": "radian", "gripper_unit": "meter", "action_type": "absolute_joint_position",
                "action_mode": "absolute_joint", "observation_format": "act",
                "image_size": [ckpt["config"]["image_height"], ckpt["config"]["image_width"]],
                "camera_names": ckpt["config"]["camera_names"]}
    del ckpt
    policy = ACTInference(args.checkpoint, upstream=args.training_root / "upstream_act")
    dummy_state = policy.stats["state_mean"].cpu().numpy()[None]
    dummy_images = np.zeros((1, 3, 3, *metadata["image_size"]), dtype=np.uint8)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            output = policy.predict(dummy_state, dummy_images)
    assert output.shape == (1, 50, 14) and torch.isfinite(output).all()
    report_dir = HERE / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "server_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with serve(make_handler(policy, metadata), args.host, args.port, compression=None,
               max_size=16*1024*1024) as server:
        logging.info("READY ACT ws://%s:%d checkpoint_step=%s", args.host, args.port, metadata["checkpoint_step"])
        server.serve_forever()


if __name__ == "__main__":
    main()
