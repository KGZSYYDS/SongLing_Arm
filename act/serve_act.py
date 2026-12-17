"""ACT inference server for CPU or CUDA, independent of CAN and robot control."""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time


def _exit_with_deployment():
    # Blocking on stdin can stall DLL initialization on Windows.
    import _winapi
    import msvcrt

    try:
        pipe = msvcrt.get_osfhandle(0)
        while True:
            _winapi.PeekNamedPipe(pipe, 0)
            time.sleep(.2)
    except BrokenPipeError:
        pass
    except OSError:
        logging.exception("CPU server lost its deployment pipe")
        os._exit(1)
    os._exit(0)


if __name__ == "__main__" and sys.platform == "win32" and os.environ.pop("SONGLING_ACT_MANAGED", None) == "1":
    threading.Thread(target=_exit_with_deployment, daemon=True).start()


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_TRAINING = (PROJECT / "act_training" if (PROJECT / "act_training").exists()
                    else PROJECT.parent / "songling_training_act_30000steps")
sys.path.insert(0, str(PROJECT / "vla/packages/openpi-client/src"))

import cv2
import numpy as np
import torch
from openpi_client import msgpack_numpy
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
ORDER = "left_joint_1..6,left_gripper,right_joint_1..6,right_gripper"


def prepare_observation(observation, config):
    # Msgpack may expose a read-only buffer. CPU tensors share their NumPy storage.
    state = np.array(observation["state"], dtype=np.float32, copy=True)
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


def predict(policy, state, images):
    with torch.autocast(policy.device, dtype=torch.bfloat16, enabled=policy.device == "cuda"):
        actions = policy.predict(state, images)[0].float().cpu().numpy()
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise RuntimeError("ACT returned invalid actions")
    return actions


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
                    with lock:
                        inference_start = time.perf_counter()
                        actions = predict(policy, state, images)
                    result = {"actions": actions, "server_timing": {
                        "inference_ms": (time.perf_counter()-inference_start)*1000,
                        "total_ms": (time.perf_counter()-start)*1000},
                        "model_type": "act", "checkpoint_step": metadata["checkpoint_step"]}
                    connection.send(msgpack_numpy.packb(result))
                    count += 1
                    if count == 1 or count % 100 == 0:
                        logging.info("predictions=%d total_ms=%.2f", count, result["server_timing"]["total_ms"])
                except ConnectionClosed:
                    return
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
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()
    cpu = args.device == "cpu"
    if args.checkpoint is None:
        args.checkpoint = PROJECT / "models" / ("act_piper_10k" if cpu else "act_piper_30k") / "best.pt"
    if args.host is None:
        args.host = "127.0.0.1" if cpu else "0.0.0.0"
    if args.port is None:
        args.port = 8004 if cpu else 8002
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.path.insert(0, str(args.training_root))
    from act_policy import ACTInference
    if not cpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. For local CPU inference use --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(min(torch.get_num_threads(), 8) if cpu else 4)
    cv2.setNumThreads(1)
    policy = ACTInference(args.checkpoint, device=args.device, upstream=args.training_root / "upstream_act")
    metadata = {"model_type": "act", "config": args.checkpoint.resolve().parent.name,
                "device": args.device, "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_step": policy.step, "validation": policy.validation,
                "action_dim": 14, "action_horizon": 50, "fps": 30, "state_order": ORDER,
                "joint_unit": "radian", "gripper_unit": "meter", "action_type": "absolute_joint_position",
                "image_size": [policy.config["image_height"], policy.config["image_width"]],
                "camera_names": policy.config["camera_names"]}
    dummy_state = policy.stats["state_mean"].cpu().numpy()[None]
    dummy_images = np.zeros((1, 3, 3, *metadata["image_size"]), dtype=np.uint8)
    for _ in range(2 if cpu else 10):
        predict(policy, dummy_state, dummy_images)
    report_dir = HERE / "reports"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "server_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with serve(make_handler(policy, metadata), args.host, args.port, compression=None,
               max_size=16*1024*1024) as server:
        logging.info("READY ACT ws://%s:%d checkpoint_step=%s", args.host, args.port, metadata["checkpoint_step"])
        server.serve_forever()


if __name__ == "__main__":
    main()
