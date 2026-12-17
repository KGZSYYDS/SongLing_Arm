"""Test ACT over the LAN with synthetic input or a recorded observation."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "local/live-inference-deps"), str(ROOT / "vla/packages/openpi-client/src")]

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="172.28.150.213")
    ap.add_argument("--port", type=int, default=8002)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--synthetic", action="store_true", help="Send zeros without cameras or a recording")
    source.add_argument("--observation", type=Path, default=ROOT / ".work/live-inference/latest_observation.npz")
    ap.add_argument("--count", type=int, default=30)
    args = ap.parse_args()
    if args.count < 1:
        ap.error("--count must be positive")
    cameras = {"front": "cam_high", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
    if args.synthetic:
        state = np.zeros(14, dtype=np.float32)
        rgb = {c: np.zeros((3, 240, 320), dtype=np.uint8) for c in cameras}
    else:
        import cv2
        with np.load(args.observation, allow_pickle=False) as data:
            state = data["state"].copy()
            rgb = {c: data[c].copy() for c in cameras}
    timings, server_ms = [], []
    with connect(f"ws://{args.host}:{args.port}", compression=None,
                 max_size=16*1024*1024, open_timeout=5) as ws:
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=5))
        if metadata.get("model_type") != "act" or metadata.get("action_horizon") != 50:
            raise ValueError("Expected an ACT service with a 50-frame horizon")
        metadata.pop("checkpoint", None)
        h, w = metadata["image_size"]
        if args.synthetic:
            if (h, w) != (240, 320):
                raise ValueError("Expected 240x320 images")
        else:
            rgb = {c: np.ascontiguousarray(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
                   for c, im in rgb.items()}
        obs = {"state": state, "images": {key: rgb[c] for c, key in cameras.items()}}
        packed = msgpack_numpy.packb(obs)
        for _ in range(args.count):
            tick = time.perf_counter()
            ws.send(packed)
            result = ws.recv(timeout=15)
            if isinstance(result, str):
                raise RuntimeError(result)
            result = msgpack_numpy.unpackb(result)
            timings.append((time.perf_counter()-tick)*1000)
            actions = np.asarray(result["actions"])
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError("Expected 50 finite 14-dimensional actions")
            server_ms.append(result["server_timing"]["total_ms"])
    report = {"passed":True,"requests":args.count,"metadata":metadata,
              "round_trip_median_ms":float(np.median(timings)),
              "round_trip_p95_ms":float(np.percentile(timings,95)),
              "server_median_ms":float(np.median(server_ms)),
              "input_bytes":len(packed),"action_shape":list(actions.shape),"robot_commands_sent":0}
    if not args.synthetic:
        output = ROOT / "act/reports"
        output.mkdir(exist_ok=True)
        (output/"server_smoke.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
