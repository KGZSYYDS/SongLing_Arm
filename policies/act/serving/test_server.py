"""Read-only LAN round-trip test using an existing captured observation."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / ".work/live-inference-deps"),
    str(ROOT / "policies/openpi/packages/openpi-client/src"),
    str(ROOT / "vla/packages/openpi-client/src"),
]

import cv2
import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="172.28.150.213")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--observation", type=Path, default=ROOT / ".work/live-inference/latest_observation.npz")
    ap.add_argument("--count", type=int, default=30)
    args = ap.parse_args()
    with np.load(args.observation, allow_pickle=False) as data:
        state = data["state"].copy()
        rgb = {c:data[c].copy() for c in ("front", "left_wrist", "right_wrist")}
    timings, server_ms = [], []
    with connect(f"ws://{args.host}:{args.port}", compression=None,
                 max_size=16*1024*1024, open_timeout=5) as ws:
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=5))
        assert metadata["model_type"] == "act" and metadata["action_horizon"] == 50
        h, w = metadata["image_size"]
        obs = {"state":state, "images":{
            key:np.ascontiguousarray(cv2.resize(rgb[c],(w,h),interpolation=cv2.INTER_AREA).transpose(2,0,1))
            for c,key in zip(rgb,("cam_high","cam_left_wrist","cam_right_wrist"))}}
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
            assert actions.shape == (50,14) and np.isfinite(actions).all()
            server_ms.append(result["server_timing"]["total_ms"])
    report = {"passed":True,"requests":args.count,"metadata":metadata,
              "round_trip_median_ms":float(np.median(timings)),
              "round_trip_p95_ms":float(np.percentile(timings,95)),
              "server_median_ms":float(np.median(server_ms)),
              "input_bytes":len(packed),"action_shape":list(actions.shape),"robot_commands_sent":0}
    output = ROOT / "act/reports"
    output.mkdir(exist_ok=True)
    (output/"server_smoke.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
