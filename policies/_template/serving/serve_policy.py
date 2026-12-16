"""Template WebSocket policy server implementing the standard SongLing/Robonix contract.

All System 1 policies (π0.5/OpenPI, ACT, RUA, WAM, ...) follow the same physical contract:
- State: 14-dim float32 [left_j1..6(rad), left_grip(m), right_j1..6(rad), right_grip(m)]
- Actions: (H, 14) float32 absolute joint targets in the same order & units
- Handshake metadata MUST include all 6 strict contract fields so实机 preflight can verify safety.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "policies/openpi/packages/openpi-client/src", REPO_ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from openpi_client import msgpack_numpy  # noqa: E402
from websockets.sync.server import serve  # noqa: E402


def build_metadata(*, model_type: str = "custom", action_horizon: int = 50) -> dict:
    return {
        "model_type": model_type,
        "gripper_unit": "meter",
        "joint_unit": "radian",
        "action_dim": 14,
        "action_mode": "absolute_joint",
        "observation_format": "aloha",
        "action_horizon": int(action_horizon),
    }


def infer_actions(observation: dict, *, action_horizon: int = 50) -> np.ndarray:
    """Replace this stub with real model inference returning shape `(H, 14)` float32."""
    state = np.asarray(observation["state"], dtype=np.float32).reshape(14)
    return np.repeat(state[None, :], action_horizon, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--horizon", type=int, default=50)
    args = parser.parse_args()

    metadata = build_metadata(action_horizon=args.horizon)

    def handler(ws):
        ws.send(msgpack_numpy.packb(metadata))
        for raw in ws:
            obs = msgpack_numpy.unpackb(raw)
            actions = infer_actions(obs, action_horizon=args.horizon)
            ws.send(msgpack_numpy.packb({"actions": actions}))

    with serve(handler, args.host, args.port, compression=None, max_size=16 * 1024 * 1024) as server:
        print(f"READY template policy server on ws://{args.host}:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
