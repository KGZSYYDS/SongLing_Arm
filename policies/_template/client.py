"""Template WebSocket PolicyClient for adding a new System 1 policy (e.g., RUA, WAM).

Copy `policies/_template/` -> `policies/<policy_name>/` and customize:
1. `validate_server_metadata`: verify units, action_dim, action_horizon, and model_type.
2. `pack_observation`: adapt canonical `(front, left_wrist, right_wrist)` HWC RGB uint8
   images and 14-dim `(left_6+grip, right_6+grip)` rad/meter state to your server format.
3. Register the policy name in Robonix `plugins/vla/vla_skill/policies/`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from piperx_toolkit.runtime.paths import ensure_repo_paths

REQUIRED_CAMERAS = ("front", "left_wrist", "right_wrist")


class TemplateRemotePolicy:
    """Minimal contract-checked WebSocket policy client skeleton."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8003,
        prompt: str = "",
        exec_chunk_size: int = 16,
        client: Any | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.prompt = prompt
        self.exec_chunk_size = max(1, int(exec_chunk_size))
        if client is None:
            ensure_repo_paths()
            from openpi_client import websocket_client_policy

            client = websocket_client_policy.WebsocketClientPolicy(host=self.host, port=self.port)
        self._client = client
        self._metadata = dict(self._client.get_server_metadata() or {}) if hasattr(self._client, "get_server_metadata") else {}
        self._queue: list[np.ndarray] = []

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def needs_images(self) -> bool:
        return len(self._queue) == 0

    def reset(self) -> None:
        self._queue.clear()

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if not self._queue:
            state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
            if state_arr.shape != (14,) or not np.isfinite(state_arr).all():
                raise ValueError(f"state must be finite (14,), got {state_arr.shape}")
            obs = {
                "prompt": self.prompt,
                "state": state_arr,
                "images": {cam: np.asarray(images[cam], dtype=np.uint8) for cam in REQUIRED_CAMERAS if cam in images},
            }
            result = self._client.infer(obs)
            actions = np.asarray(result["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[1] < 14 or not np.isfinite(actions).all():
                raise RuntimeError(f"Policy server returned invalid actions: {actions.shape}")
            self._queue = [row.copy() for row in actions[: self.exec_chunk_size]]
        return self._queue.pop(0)

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()
