"""Shared ACT WebSocket policy client (single source of truth for ACT observation contract)."""

from __future__ import annotations

import socket
import struct
import sys
from typing import Any

import numpy as np

from piperx_toolkit.runtime.paths import ensure_repo_paths

ACT_CAMERA_MAP: tuple[tuple[str, str], ...] = (
    ("front", "cam_high"),
    ("left_wrist", "cam_left_wrist"),
    ("right_wrist", "cam_right_wrist"),
)


def validate_act_server_metadata(metadata: dict[str, Any]) -> tuple[int, int]:
    """Validate ACT WebSocket server handshake metadata and return `(image_height, image_width)`."""
    if metadata.get("model_type") != "act" or metadata.get("action_horizon") != 50:
        raise ValueError(
            "ACT client requires an ACT server (model_type='act', action_horizon=50)"
        )
    if metadata.get("joint_unit") != "radian" or metadata.get("gripper_unit") != "meter":
        raise ValueError("ACT server uses incompatible physical units (expected radian + meter)")
    image_size = metadata.get("image_size") or (240, 320)
    if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
        raise ValueError(f"Invalid ACT metadata image_size: {image_size!r}")
    height, width = int(image_size[0]), int(image_size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"ACT image_size must be positive, got {(height, width)!r}")
    return height, width


def _to_chw_rgb(image: np.ndarray, *, target_hw: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"ACT image must be 3D, got shape {arr.shape}")
    if arr.shape[-1] == 3:
        hwc = arr
    elif arr.shape[0] == 3:
        hwc = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"ACT image must have 3 RGB channels, got shape {arr.shape}")

    target_h, target_w = target_hw
    if hwc.shape[:2] != (target_h, target_w):
        try:
            import cv2

            hwc = cv2.resize(hwc, (target_w, target_h), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            hwc = np.asarray(
                Image.fromarray(hwc).resize((target_w, target_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    return np.ascontiguousarray(np.transpose(hwc, (2, 0, 1)), dtype=np.uint8)


def pack_act_observation(
    images: dict[str, np.ndarray],
    state: np.ndarray,
    *,
    image_size: tuple[int, int] = (240, 320),
    prompt: str = "",
) -> dict[str, Any]:
    """Pack canonical `(front, left_wrist, right_wrist)` + 14-dim state into ACT server wire format."""
    state_arr = np.asarray(state, dtype=np.float32).reshape(-1)
    if state_arr.shape != (14,) or not np.isfinite(state_arr).all():
        raise ValueError(f"ACT state must be finite shape (14,), got {state_arr.shape}")

    packed_images: dict[str, np.ndarray] = {}
    for canonical_key, act_key in ACT_CAMERA_MAP:
        raw = images.get(canonical_key)
        if raw is None:
            raw = images.get(f"{canonical_key}_color")
        if raw is None:
            raw = images.get(act_key)
        if raw is None:
            raise ValueError(
                f"ACT observation missing required camera {canonical_key!r} (or {act_key!r})"
            )
        packed_images[act_key] = _to_chw_rgb(raw, target_hw=image_size)

    payload: dict[str, Any] = {"state": state_arr, "images": packed_images}
    if prompt:
        payload["prompt"] = prompt
    return payload


class _TimedMsgpackWsClient:
    """Timeout-bounded WebSocket msgpack transport so stalled ACT servers cannot block safe_stop."""

    def __init__(self, host: str, port: int, *, timeout_s: float = 5.0) -> None:
        ensure_repo_paths()
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        self._msgpack = msgpack_numpy
        self._timeout_s = max(0.05, float(timeout_s))
        uri = host if host.startswith("ws") else f"ws://{host}:{int(port)}"
        self._ws = connect(
            uri,
            compression=None,
            max_size=16 * 1024 * 1024,
            open_timeout=self._timeout_s,
            close_timeout=min(2.0, self._timeout_s),
        )
        sock = getattr(self._ws, "socket", None)
        if sock is None or not hasattr(sock, "setsockopt"):
            self.close()
            raise RuntimeError("ACT WebSocket transport does not expose underlying socket for SO_SNDTIMEO")
        try:
            if sys.platform == "win32":
                ms = max(50, int(round(self._timeout_s * 1000.0)))
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("I", ms))
            else:
                sec = int(self._timeout_s)
                usec = int(round((self._timeout_s - sec) * 1_000_000))
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", sec, usec))
        except OSError as exc:
            self.close()
            raise RuntimeError(f"Failed to configure ACT socket send timeout ({self._timeout_s:.2f}s): {exc}") from exc
        raw_meta = self._ws.recv(timeout=self._timeout_s)
        if isinstance(raw_meta, str):
            raise RuntimeError(f"ACT server rejected handshake: {raw_meta}")
        meta = self._msgpack.unpackb(raw_meta)
        self._metadata = dict(meta) if isinstance(meta, dict) else {}

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(self._msgpack.packb(obs))
        response = self._ws.recv(timeout=self._timeout_s)
        if isinstance(response, str):
            raise RuntimeError(f"ACT server error: {response}")
        decoded = self._msgpack.unpackb(response)
        if not isinstance(decoded, dict):
            raise RuntimeError(f"ACT server returned unexpected payload type: {type(decoded).__name__}")
        return decoded

    def close(self) -> None:
        try:
            self._ws.close()
        except Exception:
            pass


class ActRemotePolicy:
    """WebSocket client matching `policies/act/serving/serve_act.py` exact wire protocol."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8002,
        prompt: str = "",
        exec_chunk_size: int = 15,
        infer_timeout_s: float = 5.0,
        client: Any | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.prompt = prompt
        self.exec_chunk_size = max(1, int(exec_chunk_size))
        self.infer_timeout_s = max(0.05, float(infer_timeout_s))
        if client is None:
            client = _TimedMsgpackWsClient(self.host, self.port, timeout_s=self.infer_timeout_s)
        self._client = client
        metadata = {}
        if hasattr(self._client, "get_server_metadata"):
            metadata = self._client.get_server_metadata() or {}
        if metadata:
            self._image_size = validate_act_server_metadata(metadata)
        else:
            self._image_size = (240, 320)
        self._metadata = dict(metadata)
        self._queue: list[np.ndarray] = []
        # Expose `action_queue` alias so shared runners clearing either `reset()` or `action_queue` stay in sync.
        self.action_queue = self._queue

    def get_server_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def needs_images(self) -> bool:
        return len(self._queue) == 0

    def reset(self) -> None:
        self._queue.clear()

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if not self._queue:
            obs = pack_act_observation(
                images,
                state,
                image_size=self._image_size,
                prompt=self.prompt,
            )
            result = self._client.infer(obs)
            actions = result.get("actions")
            if actions is None:
                raise RuntimeError(f"ACT server response missing 'actions': {list(result)}")
            arr = np.asarray(actions, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] < 14 or not np.isfinite(arr).all():
                raise RuntimeError(f"ACT server returned invalid actions shape/values: {arr.shape}")
            self._queue.extend(row.copy() for row in arr[: self.exec_chunk_size])
        return self._queue.pop(0)

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()
