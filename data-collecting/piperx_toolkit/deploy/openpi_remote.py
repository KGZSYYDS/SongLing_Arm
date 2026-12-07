from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import os
from typing import Any, Literal

import numpy as np

OpenPIObservationFormat = Literal["aloha", "piperx"]


def _as_hwc_uint8(image: np.ndarray, resize: int = 224) -> np.ndarray:
    from openpi_client import image_tools

    arr = np.asarray(image)
    if arr.ndim != 3:
        raise ValueError(f"Expected image with shape HWC or CHW, got {arr.shape}")
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = arr.transpose(1, 2, 0)
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got {arr.shape}")
    arr = image_tools.convert_to_uint8(arr)
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(arr, resize, resize))


def _black_hwc(resize: int = 224) -> np.ndarray:
    return np.zeros((resize, resize, 3), dtype=np.uint8)


def _env_int(*names: str) -> int | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            continue
        return int(raw)
    return None


def _aloha_images(images: dict[str, np.ndarray], resize: int = 224) -> dict[str, np.ndarray]:
    front = _as_hwc_uint8(images["front"], resize=resize) if "front" in images else _black_hwc(resize)
    left_wrist = (
        _as_hwc_uint8(images["left_wrist"], resize=resize) if "left_wrist" in images else _black_hwc(resize)
    )
    right_wrist = (
        _as_hwc_uint8(images["right_wrist"], resize=resize) if "right_wrist" in images else _black_hwc(resize)
    )
    black = _black_hwc(resize)
    return {
        "cam_high": front.transpose(2, 0, 1),
        "cam_low": black.transpose(2, 0, 1),
        "cam_left_wrist": left_wrist.transpose(2, 0, 1),
        "cam_right_wrist": right_wrist.transpose(2, 0, 1),
    }


def _piperx_observation_images(images: dict[str, np.ndarray], resize: int = 224) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    aliases = {
        "front": ("observation.images.front", "observation/image"),
        "left_wrist": ("observation.images.left_wrist", "observation/left_wrist_image"),
        "right_wrist": ("observation.images.right_wrist", "observation/right_wrist_image"),
    }
    for name, keys in aliases.items():
        img = _as_hwc_uint8(images[name], resize=resize) if name in images else _black_hwc(resize)
        for key in keys:
            out[key] = img
    return out


class OpenPIRemotePolicy:
    """Thin wrapper around openpi-client's websocket policy client."""

    def __init__(
        self,
        host: str,
        port: int = 8000,
        api_key: str | None = None,
        prompt: str = "",
        observation_format: OpenPIObservationFormat = "aloha",
        resize: int = 224,
        action_dim: int | None = None,
        chunk_size: int | None = None,
        exec_chunk_size: int | None = None,
        async_prefetch: bool = False,
        prefetch_lead_steps: int = 12,
        blend_steps: int = 4,
    ):
        from openpi_client import websocket_client_policy

        self.host = host
        self.port = port
        self.prompt = prompt
        self.observation_format = observation_format
        self.resize = resize
        self.action_dim = action_dim
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if exec_chunk_size is None:
            exec_chunk_size = _env_int("PIPERX_OPENPI_EXEC_CHUNK_SIZE", "PIPERX_EXEC_CHUNK_SIZE")
        if exec_chunk_size is not None and exec_chunk_size < 1:
            raise ValueError(f"exec_chunk_size must be >= 1, got {exec_chunk_size}")
        if prefetch_lead_steps < 1:
            raise ValueError(f"prefetch_lead_steps must be >= 1, got {prefetch_lead_steps}")
        if blend_steps < 0:
            raise ValueError(f"blend_steps must be >= 0, got {blend_steps}")
        self.chunk_size = chunk_size
        self.exec_chunk_size = exec_chunk_size
        self.async_prefetch = bool(async_prefetch)
        self.prefetch_lead_steps = int(prefetch_lead_steps)
        self.blend_steps = int(blend_steps)
        self.client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port, api_key=api_key)
        self.action_queue: deque[np.ndarray] = deque()
        self.last_predict_source = "policy"
        self._step_index = 0
        self._next_prefetch_step = 0
        self._pending_future: Future[list[np.ndarray]] | None = None
        self._pending_submit_step = 0
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="openpi-prefetch")
            if self.async_prefetch
            else None
        )

    def get_server_metadata(self) -> dict[str, Any]:
        if hasattr(self.client, "get_server_metadata"):
            return self.client.get_server_metadata()
        return {}

    def close(self) -> None:
        self._pending_future = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def reset(self) -> None:
        self.action_queue.clear()
        self._pending_future = None
        self._step_index = 0
        self._next_prefetch_step = 0
        if hasattr(self.client, "reset"):
            self.client.reset()

    def needs_images(self) -> bool:
        """指示下一步调用 predict() 前是否需要采集相机画面。"""
        if not self.action_queue:
            return True
        if self.async_prefetch and self._pending_future is None and self._step_index >= self._next_prefetch_step:
            return True
        return False

    def make_observation(self, images: dict[str, np.ndarray], state: np.ndarray) -> dict[str, Any]:
        state = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.observation_format == "aloha":
            return {
                "state": state,
                "images": _aloha_images(images, resize=self.resize),
                "prompt": self.prompt,
            }
        if self.observation_format == "piperx":
            obs: dict[str, Any] = {
                "observation.state": state,
                "observation/state": state,
                "prompt": self.prompt,
            }
            obs.update(_piperx_observation_images(images, resize=self.resize))
            return obs
        raise ValueError(f"Unsupported OpenPI observation format: {self.observation_format}")

    def _split_actions(self, value: Any) -> list[np.ndarray]:
        if isinstance(value, dict):
            for key in ("actions", "action", "prediction"):
                if key in value:
                    value = value[key]
                    break
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported OpenPI action shape: {arr.shape}")
        if self.action_dim is not None:
            if arr.shape[-1] < self.action_dim:
                raise ValueError(f"OpenPI action dim {arr.shape[-1]} is smaller than requested {self.action_dim}")
            arr = arr[:, : self.action_dim]
        return [row.astype(np.float32).copy() for row in arr]

    def _enqueue_actions(self, actions: list[np.ndarray]) -> np.ndarray:
        if not actions:
            raise ValueError("OpenPI server returned no actions")
        if self.chunk_size is not None:
            actions = actions[: self.chunk_size]
        if self.exec_chunk_size is not None:
            actions = actions[: self.exec_chunk_size]
        if not actions:
            raise ValueError("No actions left after chunk truncation")
        self.action_queue.extend(actions[1:])
        return actions[0]

    def _replan_trigger_steps(self, available_len: int) -> int:
        target = available_len
        if self.chunk_size is not None:
            target = min(target, self.chunk_size)
        if self.exec_chunk_size is not None:
            target = min(target, self.exec_chunk_size)
        return max(1, target - self.prefetch_lead_steps)

    def _infer_in_worker(self, images: dict[str, np.ndarray], state: np.ndarray) -> list[np.ndarray]:
        response = self.client.infer(self.make_observation(images, state))
        actions = self._split_actions(response)
        if not actions:
            raise ValueError("OpenPI server returned no actions")
        if self.chunk_size is not None:
            actions = actions[: self.chunk_size]
        if not actions:
            raise ValueError("No actions left after chunk truncation")
        return actions

    def _install_async_chunk(self, actions: list[np.ndarray], *, elapsed_steps: int) -> np.ndarray:
        offset = min(max(0, elapsed_steps), len(actions) - 1)
        aligned = [a.copy() for a in actions[offset:]]
        if self.blend_steps > 0 and self.action_queue:
            old_tail = list(self.action_queue)
            blend_n = min(self.blend_steps, len(old_tail), len(aligned))
            for i in range(blend_n):
                w = float(i + 1) / float(blend_n + 1)
                aligned[i] = ((1.0 - w) * old_tail[i] + w * aligned[i]).astype(np.float32)
        self.action_queue = deque(aligned[1:])
        self._next_prefetch_step = self._step_index + self._replan_trigger_steps(len(aligned))
        return aligned[0]

    def _predict_async(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        assert self._executor is not None

        # 1. 若后台预取已完成，按已流逝步数时间对齐并平滑接管队列
        if self._pending_future is not None and self._pending_future.done():
            fut = self._pending_future
            submit_step = self._pending_submit_step
            self._pending_future = None
            new_actions = fut.result()
            action = self._install_async_chunk(new_actions, elapsed_steps=self._step_index - submit_step)
            self.last_predict_source = "policy_async"
            self._step_index += 1
            return action

        # 2. 若队列仍有余量：按需在后台触发下一次推理，本步零等待弹队头
        if self.action_queue:
            if self._pending_future is None and self._step_index >= self._next_prefetch_step:
                imgs_copy = {k: np.asarray(v).copy() for k, v in images.items()}
                state_copy = np.asarray(state, dtype=np.float32).copy()
                self._pending_submit_step = self._step_index
                self._pending_future = self._executor.submit(self._infer_in_worker, imgs_copy, state_copy)
                self.last_predict_source = "queue_prefetch"
            else:
                self.last_predict_source = "queue"
            self._step_index += 1
            return self.action_queue.popleft()

        # 3. 队列耗尽（首次调用或罕见长尾超时）：等待在途结果或同步发起一次
        if self._pending_future is not None:
            fut = self._pending_future
            submit_step = self._pending_submit_step
            self._pending_future = None
            new_actions = fut.result()
            action = self._install_async_chunk(new_actions, elapsed_steps=self._step_index - submit_step)
            self.last_predict_source = "policy_wait"
            self._step_index += 1
            return action

        imgs_copy = {k: np.asarray(v).copy() for k, v in images.items()}
        state_copy = np.asarray(state, dtype=np.float32).copy()
        new_actions = self._executor.submit(self._infer_in_worker, imgs_copy, state_copy).result()
        action = self._install_async_chunk(new_actions, elapsed_steps=0)
        self.last_predict_source = "policy"
        self._step_index += 1
        return action

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if self.async_prefetch:
            return self._predict_async(images, state)
        if self.action_queue:
            self.last_predict_source = "queue"
            return self.action_queue.popleft()
        response = self.client.infer(self.make_observation(images, state))
        self.last_predict_source = "policy"
        return self._enqueue_actions(self._split_actions(response))
