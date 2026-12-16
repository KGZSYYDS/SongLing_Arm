from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import inspect
import math
import os
import time
from typing import Any, Callable, Literal

import numpy as np

OpenPIObservationFormat = Literal["aloha", "piperx"]
REQUIRED_CAMERA_NAMES = ("front", "left_wrist", "right_wrist")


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


def _aloha_images(
    images: dict[str, np.ndarray],
    resize: int = 224,
    *,
    require_all_cameras: bool = False,
) -> dict[str, np.ndarray]:
    if require_all_cameras:
        missing = [cam for cam in REQUIRED_CAMERA_NAMES if cam not in images or images[cam] is None]
        if missing:
            raise ValueError(
                f"实机推理缺少必需相机画面 {missing}，拒绝静默补黑图送入模型！"
            )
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


def _piperx_observation_images(
    images: dict[str, np.ndarray],
    resize: int = 224,
    *,
    require_all_cameras: bool = False,
) -> dict[str, np.ndarray]:
    if require_all_cameras:
        missing = [cam for cam in REQUIRED_CAMERA_NAMES if cam not in images or images[cam] is None]
        if missing:
            raise ValueError(
                f"实机推理缺少必需相机画面 {missing}，拒绝静默补黑图送入模型！"
            )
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
        prefetch_lead_steps: int = 6,
        blend_steps: int = 4,
        infer_timeout_s: float = 5.0,
        connect_timeout_s: float | None = 15.0,
        control_hz: float = 30.0,
        require_all_cameras: bool = False,
        gripper_indices: tuple[int, ...] = (6, 13),
        action_validator: Callable[[np.ndarray], None] | None = None,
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
        if chunk_size is not None and exec_chunk_size is not None and exec_chunk_size > chunk_size:
            raise ValueError(
                f"exec_chunk_size ({exec_chunk_size}) must be <= chunk_size ({chunk_size})"
            )
        if prefetch_lead_steps < 1:
            raise ValueError(f"prefetch_lead_steps must be >= 1, got {prefetch_lead_steps}")
        if blend_steps < 0:
            raise ValueError(f"blend_steps must be >= 0, got {blend_steps}")
        if not math.isfinite(infer_timeout_s) or infer_timeout_s <= 0:
            raise ValueError(f"infer_timeout_s must be positive and finite, got {infer_timeout_s}")
        if not math.isfinite(control_hz) or control_hz <= 0:
            raise ValueError(f"control_hz must be positive and finite, got {control_hz}")
        self.chunk_size = chunk_size
        self.exec_chunk_size = exec_chunk_size
        self.async_prefetch = bool(async_prefetch)
        self.prefetch_lead_steps = int(prefetch_lead_steps)
        self.blend_steps = int(blend_steps)
        self.infer_timeout_s = float(infer_timeout_s)
        self.control_hz = float(control_hz)
        self.require_all_cameras = bool(require_all_cameras)
        self.gripper_indices = tuple(int(idx) for idx in gripper_indices)
        self.action_validator = action_validator
        ws_cls = websocket_client_policy.WebsocketClientPolicy
        ws_params = inspect.signature(ws_cls.__init__).parameters
        ws_kwargs: dict[str, Any] = {"host": host, "port": port, "api_key": api_key}
        if "open_timeout" in ws_params:
            ws_kwargs["open_timeout"] = min(10.0, self.infer_timeout_s * 2.0)
        if "recv_timeout" in ws_params:
            ws_kwargs["recv_timeout"] = self.infer_timeout_s
        if "connect_timeout_s" in ws_params:
            ws_kwargs["connect_timeout_s"] = connect_timeout_s
        self.client = ws_cls(**ws_kwargs)
        infer_params = inspect.signature(self.client.infer).parameters
        self._client_infer_accepts_timeout = (
            "timeout" in infer_params
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in infer_params.values())
        )
        self.action_queue: deque[np.ndarray] = deque()
        self.last_predict_source = "policy"
        self._step_index = 0
        self._next_prefetch_step = 0
        self._pending_future: Future[list[np.ndarray]] | None = None
        self._pending_submit_step = 0
        self._pending_submit_monotonic = 0.0
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="openpi-prefetch")
            if self.async_prefetch
            else None
        )

    def get_server_metadata(self) -> dict[str, Any]:
        if hasattr(self.client, "get_server_metadata"):
            return self.client.get_server_metadata()
        return {}

    def _close_client_transport(self) -> None:
        client = getattr(self, "client", None)
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    def close(self) -> None:
        self._pending_future = None
        self._close_client_transport()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def reset(self) -> None:
        self.action_queue.clear()
        if self._pending_future is not None and not self._pending_future.done():
            # 存在在途请求时必须中止底层连接，防止旧请求的回包污染下次 reset 后的通信
            self._close_client_transport()
        self._pending_future = None
        self._step_index = 0
        self._next_prefetch_step = 0
        self._pending_submit_monotonic = 0.0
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
        if not np.all(np.isfinite(state)):
            raise ValueError(f"Policy observation state contains NaN/Inf: {state.tolist()}")
        clean_prompt = self.prompt.strip() if isinstance(self.prompt, str) else ""
        require_all = bool(getattr(self, "require_all_cameras", False))
        if self.observation_format == "aloha":
            obs: dict[str, Any] = {
                "state": state,
                "images": _aloha_images(images, resize=self.resize, require_all_cameras=require_all),
            }
            if clean_prompt:
                obs["prompt"] = clean_prompt
            return obs
        if self.observation_format == "piperx":
            obs = {
                "observation.state": state,
                "observation/state": state,
            }
            if clean_prompt:
                obs["prompt"] = clean_prompt
            obs.update(_piperx_observation_images(images, resize=self.resize, require_all_cameras=require_all))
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
        if not np.all(np.isfinite(arr)):
            raise ValueError("OpenPI server returned non-finite (NaN/Inf) actions")
        validator = getattr(self, "action_validator", None)
        rows = [row.astype(np.float32).copy() for row in arr]
        if callable(validator):
            for row in rows:
                validator(row)
        return rows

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

    def _call_client_infer(self, obs: dict[str, Any]) -> Any:
        if getattr(self, "_client_infer_accepts_timeout", False):
            return self.client.infer(obs, timeout=self.infer_timeout_s)
        return self.client.infer(obs)

    def _infer_in_worker(self, images: dict[str, np.ndarray], state: np.ndarray) -> list[np.ndarray]:
        response = self._call_client_infer(self.make_observation(images, state))
        actions = self._split_actions(response)
        if not actions:
            raise ValueError("OpenPI server returned no actions")
        if self.chunk_size is not None:
            actions = actions[: self.chunk_size]
        if not actions:
            raise ValueError("No actions left after chunk truncation")
        return actions

    def _wait_future_with_budget(
        self,
        fut: Future[list[np.ndarray]],
        *,
        submit_monotonic: float,
    ) -> list[np.ndarray]:
        elapsed_wall = time.monotonic() - submit_monotonic
        if elapsed_wall > self.infer_timeout_s:
            self._close_client_transport()
            raise TimeoutError(
                f"Async inference exceeded total timeout budget ({elapsed_wall:.3f}s > {self.infer_timeout_s:.3f}s)"
            )
        remaining = self.infer_timeout_s - elapsed_wall
        try:
            return fut.result(timeout=max(0.001, remaining))
        except FuturesTimeoutError as exc:
            self._close_client_transport()
            raise TimeoutError(
                f"Async inference timed out after {time.monotonic() - submit_monotonic:.3f}s "
                f"(limit={self.infer_timeout_s:.3f}s)"
            ) from exc
        except Exception:
            self._close_client_transport()
            raise

    def _effective_elapsed_steps(self, *, submit_step: int, submit_monotonic: float, now_monotonic: float) -> int:
        step_elapsed = max(0, self._step_index - submit_step)
        wall_elapsed = int(round(max(0.0, now_monotonic - submit_monotonic) * self.control_hz))
        # 正常稳态允许 ±1 帧调度抖动保持步数精确；若墙钟明显领先于步数（如卡顿/阻塞），必须以墙钟为准防过期动作被采用
        if wall_elapsed > step_elapsed + 1:
            return wall_elapsed
        return step_elapsed

    def _install_async_chunk(self, actions: list[np.ndarray], *, elapsed_steps: int) -> np.ndarray:
        offset = max(0, int(elapsed_steps))
        if offset >= len(actions):
            raise RuntimeError(
                f"Async action chunk expired (elapsed_steps={offset} >= chunk_len={len(actions)})"
            )
        aligned = [a.copy() for a in actions[offset:]]
        if self.exec_chunk_size is not None:
            aligned = aligned[: self.exec_chunk_size]
        if not aligned:
            raise RuntimeError("No actions left after async exec_chunk_size truncation")
        validator = getattr(self, "action_validator", None)
        if callable(validator):
            for row in aligned:
                validator(row)
        if self.blend_steps > 0 and self.action_queue:
            old_tail = list(self.action_queue)
            blend_n = min(self.blend_steps, len(old_tail), len(aligned))
            for i in range(blend_n):
                w = float(i + 1) / float(blend_n + 1)
                new_action = aligned[i]
                mixed = ((1.0 - w) * old_tail[i] + w * new_action).astype(np.float32)
                # 仅对关节通道做跨块平滑过渡；夹爪通道采用时间对齐后的新目标，避免抓糖/交接半开半闭
                for g_idx in self.gripper_indices:
                    if 0 <= g_idx < mixed.shape[0]:
                        mixed[g_idx] = new_action[g_idx]
                aligned[i] = mixed
        self.action_queue = deque(aligned[1:])
        self._next_prefetch_step = self._step_index + self._replan_trigger_steps(len(aligned))
        return aligned[0]

    def _predict_async(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        assert self._executor is not None
        now_m = time.monotonic()

        # 0. 无论后台请求是否已完成，只要超过总墙钟超时预算一律丢弃并断连，绝不采用过期结果
        if self._pending_future is not None and (now_m - self._pending_submit_monotonic) > self.infer_timeout_s:
            self._pending_future = None
            self.action_queue.clear()
            self._close_client_transport()
            raise TimeoutError(
                f"Background inference timed out after {now_m - self._pending_submit_monotonic:.3f}s "
                f"(limit={self.infer_timeout_s:.3f}s)"
            )

        # 1. 若后台预取已完成，同时结合步数与墙钟年龄时间对齐并平滑接管队列
        if self._pending_future is not None and self._pending_future.done():
            fut = self._pending_future
            submit_step = self._pending_submit_step
            submit_m = self._pending_submit_monotonic
            self._pending_future = None
            new_actions = self._wait_future_with_budget(fut, submit_monotonic=submit_m)
            eff_elapsed = self._effective_elapsed_steps(
                submit_step=submit_step,
                submit_monotonic=submit_m,
                now_monotonic=time.monotonic(),
            )
            action = self._install_async_chunk(new_actions, elapsed_steps=eff_elapsed)
            self.last_predict_source = "policy_async"
            self._step_index += 1
            return action

        # 2. 若队列仍有余量：按需在后台触发下一次推理，本步零等待弹队头
        if self.action_queue:
            if self._pending_future is None and self._step_index >= self._next_prefetch_step:
                imgs_copy = {k: np.asarray(v).copy() for k, v in images.items()}
                state_copy = np.asarray(state, dtype=np.float32).copy()
                self._pending_submit_step = self._step_index
                self._pending_submit_monotonic = now_m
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
            submit_m = self._pending_submit_monotonic
            self._pending_future = None
            new_actions = self._wait_future_with_budget(fut, submit_monotonic=submit_m)
            # 队列耗尽阻塞期间 _step_index 停止增长，需同时用真实墙钟时间换算经过帧数，防止盲目消费过时动作
            step_elapsed = self._step_index - submit_step
            wall_elapsed = int(round(max(0.0, time.monotonic() - submit_m) * self.control_hz))
            action = self._install_async_chunk(new_actions, elapsed_steps=max(step_elapsed, wall_elapsed))
            self.last_predict_source = "policy_wait"
            self._step_index += 1
            return action

        imgs_copy = {k: np.asarray(v).copy() for k, v in images.items()}
        state_copy = np.asarray(state, dtype=np.float32).copy()
        submit_m = time.monotonic()
        fut = self._executor.submit(self._infer_in_worker, imgs_copy, state_copy)
        new_actions = self._wait_future_with_budget(fut, submit_monotonic=submit_m)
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
        response = self._call_client_infer(self.make_observation(images, state))
        self.last_predict_source = "policy"
        return self._enqueue_actions(self._split_actions(response))
