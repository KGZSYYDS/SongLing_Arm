from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np

MAX_INTERP_SUBSTEPS = 10
MIN_SUBSTEP_INTERVAL_S = 0.004


def default_state(obs: dict[str, np.ndarray], keys: tuple[str, ...] = ("left_joint_pos", "right_joint_pos")) -> np.ndarray:
    return np.concatenate([np.asarray(obs[key], dtype=np.float32).reshape(-1) for key in keys], axis=0)


def default_images(obs: dict[str, np.ndarray], cameras: tuple[str, ...] = ("front", "left_wrist", "right_wrist")) -> dict[str, np.ndarray]:
    return {cam: obs[f"{cam}_color"] for cam in cameras if f"{cam}_color" in obs}


def split_bimanual_action(action: np.ndarray) -> dict[str, np.ndarray | None]:
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] < 14:
        raise ValueError(f"Policy action must have at least 14 values, got {arr.shape[0]}")
    return {"left": arr[:7].copy(), "right": arr[7:14].copy()}


class NumpyReplayPolicy:
    def __init__(self, path: str):
        self.actions = np.load(path).astype(np.float32)
        self.idx = 0

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if self.idx >= len(self.actions):
            return self.actions[-1]
        action = self.actions[self.idx]
        self.idx += 1
        return action


def load_policy(path: str) -> Any:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return NumpyReplayPolicy(path)
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required to load non-.npy policies") from exc
    policy = torch.load(path, map_location="cpu")
    if hasattr(policy, "eval"):
        policy.eval()
    return policy


def predict_with_policy(policy: Any, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
    if hasattr(policy, "predict"):
        return np.asarray(policy.predict(images, state), dtype=np.float32)
    if callable(policy):
        try:
            return np.asarray(policy(images, state), dtype=np.float32)
        except TypeError:
            return np.asarray(policy(state), dtype=np.float32)
    raise TypeError("Policy must be callable or expose predict(images, state)")


def _clip_gripper(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(np.clip(value, low, high))


def _lowpass(
    current: np.ndarray,
    previous: np.ndarray | None,
    alpha: float,
) -> np.ndarray:
    if previous is None or alpha >= 1.0:
        return current
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return (alpha * current + (1.0 - alpha) * previous).astype(np.float32)


def _clip_vector_delta(delta: np.ndarray, max_norm: float) -> np.ndarray:
    if max_norm <= 0:
        return delta
    norm = float(np.linalg.norm(delta))
    if norm <= max_norm:
        return delta
    return (delta * (max_norm / norm)).astype(np.float32)


@dataclass
class ActionLimiter:
    max_joint_delta_rad: float = 0.15
    lowpass_alpha: float = 1.0

    def filter(self, action: dict[str, np.ndarray | None], current_obs: dict[str, np.ndarray], previous: dict[str, np.ndarray | None] | None) -> dict[str, np.ndarray | None]:
        return BimanualActionSmoother(
            action_mode="absolute_joint",
            max_joint_delta_rad=self.max_joint_delta_rad,
            lowpass_alpha=self.lowpass_alpha,
        ).filter(action, current_obs, previous)


@dataclass
class BimanualActionSmoother:
    """Mode-aware action smoothing for bimanual deployment."""

    action_mode: str = "absolute_joint"
    max_joint_delta_rad: float = 0.08
    max_eef_linear_delta_m: float = 0.03
    max_eef_angular_delta_rad: float = 0.15
    max_delta_eef_linear_m: float = 0.02
    max_delta_eef_angular_rad: float = 0.10
    max_gripper_delta: float = 0.15
    gripper_min: float = 0.0
    gripper_max: float = 1.0
    lowpass_alpha: float = 0.8

    def filter(
        self,
        action: dict[str, np.ndarray | None],
        current_obs: dict[str, np.ndarray],
        previous: dict[str, np.ndarray | None] | None,
    ) -> dict[str, np.ndarray | None]:
        mode = str(self.action_mode).strip().lower()
        out: dict[str, np.ndarray | None] = {"left": None, "right": None}
        for side in ("left", "right"):
            target = action.get(side)
            if target is None:
                continue
            prev = previous.get(side) if previous is not None else None
            if mode == "absolute_joint":
                smoothed = self._smooth_absolute_joint(target, current_obs, side, prev)
            elif mode == "absolute_eef":
                smoothed = self._smooth_absolute_eef(target, current_obs, side, prev)
            elif mode == "delta_eef":
                smoothed = self._smooth_delta_eef(target, prev)
            elif mode == "smooth_eef":
                smoothed = self._smooth_absolute_eef(target, current_obs, side, prev)
            else:
                raise ValueError(f"Unsupported action_mode for smoothing: {mode}")
            out[side] = smoothed
        return out

    def _smooth_absolute_joint(
        self,
        target: np.ndarray,
        current_obs: dict[str, np.ndarray],
        side: str,
        previous: np.ndarray | None,
    ) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32).copy()
        current = np.asarray(current_obs[f"{side}_joint_pos"], dtype=np.float32)
        # 先对 6 个关节做 EMA，再执行最终步长硬限幅，确保任何情况下都不会因 EMA 突破 max_joint_delta_rad；
        # 夹爪不经过关节 EMA，仅执行独立速率和物理范围限幅以保持清晰开合时序。
        if previous is not None and 0.0 < self.lowpass_alpha < 1.0:
            prev_arr = np.asarray(previous, dtype=np.float32)
            target[:6] = (self.lowpass_alpha * target[:6] + (1.0 - self.lowpass_alpha) * prev_arr[:6]).astype(np.float32)
        if self.max_joint_delta_rad > 0:
            delta = np.clip(target[:6] - current[:6], -self.max_joint_delta_rad, self.max_joint_delta_rad)
            target[:6] = current[:6] + delta
        target[6] = _clip_gripper(target[6], self.gripper_min, self.gripper_max)
        if self.max_gripper_delta > 0:
            gripper_delta = float(np.clip(target[6] - current[6], -self.max_gripper_delta, self.max_gripper_delta))
            target[6] = _clip_gripper(current[6] + gripper_delta, self.gripper_min, self.gripper_max)
        return target

    def _smooth_absolute_eef(
        self,
        target: np.ndarray,
        current_obs: dict[str, np.ndarray],
        side: str,
        previous: np.ndarray | None,
    ) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32).copy()
        target[6] = _clip_gripper(target[6], self.gripper_min, self.gripper_max)
        current = np.asarray(current_obs[f"{side}_eef_pos"], dtype=np.float32)
        linear_delta = _clip_vector_delta(target[:3] - current[:3], self.max_eef_linear_delta_m)
        angular_delta = _clip_vector_delta(target[3:6] - current[3:6], self.max_eef_angular_delta_rad)
        target[:3] = current[:3] + linear_delta
        target[3:6] = current[3:6] + angular_delta
        if self.max_gripper_delta > 0:
            gripper_delta = float(np.clip(target[6] - current[6], -self.max_gripper_delta, self.max_gripper_delta))
            target[6] = _clip_gripper(current[6] + gripper_delta, self.gripper_min, self.gripper_max)
        return _lowpass(target, previous, self.lowpass_alpha)

    def _smooth_delta_eef(self, delta: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
        delta = np.asarray(delta, dtype=np.float32).copy()
        delta[:3] = _clip_vector_delta(delta[:3], self.max_delta_eef_linear_m)
        delta[3:6] = _clip_vector_delta(delta[3:6], self.max_delta_eef_angular_rad)
        if self.max_gripper_delta > 0:
            delta[6] = float(np.clip(delta[6], -self.max_gripper_delta, self.max_gripper_delta))
        return _lowpass(delta, previous, self.lowpass_alpha)


def _read_observation(env: Any, *, include_camera: bool) -> dict[str, np.ndarray]:
    try:
        return env.get_observation(include_arm=True, include_camera=include_camera)
    except TypeError:
        return env.get_observation()


def _clamp_substep_vector_to_measured(
    vec: np.ndarray,
    measured: np.ndarray | None,
    *,
    max_joint_delta_rad: float | None,
    max_gripper_delta: float | None,
    gripper_min: float,
    gripper_max: float | None,
) -> np.ndarray:
    """将插值起点或子步目标约束在相对当前实测位置的硬限幅盒内，杜绝插值绕过安全限幅。"""
    out = np.asarray(vec, dtype=np.float32).reshape(-1).copy()
    if measured is not None:
        cur = np.asarray(measured, dtype=np.float32).reshape(-1)
        if max_joint_delta_rad is not None and max_joint_delta_rad > 0.0 and out.shape[0] >= 6 and cur.shape[0] >= 6:
            delta = np.clip(out[:6] - cur[:6], -float(max_joint_delta_rad), float(max_joint_delta_rad))
            out[:6] = (cur[:6] + delta).astype(np.float32)
        if out.shape[0] >= 7 and cur.shape[0] >= 7:
            if gripper_max is not None:
                out[6] = _clip_gripper(float(out[6]), gripper_min, gripper_max)
            if max_gripper_delta is not None and max_gripper_delta > 0.0:
                g_delta = float(np.clip(out[6] - cur[6], -float(max_gripper_delta), float(max_gripper_delta)))
                high = gripper_max if gripper_max is not None else float("inf")
                out[6] = float(np.clip(cur[6] + g_delta, gripper_min, high))
    elif gripper_max is not None and out.shape[0] >= 7:
        out[6] = _clip_gripper(float(out[6]), gripper_min, gripper_max)
    return out


def execute_action_with_interpolation_ex(
    env: Any,
    action: dict[str, np.ndarray | None],
    *,
    obs: dict[str, np.ndarray],
    previous_action: dict[str, np.ndarray | None] | None,
    action_mode: str,
    step_dt: float,
    interp_substeps: int = 1,
    cancel_check_fn: Callable[[], bool] | None = None,
    cancel_wait_fn: Callable[[float], bool] | None = None,
    pre_substep_guard: Callable[[], None] | None = None,
    step_deadline: float | None = None,
    task_deadline: float | None = None,
    max_joint_delta_rad: float | None = None,
    max_gripper_delta: float | None = None,
    gripper_min: float = 0.0,
    gripper_max: float | None = None,
    min_substep_interval_s: float = MIN_SUBSTEP_INTERVAL_S,
) -> Literal["completed", "canceled", "timeout"]:
    """在单控制周期内对 absolute_joint 执行 14 维同步线性微步插值下发（无跨拍累积滞后）。

    安全保障：
    - 校验 interp_substeps 上下限与模式合法性，非 absolute_joint 传入 >1 直接拒收；
    - 每次下发前与尾步结束后无条件检查取消、任务超时与运动模式守卫；
    - 起点与每帧微步相对当前实测位置受硬限幅约束，防止电机滞后时微步突破 max_joint_delta_rad；
    - 剩余时间不足时动态收缩微步数，保证名义子步间隔 >= min_substep_interval_s。
    """
    substeps = int(interp_substeps)
    if substeps < 1 or substeps > MAX_INTERP_SUBSTEPS:
        raise ValueError(
            f"interp_substeps must be in [1, {MAX_INTERP_SUBSTEPS}], got {interp_substeps!r}"
        )
    if substeps > 1 and action_mode != "absolute_joint":
        raise ValueError(
            f"interp_substeps={substeps} is only supported for action_mode='absolute_joint', got {action_mode!r}"
        )

    def _abort_state() -> Literal["canceled", "timeout"] | None:
        if cancel_check_fn is not None and cancel_check_fn():
            return "canceled"
        if task_deadline is not None and time.monotonic() >= float(task_deadline):
            return "timeout"
        return None

    def _send_single(frame: dict[str, np.ndarray | None]) -> Literal["completed", "canceled", "timeout"]:
        aborted = _abort_state()
        if aborted is not None:
            return aborted
        if pre_substep_guard is not None:
            pre_substep_guard()
            # 守卫阻塞期间若收到取消或超时，下发紧前必须立刻拦下
            aborted = _abort_state()
            if aborted is not None:
                return aborted
        env.step(frame, action_mode=action_mode, return_observation=False)
        aborted = _abort_state()
        if aborted is not None:
            return aborted
        return "completed"

    aborted = _abort_state()
    if aborted is not None:
        return aborted

    if substeps <= 1:
        return _send_single(action)

    t0 = time.monotonic()
    # 微步节奏预算仅由控制周期 step_deadline 决定，绝不因 task_deadline 临近而加速压缩发帧！
    if step_deadline is not None:
        budget = min(float(step_dt), max(0.0, float(step_deadline) - t0))
    else:
        budget = max(0.0, float(step_dt))

    min_dt = max(1e-4, float(min_substep_interval_s))
    effective_substeps = min(substeps, max(1, int(budget // min_dt)))
    if effective_substeps <= 1:
        return _send_single(action)

    measured: dict[str, np.ndarray | None] = {"left": None, "right": None}
    starts: dict[str, np.ndarray | None] = {"left": None, "right": None}
    targets: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side in ("left", "right"):
        tgt = action.get(side)
        if tgt is None:
            continue
        cur_raw = obs.get(f"{side}_joint_pos")
        cur_arr = np.asarray(cur_raw, dtype=np.float32).reshape(-1) if cur_raw is not None else None
        measured[side] = cur_arr
        tgt_arr = np.asarray(tgt, dtype=np.float32).reshape(-1)
        targets[side] = tgt_arr

        prev_val = previous_action.get(side) if previous_action is not None else None
        if prev_val is not None:
            raw_start = np.asarray(prev_val, dtype=np.float32).reshape(-1)
            # 先将上一拍起点钳制回相对当前实测位置的安全限幅盒内，保证任意凸组合微步不超限
            starts[side] = _clamp_substep_vector_to_measured(
                raw_start,
                cur_arr,
                max_joint_delta_rad=max_joint_delta_rad,
                max_gripper_delta=max_gripper_delta,
                gripper_min=gripper_min,
                gripper_max=gripper_max,
            )
        elif cur_arr is not None:
            starts[side] = cur_arr
        else:
            starts[side] = tgt_arr

    sub_dt = budget / float(effective_substeps)
    k = 1
    while k <= effective_substeps:
        aborted = _abort_state()
        if aborted is not None:
            return aborted
        if pre_substep_guard is not None:
            pre_substep_guard()
            # 守卫阻塞期间若触发取消或任务超时，env.step() 紧前再次拦截，绝不多发一帧
            aborted = _abort_state()
            if aborted is not None:
                return aborted

        frac = float(k) / float(effective_substeps)
        frame_action: dict[str, np.ndarray | None] = {"left": None, "right": None}
        for side in ("left", "right"):
            tgt_arr = targets[side]
            if tgt_arr is None:
                continue
            if k == effective_substeps:
                vec = tgt_arr.copy()
            else:
                start_arr = starts[side]
                assert start_arr is not None
                vec = (start_arr + frac * (tgt_arr - start_arr)).astype(np.float32)
            frame_action[side] = _clamp_substep_vector_to_measured(
                vec,
                measured[side],
                max_joint_delta_rad=max_joint_delta_rad,
                max_gripper_delta=max_gripper_delta,
                gripper_min=gripper_min,
                gripper_max=gripper_max,
            )

        # 组帧/限幅完成后、env.step() 紧前最后复检取消与任务超时，封堵中间耗时窗口
        aborted = _abort_state()
        if aborted is not None:
            return aborted

        env.step(frame_action, action_mode=action_mode, return_observation=False)

        aborted = _abort_state()
        if aborted is not None:
            return aborted

        if k >= effective_substeps:
            break

        # 若前序调用阻塞导致已越过中间槽位，跳过已过期中间帧，直接对齐下一实时槽位或末帧，避免密集补发
        now = time.monotonic()
        elapsed = max(0.0, now - t0)
        current_slot = int(elapsed // sub_dt) + 1
        next_k = min(effective_substeps, max(k + 1, current_slot + 1))
        target_send_time = t0 + float(next_k - 1) * sub_dt
        wait_s = target_send_time - now
        if task_deadline is not None:
            rem_task = float(task_deadline) - now
            if rem_task <= 0.0:
                return "timeout"
            wait_s = min(wait_s, rem_task)
        if wait_s > 0.0:
            if cancel_wait_fn is not None:
                if cancel_wait_fn(wait_s):
                    return "canceled"
            else:
                time.sleep(wait_s)
        elif cancel_check_fn is None and cancel_wait_fn is not None:
            # 即使超期 wait_s <= 0，也必须轮询一次 cancel_wait_fn(0.0) 防止取消漏检
            if cancel_wait_fn(0.0):
                return "canceled"
        aborted = _abort_state()
        if aborted is not None:
            return aborted
        # 唤醒后按实际时刻重新对齐槽位，防止系统调度超时唤醒后连续补发多个过期微步
        wake_elapsed = max(0.0, time.monotonic() - t0)
        wake_slot = int(wake_elapsed // sub_dt) + 1
        k = min(effective_substeps, max(next_k, wake_slot))
    return "completed"


def execute_action_with_interpolation(
    env: Any,
    action: dict[str, np.ndarray | None],
    *,
    obs: dict[str, np.ndarray],
    previous_action: dict[str, np.ndarray | None] | None,
    action_mode: str,
    step_dt: float,
    interp_substeps: int = 1,
    cancel_check_fn: Callable[[], bool] | None = None,
    cancel_wait_fn: Callable[[float], bool] | None = None,
    pre_substep_guard: Callable[[], None] | None = None,
    step_deadline: float | None = None,
    task_deadline: float | None = None,
    max_joint_delta_rad: float | None = None,
    max_gripper_delta: float | None = None,
    gripper_min: float = 0.0,
    gripper_max: float | None = None,
    min_substep_interval_s: float = MIN_SUBSTEP_INTERVAL_S,
) -> bool:
    """兼容旧布尔返回接口：True 表示完成，False 表示取消或超时中止。"""
    status = execute_action_with_interpolation_ex(
        env,
        action,
        obs=obs,
        previous_action=previous_action,
        action_mode=action_mode,
        step_dt=step_dt,
        interp_substeps=interp_substeps,
        cancel_check_fn=cancel_check_fn,
        cancel_wait_fn=cancel_wait_fn,
        pre_substep_guard=pre_substep_guard,
        step_deadline=step_deadline,
        task_deadline=task_deadline,
        max_joint_delta_rad=max_joint_delta_rad,
        max_gripper_delta=max_gripper_delta,
        gripper_min=gripper_min,
        gripper_max=gripper_max,
        min_substep_interval_s=min_substep_interval_s,
    )
    return status == "completed"


class PolicyRunner:
    def __init__(
        self,
        env,
        policy: Any | Callable[[dict[str, np.ndarray], np.ndarray], np.ndarray],
        action_mode: str = "absolute_joint",
        hz: float = 30.0,
        guard_motion_mode: bool = True,
        limiter: ActionLimiter | None = None,
        smoother: BimanualActionSmoother | None = None,
        smooth_actions: bool = True,
        execute: bool = True,
        print_every: int = 0,
        interp_substeps: int = 1,
        max_start_joint_diff_rad: float = 0.5,
    ):
        if not math.isfinite(hz) or hz <= 0.0:
            raise ValueError(f"hz must be positive and finite, got {hz!r}")
        if int(interp_substeps) < 1 or int(interp_substeps) > MAX_INTERP_SUBSTEPS:
            raise ValueError(
                f"interp_substeps must be in [1, {MAX_INTERP_SUBSTEPS}], got {interp_substeps!r}"
            )
        if int(interp_substeps) > 1 and str(action_mode).strip().lower() != "absolute_joint":
            raise ValueError(
                f"interp_substeps={interp_substeps} is only supported for action_mode='absolute_joint', got {action_mode!r}"
            )
        self.env = env
        self.policy = policy
        self.action_mode = action_mode
        self.hz = float(hz)
        self.guard_motion_mode = guard_motion_mode
        if smoother is not None:
            self.smoother = smoother
        elif limiter is not None:
            self.smoother = BimanualActionSmoother(
                action_mode=action_mode,
                max_joint_delta_rad=limiter.max_joint_delta_rad,
                lowpass_alpha=limiter.lowpass_alpha,
            )
        elif smooth_actions:
            self.smoother = BimanualActionSmoother(action_mode=action_mode)
        else:
            self.smoother = None
        self.execute = execute
        self.print_every = print_every
        self.interp_substeps = int(interp_substeps)
        self.max_start_joint_diff_rad = float(max_start_joint_diff_rad)
        self.overrun_count = 0

    def run(self, max_steps: int | None = None) -> None:
        from piperx_toolkit.deploy.preflight import check_start_joint_diff

        if self.execute and self.guard_motion_mode:
            self.env.guard_can_accept_motion()
        dt = 1.0 / self.hz
        previous_action: dict[str, np.ndarray | None] | None = None
        step = 0
        self.overrun_count = 0
        next_tick = time.monotonic()

        def _guard_substep() -> None:
            if self.guard_motion_mode and hasattr(self.env, "guard_can_accept_motion"):
                self.env.guard_can_accept_motion()
            if hasattr(self.env, "check_cameras_healthy"):
                self.env.check_cameras_healthy()

        try:
            while max_steps is None or step < max_steps:
                need_cam = bool(self.policy.needs_images()) if hasattr(self.policy, "needs_images") else True
                if not need_cam and self.execute and hasattr(self.env, "check_cameras_healthy"):
                    self.env.check_cameras_healthy()
                obs = _read_observation(self.env, include_camera=need_cam)
                if self.execute and self.guard_motion_mode and hasattr(self.env, "guard_can_accept_motion"):
                    self.env.guard_can_accept_motion()
                state = default_state(obs)
                images = default_images(obs)
                raw_action = predict_with_policy(self.policy, images, state)
                action = split_bimanual_action(raw_action)
                # 先对原始预测动作执行 14 维有限性与安全限位预检，绝不让平滑器裁剪掩盖模型的严重越界输出
                if hasattr(self.env, "validate_action"):
                    self.env.validate_action(action, action_mode=self.action_mode)
                # 正式第 0 步在平滑前复检首步位姿偏差，封堵预检清队列后的二次推理跳变
                if self.execute and step == 0:
                    check_start_joint_diff(
                        obs,
                        action,
                        execute=True,
                        action_mode=self.action_mode,
                        max_start_joint_diff_rad=self.max_start_joint_diff_rad,
                    )
                if self.smoother is not None:
                    action = self.smoother.filter(action, obs, previous_action)
                step_deadline = next_tick + dt
                if self.execute:
                    execute_action_with_interpolation_ex(
                        self.env,
                        action,
                        obs=obs,
                        previous_action=previous_action,
                        action_mode=self.action_mode,
                        step_dt=dt,
                        interp_substeps=self.interp_substeps,
                        pre_substep_guard=_guard_substep,
                        step_deadline=step_deadline,
                        max_joint_delta_rad=self.smoother.max_joint_delta_rad if self.smoother is not None else None,
                        max_gripper_delta=self.smoother.max_gripper_delta if self.smoother is not None else None,
                        gripper_min=self.smoother.gripper_min if self.smoother is not None else 0.0,
                        gripper_max=self.smoother.gripper_max if self.smoother is not None else None,
                    )
                if self.print_every > 0 and (step == 0 or (step + 1) % self.print_every == 0):
                    left = action["left"]
                    right = action["right"]
                    print(
                        f"step={step + 1:06d} "
                        f"left={np.array2string(left, precision=4, suppress_small=True) if left is not None else None} "
                        f"right={np.array2string(right, precision=4, suppress_small=True) if right is not None else None}"
                    )
                previous_action = action
                step += 1
                next_tick = step_deadline
                now = time.monotonic()
                sleep_s = next_tick - now
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    self.overrun_count += 1
                    # 超期后将节拍锚点重置到当前时间，避免之后为了“追账”连发积压步数
                    next_tick = now
        except KeyboardInterrupt:
            return
