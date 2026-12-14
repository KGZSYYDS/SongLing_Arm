"""异步 VLA 控制循环管理模块（不依赖 robonix_api，可独立单元测试）。

复用 SongLing_Arm/data-collecting/piperx_toolkit 现有的：
- DualPiperXEnv / load_env_config（硬件与 mock 环境）
- OpenPIRemotePolicy（APXinf-robo / OpenPI WebSocket 客户端 + 异步预取 + 平滑拼接）
- BimanualActionSmoother（关节/夹爪限速 + 低通滤波保护）
"""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger("piper_vla.runner")

# 自动将主仓库中的控制库与 openpi-client 加入 sys.path，避免重复代码
REPO_ROOT = Path(__file__).resolve().parents[5]
TOOLKIT_ROOT = REPO_ROOT / "data-collecting"
for _p in (
    REPO_ROOT / "vla" / "packages" / "openpi-client" / "src",
    REPO_ROOT / "piper_sdk",
    TOOLKIT_ROOT,
    REPO_ROOT,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from piperx_toolkit import DualPiperXEnv  # noqa: E402
from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy  # noqa: E402
from piperx_toolkit.deploy.policy_runner import (  # noqa: E402
    BimanualActionSmoother,
    _read_observation,
    default_images,
    default_state,
    predict_with_policy,
    split_bimanual_action,
)
from piperx_toolkit.env.cameras import CameraConfig  # noqa: E402
from piperx_toolkit.utils.config import load_env_config  # noqa: E402

VALID_POLICY_MODES = ("mock", "openpi")
VALID_ACTION_MODES = ("absolute_joint", "absolute_eef", "smooth_eef", "delta_eef")


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _as_str(value: Any, default: str) -> str:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip()


@dataclass
class VlaSkillConfig:
    """piper_vla Skill 运行配置（可通过 manifest config 与环境变量覆盖）。"""

    # 策略后端："mock"（本地零依赖模拟）或 "openpi"（连 Thor APXinf-robo/OpenPI WS）
    policy_mode: str = "mock"
    policy_host: str = "127.0.0.1"
    policy_port: int = 8000
    observation_format: str = "aloha"
    image_resize: int = 224
    action_dim: int = 14
    chunk_size: int = 50
    exec_chunk_size: int = 15
    async_prefetch: bool = True
    prefetch_lead_steps: int = 6
    chunk_blend_steps: int = 4

    # 硬件环境配置（默认 mock + dry-run，确保未显式授权时绝不上电）
    env_config_path: str = str(TOOLKIT_ROOT / "configs" / "dual_piperx.yaml")
    desktop_config_path: str = ""
    backend: str = "mock"          # "mock" | "sdk"
    camera_backend: str = "mock"   # "mock" | "realsense" | "opencv"
    left_can: str = ""
    right_can: str = ""
    gripper_unit: str = "meter"    # 与 pi05/APXinf 模型保持 meter 对齐
    speed_ratio: int = 100
    action_mode: str = "absolute_joint"

    # 控制循环与安全保护参数
    hz: float = 30.0
    default_max_steps: int = 60
    default_timeout_s: float = 30.0
    allow_execute: bool = False    # 硬件总安全锁：false 时任何请求都不会真正下发动作
    default_execute: bool = False
    guard_motion_mode: bool = True
    smooth_actions: bool = True
    lowpass_alpha: float = 0.8
    max_joint_delta_rad: float = 0.08
    max_gripper_delta: float = 0.025

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None = None) -> "VlaSkillConfig":
        cfg = raw or {}
        policy_mode = _as_str(
            cfg.get("policy_mode"),
            os.environ.get("PIPER_VLA_POLICY_MODE", "mock"),
        ).lower()
        if policy_mode not in VALID_POLICY_MODES:
            raise ValueError(f"不支持的 policy_mode={policy_mode!r}，可选 {VALID_POLICY_MODES}")

        action_mode = _as_str(
            cfg.get("action_mode"),
            os.environ.get("PIPER_VLA_ACTION_MODE", "absolute_joint"),
        ).lower()
        if action_mode not in VALID_ACTION_MODES:
            raise ValueError(f"不支持的 action_mode={action_mode!r}，可选 {VALID_ACTION_MODES}")

        gripper_unit = _as_str(
            cfg.get("gripper_unit"),
            os.environ.get("PIPER_VLA_GRIPPER_UNIT", "meter"),
        ).lower()
        default_max_gripper_delta = 0.025 if gripper_unit == "meter" else 0.3

        return cls(
            policy_mode=policy_mode,
            policy_host=_as_str(
                cfg.get("policy_host"),
                os.environ.get("PIPER_VLA_HOST", "127.0.0.1"),
            ),
            policy_port=_as_int(
                cfg.get("policy_port"),
                int(os.environ.get("PIPER_VLA_PORT", "8000")),
            ),
            observation_format=_as_str(cfg.get("observation_format"), "aloha"),
            image_resize=_as_int(cfg.get("image_resize"), 224),
            action_dim=_as_int(cfg.get("action_dim"), 14),
            chunk_size=_as_int(cfg.get("chunk_size"), 50),
            exec_chunk_size=_as_int(cfg.get("exec_chunk_size"), 15),
            async_prefetch=_as_bool(cfg.get("async_prefetch"), True),
            prefetch_lead_steps=_as_int(cfg.get("prefetch_lead_steps"), 6),
            chunk_blend_steps=_as_int(cfg.get("chunk_blend_steps"), 4),
            env_config_path=_as_str(
                cfg.get("env_config_path"),
                str(TOOLKIT_ROOT / "configs" / "dual_piperx.yaml"),
            ),
            desktop_config_path=_as_str(
                cfg.get("desktop_config_path"),
                os.environ.get("PIPER_VLA_DESKTOP_CONFIG", ""),
            ),
            backend=_as_str(
                cfg.get("backend"),
                os.environ.get("PIPER_VLA_BACKEND", "mock"),
            ).lower(),
            camera_backend=_as_str(
                cfg.get("camera_backend"),
                os.environ.get("PIPER_VLA_CAMERA_BACKEND", "mock"),
            ).lower(),
            left_can=_as_str(
                cfg.get("left_can"),
                os.environ.get("PIPER_VLA_LEFT_CAN", ""),
            ),
            right_can=_as_str(
                cfg.get("right_can"),
                os.environ.get("PIPER_VLA_RIGHT_CAN", ""),
            ),
            gripper_unit=gripper_unit,
            speed_ratio=_as_int(cfg.get("speed_ratio"), 100),
            action_mode=action_mode,
            hz=max(1.0, _as_float(cfg.get("hz"), 30.0)),
            default_max_steps=max(1, _as_int(cfg.get("default_max_steps"), 60)),
            default_timeout_s=max(1.0, _as_float(cfg.get("default_timeout_s"), 30.0)),
            allow_execute=_as_bool(
                cfg.get("allow_execute"),
                _as_bool(os.environ.get("PIPER_VLA_ALLOW_EXECUTE"), False),
            ),
            default_execute=_as_bool(cfg.get("default_execute"), False),
            guard_motion_mode=_as_bool(cfg.get("guard_motion_mode"), True),
            smooth_actions=_as_bool(cfg.get("smooth_actions"), True),
            lowpass_alpha=_as_float(cfg.get("lowpass_alpha"), 0.8),
            max_joint_delta_rad=_as_float(cfg.get("max_joint_delta_rad"), 0.08),
            max_gripper_delta=_as_float(
                cfg.get("max_gripper_delta"), default_max_gripper_delta
            ),
        )


class MockVlaPolicy:
    """离线 Mock 策略：回传当前观测状态加微小平滑增量，用于零硬件单测与流水线演练。"""

    def __init__(self, prompt: str, action_dim: int = 14) -> None:
        self.prompt = prompt
        self.action_dim = action_dim
        self.calls = 0

    def needs_images(self) -> bool:
        return self.calls % 10 == 0

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        self.calls += 1
        out = np.zeros((self.action_dim,), dtype=np.float32)
        n = min(self.action_dim, state.shape[0])
        out[:n] = state[:n]
        return out

    def close(self) -> None:
        return


@dataclass
class RunRecord:
    """单次异步 VLA 执行记录（状态名严格对齐 Robonix Executor 枚举）。"""

    run_id: str
    prompt: str
    max_steps: int
    timeout_s: float
    execute: bool
    state: str = "PENDING"
    detail: str = ""
    steps_done: int = 0
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None


def check_tcp_endpoint(host: str, port: int, timeout_s: float = 2.0) -> tuple[bool, str]:
    """轻量探测 APXinf-robo / OpenPI WebSocket 服务端口是否可达。"""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True, f"policy server reachable at {host}:{port}"
    except OSError as exc:
        return False, f"policy server unreachable at {host}:{port}: {exc}"


def _build_env(config: VlaSkillConfig, *, execute: bool) -> DualPiperXEnv:
    env_cfg = load_env_config(
        config.env_config_path,
        backend=config.backend,
        camera_backend=config.camera_backend,
    )
    # 强制用部署指定的 camera_backend 覆盖 YAML 中单相机默认值（避免 mock 模式误开 RealSense）
    for cam_cfg in env_cfg.cameras.values():
        cam_cfg.backend = config.camera_backend
    if config.desktop_config_path:
        from piperx_toolkit.can_input import socketcan_ports
        from ui.device_mapping import arm_pairs, load_device_settings

        settings = load_device_settings(Path(config.desktop_config_path))
        if settings:
            pairs = arm_pairs(settings)
            ports = socketcan_ports()
            for side in ("left", "right"):
                if side in pairs:
                    port_key = pairs[side].port
                    setattr(env_cfg, f"{side}_can", ports.get(port_key, port_key))
            cameras: dict[str, CameraConfig] = {}
            for cam in ("front", "left_wrist", "right_wrist"):
                serial = settings.get(cam)
                if serial:
                    base = env_cfg.cameras.get(cam)
                    cameras[cam] = CameraConfig(
                        name=cam,
                        backend=config.camera_backend,
                        device=str(serial) if config.camera_backend == "realsense" else (base.device if base else 0),
                        width=base.width if base else 640,
                        height=base.height if base else 480,
                        fps=base.fps if base else 30,
                        max_frame_age_s=base.max_frame_age_s if base else 0.5,
                    )
            if cameras:
                env_cfg.cameras = cameras

    if config.left_can:
        env_cfg.left_can = config.left_can
    if config.right_can:
        env_cfg.right_can = config.right_can
    if config.backend == "sdk":
        if env_cfg.left_can == env_cfg.right_can:
            raise ValueError(f"左右臂 CAN 端口重复 ({env_cfg.left_can!r})，拒绝启动")
        if execute and config.camera_backend == "mock":
            raise ValueError("实机执行模式（backend='sdk', execute=True）禁止使用 mock 相机")
        if execute and config.policy_mode == "mock":
            raise ValueError("实机执行模式（backend='sdk', execute=True）禁止使用 mock 策略")
        if execute and not config.guard_motion_mode:
            raise ValueError("实机执行模式（backend='sdk', execute=True）禁止关闭 guard_motion_mode")

    # 严禁在 connect 阶段抢跑使能；延后至模式与相机检查通过后再显式 enable_arms()
    env_cfg.enable_on_connect = False
    env_cfg.gripper_unit = config.gripper_unit
    env_cfg.speed_ratio = config.speed_ratio
    return DualPiperXEnv(env_cfg, auto_connect=False)


def _build_policy(config: VlaSkillConfig, prompt: str) -> Any:
    if config.policy_mode == "mock":
        return MockVlaPolicy(prompt=prompt, action_dim=config.action_dim)
    return OpenPIRemotePolicy(
        host=config.policy_host,
        port=config.policy_port,
        prompt=prompt,
        observation_format=config.observation_format,
        resize=config.image_resize,
        action_dim=config.action_dim,
        chunk_size=config.chunk_size,
        exec_chunk_size=config.exec_chunk_size,
        async_prefetch=config.async_prefetch,
        prefetch_lead_steps=config.prefetch_lead_steps,
        blend_steps=config.chunk_blend_steps,
        infer_timeout_s=min(5.0, float(config.default_timeout_s)),
        control_hz=config.hz,
        require_all_cameras=bool(config.allow_execute and config.backend == "sdk"),
    )


class VlaRunManager:
    """线程安全的异步 VLA Rollout 状态机，直接映射到 run / status / cancel。"""

    def __init__(
        self,
        config: VlaSkillConfig,
        *,
        env_factory: Callable[[VlaSkillConfig, bool], Any] | None = None,
        policy_factory: Callable[[VlaSkillConfig, str], Any] | None = None,
    ) -> None:
        self.config = config
        self._env_factory = env_factory or (lambda cfg, exe: _build_env(cfg, execute=exe))
        self._policy_factory = policy_factory or _build_policy
        self._lock = threading.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._latest_run_id: str = ""
        self._active_run_id: str | None = None
        self._cancel_event: threading.Event | None = None
        self._worker: threading.Thread | None = None

    def start_run(
        self,
        prompt: str,
        *,
        max_steps: int = 0,
        timeout_s: float = 0.0,
        execute: bool = False,
    ) -> tuple[bool, str, str]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return False, "", "prompt 不能为空"

        effective_steps = max_steps if max_steps and max_steps > 0 else self.config.default_max_steps
        effective_timeout = (
            float(timeout_s)
            if timeout_s and timeout_s > 0.0
            else float(self.config.default_timeout_s)
        )
        requested_execute = (
            bool(self.config.default_execute) if execute is None else bool(execute)
        )
        if requested_execute and not self.config.allow_execute:
            return (
                False,
                "",
                "当前部署未开启 allow_execute，拒绝物理上电执行（请传 execute=false 做 dry-run，或在部署配置中显式开启 allow_execute=true）",
            )

        with self._lock:
            # 只要前一个任务尚未彻底完成 hardware/policy 释放（_release_active），一律拒绝新任务防止设备竞态
            if self._active_run_id is not None:
                return (
                    False,
                    "",
                    f"已有活动或正在释放硬件的 VLA 任务 {self._active_run_id}，请稍候完成或先取消",
                )

            run_id = f"vla-{uuid.uuid4().hex[:8]}"
            record = RunRecord(
                run_id=run_id,
                prompt=clean_prompt,
                max_steps=effective_steps,
                timeout_s=effective_timeout,
                execute=requested_execute,
                state="RUNNING",
                detail=(
                    f"accepted prompt={clean_prompt!r} steps={effective_steps} "
                    f"timeout_s={effective_timeout:.1f} mode={self.config.policy_mode} "
                    f"backend={self.config.backend} execute={requested_execute}"
                ),
            )
            cancel_event = threading.Event()
            self._runs[run_id] = record
            self._latest_run_id = run_id
            self._active_run_id = run_id
            self._cancel_event = cancel_event

            worker = threading.Thread(
                target=self._run_worker,
                args=(record, cancel_event),
                name=f"piper-vla-{run_id}",
                daemon=True,
            )
            self._worker = worker
            worker.start()

        return True, run_id, record.detail

    def get_status(self, run_id: str = "") -> tuple[bool, str, str]:
        with self._lock:
            target_id = (run_id or "").strip() or self._latest_run_id
            if not target_id or target_id not in self._runs:
                return False, "FAILED", f"unknown run_id={target_id!r}"
            rec = self._runs[target_id]
            return True, rec.state, rec.detail

    def cancel(self, run_id: str = "", reason: str = "canceled by caller") -> tuple[bool, str]:
        with self._lock:
            target_id = (run_id or "").strip() or (self._active_run_id or "")
            if not target_id or target_id != self._active_run_id:
                return False, f"no active run matching run_id={run_id!r}"
            if self._cancel_event is not None:
                self._cancel_event.set()
            rec = self._runs.get(target_id)
            if rec is not None and rec.state in ("PENDING", "RUNNING"):
                rec.detail = f"canceling ({reason}) at step={rec.steps_done}/{rec.max_steps}"
            return True, f"cancel requested for {target_id}: {reason}"

    def wait_idle(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout_s)

    def _finish(self, record: RunRecord, state: str, detail: str) -> None:
        with self._lock:
            record.state = state
            record.detail = detail
            record.finished_at = time.monotonic()

    def _release_active(self, run_id: str) -> None:
        """在硬件与策略客户端完全关闭后再释放活动任务锁，防止新任务抢占未关闭设备。"""
        with self._lock:
            if self._active_run_id == run_id:
                self._active_run_id = None
                self._cancel_event = None

    def _run_worker(self, record: RunRecord, cancel_event: threading.Event) -> None:
        env = None
        policy = None
        dt = 1.0 / self.config.hz
        smoother = (
            BimanualActionSmoother(
                action_mode=self.config.action_mode,
                max_joint_delta_rad=self.config.max_joint_delta_rad,
                max_gripper_delta=self.config.max_gripper_delta,
                gripper_min=0.0,
                gripper_max=0.08 if self.config.gripper_unit == "meter" else 1.0,
                lowpass_alpha=self.config.lowpass_alpha,
            )
            if self.config.smooth_actions
            else None
        )
        t_start = time.monotonic()
        arms_enabled = False
        def _abort_if_canceled_or_timed_out(stage: str, cur_step: int = 0) -> bool:
            if cancel_event.is_set():
                elapsed_s = time.monotonic() - t_start
                self._finish(
                    record,
                    "CANCELED",
                    f"canceled cleanly at {stage} step={cur_step}/{record.max_steps} ({elapsed_s:.2f}s)",
                )
                return True
            elapsed_s = time.monotonic() - t_start
            if elapsed_s >= record.timeout_s:
                self._finish(
                    record,
                    "TIMEOUT",
                    f"timeout after {elapsed_s:.2f}s at {stage} step={cur_step}/{record.max_steps}",
                )
                return True
            return False

        try:
            if _abort_if_canceled_or_timed_out("init"):
                return
            env = self._env_factory(self.config, record.execute)
            env.connect()
            if _abort_if_canceled_or_timed_out("post_connect"):
                return
            if record.execute and self.config.guard_motion_mode:
                env.guard_can_accept_motion()
            if record.execute and hasattr(env, "check_cameras_healthy"):
                env.check_cameras_healthy()

            policy = self._policy_factory(self.config, record.prompt)
            if hasattr(policy, "action_validator") and getattr(policy, "action_validator", None) is None and hasattr(env, "validate_action"):
                policy.action_validator = lambda vec: env.validate_action(
                    split_bimanual_action(vec), action_mode=self.config.action_mode
                )
            if _abort_if_canceled_or_timed_out("post_policy_connect"):
                return

            if record.execute and hasattr(policy, "get_server_metadata"):
                meta = policy.get_server_metadata() or {}
                srv_unit = meta.get("gripper_unit")
                if srv_unit is not None and srv_unit != self.config.gripper_unit:
                    raise ValueError(
                        f"夹爪单位不匹配：服务端={srv_unit!r}，Skill 配置={self.config.gripper_unit!r}"
                    )

            obs = _read_observation(env, include_camera=True)
            # 若需物理执行：先在未使能状态下完成首步干跑与 14 维安全预检，复查模式/相机后在锁内原子检查取消再使能
            if record.execute:
                if self.config.backend == "sdk":
                    missing_cams = [c for c in ("front", "left_wrist", "right_wrist") if f"{c}_color" not in obs]
                    if missing_cams:
                        raise RuntimeError(f"实机执行缺少必需相机画面 {missing_cams}，拒绝使能双臂")
                pre_raw = predict_with_policy(policy, default_images(obs), default_state(obs))
                pre_action = split_bimanual_action(pre_raw)
                if hasattr(env, "validate_action"):
                    env.validate_action(pre_action, action_mode=self.config.action_mode)
                if hasattr(policy, "action_queue"):
                    policy.action_queue.clear()
                if hasattr(policy, "_step_index"):
                    policy._step_index = 0
                if hasattr(policy, "_next_prefetch_step"):
                    policy._next_prefetch_step = 0
                if self.config.guard_motion_mode:
                    env.guard_can_accept_motion()
                if hasattr(env, "check_cameras_healthy"):
                    env.check_cameras_healthy()
                with self._lock:
                    if cancel_event.is_set() or (time.monotonic() - t_start) >= record.timeout_s:
                        aborted = True
                    else:
                        aborted = False
                        if hasattr(env, "enable_arms"):
                            env.enable_arms()
                            arms_enabled = True
                if aborted:
                    _abort_if_canceled_or_timed_out("pre_enable")
                    return
                obs = _read_observation(env, include_camera=True)

            previous_action: dict[str, np.ndarray | None] | None = None
            step = 0

            while step < record.max_steps:
                if _abort_if_canceled_or_timed_out("loop", step):
                    return

                t0 = time.monotonic()
                state = default_state(obs)
                images = default_images(obs)
                raw_action = predict_with_policy(policy, images, state)
                # 推理返回后、真机下发前再次复查取消与超时，避免阻塞推理期间取消后仍误发一步动作
                if _abort_if_canceled_or_timed_out("post_infer", step):
                    return
                action = split_bimanual_action(raw_action)
                if hasattr(env, "validate_action"):
                    env.validate_action(action, action_mode=self.config.action_mode)
                if smoother is not None:
                    action = smoother.filter(action, obs, previous_action)
                if record.execute:
                    if self.config.guard_motion_mode and hasattr(env, "guard_can_accept_motion"):
                        env.guard_can_accept_motion()
                    if hasattr(env, "check_cameras_healthy"):
                        env.check_cameras_healthy()
                    with self._lock:
                        if cancel_event.is_set() or (time.monotonic() - t_start) >= record.timeout_s:
                            aborted_step = True
                        else:
                            aborted_step = False
                            env.step(action, action_mode=self.config.action_mode, return_observation=False)
                    if aborted_step:
                        _abort_if_canceled_or_timed_out("pre_step", step)
                        return

                previous_action = action
                step += 1
                with self._lock:
                    record.steps_done = step
                    record.detail = (
                        f"running step={step}/{record.max_steps} "
                        f"elapsed={time.monotonic() - t_start:.2f}s "
                        f"mode={self.config.policy_mode} execute={record.execute}"
                    )

                sleep_s = dt - (time.monotonic() - t0)
                if sleep_s > 0:
                    # 用 cancel_event.wait 替代 time.sleep，取消时立刻唤醒
                    if cancel_event.wait(timeout=sleep_s):
                        self._finish(
                            record,
                            "CANCELED",
                            f"canceled cleanly at step={step}/{record.max_steps} ({time.monotonic() - t_start:.2f}s)",
                        )
                        return

                if step < record.max_steps:
                    need_cam = (
                        bool(policy.needs_images())
                        if hasattr(policy, "needs_images")
                        else True
                    )
                    obs = _read_observation(env, include_camera=need_cam)

            total_s = time.monotonic() - t_start
            avg_hz = step / total_s if total_s > 0 else 0.0
            self._finish(
                record,
                "SUCCEEDED",
                (
                    f"completed {step}/{record.max_steps} steps in {total_s:.2f}s "
                    f"({avg_hz:.1f} Hz, mode={self.config.policy_mode}, "
                    f"backend={self.config.backend}, execute={record.execute})"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("[piper_vla] run %s failed", record.run_id)
            self._finish(
                record,
                "FAILED",
                f"error at step={record.steps_done}/{record.max_steps}: {exc}",
            )
        finally:
            # 优先立即停稳机械臂，避免网络关闭阻塞延迟硬件停机
            if env is not None and arms_enabled and hasattr(env, "safe_stop"):
                try:
                    env.safe_stop()
                except Exception:  # noqa: BLE001
                    log.exception("[piper_vla] env.safe_stop failed")
            if policy is not None and hasattr(policy, "close"):
                try:
                    policy.close()
                except Exception:  # noqa: BLE001
                    log.exception("[piper_vla] policy.close failed")
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    log.exception("[piper_vla] env.close failed")
            self._release_active(record.run_id)
