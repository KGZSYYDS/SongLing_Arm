#!/usr/bin/env python3
"""Deploy an OpenPI bimanual policy via websocket to DualPiperXEnv."""
from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLKIT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLKIT_ROOT.parent
for _path in (
    REPO_ROOT / "vla" / "packages" / "openpi-client" / "src",
    REPO_ROOT / "piper_sdk",
    TOOLKIT_ROOT,
    REPO_ROOT,
):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from piperx_toolkit import DualPiperXEnv
from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy
from piperx_toolkit.deploy.policy_runner import (
    BimanualActionSmoother,
    PolicyRunner,
    default_images,
    default_state,
    predict_with_policy,
    split_bimanual_action,
)
from piperx_toolkit.env.cameras import CameraConfig
from piperx_toolkit.env.dual_piper_env import DualPiperXEnvConfig, SmoothEEFConfig
from piperx_toolkit.utils.config import load_env_config
from piperx_toolkit.utils.logging import setup_logging

ACTION_MODES = ("absolute_joint", "absolute_eef", "smooth_eef", "delta_eef")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deploy an OpenPI bimanual policy (local or remote websocket server).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    env = parser.add_argument_group("environment")
    env.add_argument(
        "--config",
        default=str(TOOLKIT_ROOT / "configs" / "dual_piperx.yaml"),
        help="Robot/camera YAML config.",
    )
    env.add_argument(
        "--desktop-config",
        default=None,
        help="Optional desktop collector JSON (e.g. .work/data-collecting/desktop.json) to resolve RealSense serials and USB-CAN ports automatically.",
    )
    env.add_argument("--backend", default="sdk", choices=["sdk", "mock"])
    env.add_argument("--camera-backend", default="realsense", choices=["realsense", "mock", "opencv"])
    env.add_argument(
        "--gripper-unit",
        default="meter",
        choices=["norm", "meter"],
        help="Gripper representation: 'meter' (physical width in meters, matches vla/ pi05 training) or 'norm' ([0,1], 0=open, 1=closed).",
    )
    env.add_argument(
        "--speed-ratio",
        type=int,
        default=None,
        help="Optional override for arm speed_ratio (1-100); if omitted, uses value from YAML config.",
    )

    openpi = parser.add_argument_group("openpi server")
    openpi.add_argument("--host", default="127.0.0.1", help="OpenPI policy server host.")
    openpi.add_argument("--port", type=int, default=8000, help="OpenPI policy server port.")
    openpi.add_argument("--api-key", default=None, help="Optional websocket API key.")
    openpi.add_argument("--prompt", default="", help="Language prompt sent with each observation.")
    openpi.add_argument(
        "--observation-format",
        default="aloha",
        choices=["aloha", "piperx"],
        help="Observation dict layout expected by the policy server.",
    )
    openpi.add_argument("--image-resize", type=int, default=224, help="Policy image resize (square).")
    openpi.add_argument("--action-dim", type=int, default=14, help="Bimanual action dimension.")
    openpi.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help="Max actions to consume per server inference (OpenPI action horizon). "
        "Must be <= training action_horizon (current pi0.5 model: 50). "
        "Set to 1 to replan every control step.",
    )
    openpi.add_argument(
        "--exec-chunk-size",
        type=int,
        default=None,
        help="Only execute/cache this many actions from each policy inference. Defaults to --chunk-size.",
    )
    openpi.add_argument(
        "--async-prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefetch the next action chunk in a background thread before the current chunk ends to eliminate chunk-boundary pauses.",
    )
    openpi.add_argument(
        "--prefetch-lead-steps",
        type=int,
        default=6,
        help="Steps ahead of exec-chunk-size to trigger background prefetch (at 30 Hz, 6 steps = 200 ms lead time).",
    )
    openpi.add_argument(
        "--chunk-blend-steps",
        type=int,
        default=4,
        help="Linear transition steps blended between old and new chunks when async prefetch swaps in (0 = off).",
    )
    openpi.add_argument(
        "--infer-timeout-s",
        type=float,
        default=5.0,
        help="Hard timeout in seconds for a single policy inference call.",
    )

    control = parser.add_argument_group("control loop")
    control.add_argument(
        "--action-mode",
        default="absolute_joint",
        choices=ACTION_MODES,
        help="How env interprets each 7-dim arm command.",
    )
    control.add_argument("--hz", type=float, default=30.0, help="Main control loop frequency (match 30 Hz training data).")
    control.add_argument("--duration", type=float, default=0.0, help="Run time in seconds. 0 = until Ctrl+C.")
    control.add_argument("--max-steps", type=int, default=None, help="Maximum control steps.")
    control.add_argument(
        "--execute",
        action="store_true",
        help="Send actions to the robot. Without this flag, dry-run only.",
    )
    control.add_argument(
        "--allow-teaching-mode",
        action="store_true",
        help="Skip ctrl_mode guard. For mock/debug only (forbidden with --execute --backend sdk).",
    )
    control.add_argument(
        "--max-start-joint-diff-rad",
        type=float,
        default=0.5,
        help="Max allowed per-joint gap (rad) between current pose and first predicted action before enabling arms (<=0 disables).",
    )
    control.add_argument("--print-every", type=int, default=20, help="Print status every N steps. 0 = silent.")
    control.add_argument(
        "--profile-timing",
        action="store_true",
        help="Print OpenPI timing only from this script: arm read, camera read, inference, control, loop.",
    )
    control.add_argument(
        "--profile-print-actions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include left/right actions in --profile-timing output.",
    )

    smooth = parser.add_argument_group("action smoothing")
    smooth.add_argument(
        "--no-smooth",
        action="store_true",
        help="Disable all action smoothing/limiting.",
    )
    smooth.add_argument("--lowpass-alpha", type=float, default=0.8, help="EMA weight on new action (1 = off).")
    smooth.add_argument("--max-joint-delta-rad", type=float, default=0.08, help="Per-step joint limit (absolute_joint).")
    smooth.add_argument("--max-eef-linear-delta-m", type=float, default=0.03, help="Per-step EEF position limit.")
    smooth.add_argument("--max-eef-angular-delta-rad", type=float, default=0.15, help="Per-step EEF orientation limit.")
    smooth.add_argument("--max-delta-eef-linear-m", type=float, default=0.02, help="Limit policy delta EEF translation.")
    smooth.add_argument("--max-delta-eef-angular-rad", type=float, default=0.10, help="Limit policy delta EEF rotation.")
    smooth.add_argument(
        "--max-gripper-delta",
        type=float,
        default=None,
        help="Per-step gripper change limit (defaults to 0.3 for norm, 0.025 m for meter).",
    )

    seef = parser.add_argument_group("smooth_eef env interpolation (action-mode=smooth_eef)")
    seef.add_argument("--smooth-eef-hz", type=float, default=60.0)
    seef.add_argument("--smooth-eef-linear-speed-m-s", type=float, default=0.15)
    seef.add_argument("--smooth-eef-angular-speed-rad-s", type=float, default=0.7)
    seef.add_argument("--smooth-eef-gripper-speed-s", type=float, default=1.0)
    seef.add_argument("--smooth-eef-min-duration-s", type=float, default=0.08)
    seef.add_argument("--smooth-eef-max-duration-s", type=float, default=5.0)

    return parser


def resolve_max_steps(args: argparse.Namespace) -> int | None:
    if args.max_steps is not None:
        return args.max_steps
    if args.duration > 0:
        return max(1, int(round(args.duration * args.hz)))
    return None


def _apply_desktop_config(
    config: DualPiperXEnvConfig,
    desktop_config_path: str,
    *,
    camera_backend: str,
    port_resolver=None,
) -> DualPiperXEnvConfig:
    from piperx_toolkit.can_input import socketcan_ports
    from ui.device_mapping import arm_pairs, load_device_settings

    settings = load_device_settings(Path(desktop_config_path))
    if not settings:
        raise FileNotFoundError(f"未找到或空的本机设备配置: {desktop_config_path}")

    pairs = arm_pairs(settings)
    ports = port_resolver() if port_resolver is not None else socketcan_ports()
    for side in ("left", "right"):
        if side in pairs:
            port_key = pairs[side].port
            resolved = ports.get(port_key, port_key)
            if config.backend == "sdk" and port_key.startswith("usb-") and resolved == port_key:
                raise RuntimeError(
                    f"未找到 {side} 臂 USB-CAN 适配器 {port_key}（请检查连接并确认 can 接口已 up）"
                )
            setattr(config, f"{side}_can", resolved)

    cameras = dict(config.cameras)
    for cam in ("front", "left_wrist", "right_wrist"):
        serial = settings.get(cam)
        if serial:
            base = config.cameras.get(cam)
            cameras[cam] = CameraConfig(
                name=cam,
                backend=camera_backend,
                device=str(serial) if camera_backend == "realsense" else (base.device if base else 0),
                width=base.width if base else 640,
                height=base.height if base else 480,
                fps=base.fps if base else 30,
                max_frame_age_s=base.max_frame_age_s if base else 0.5,
            )
    config.cameras = cameras
    return config


def build_env_config(args: argparse.Namespace, *, port_resolver=None) -> DualPiperXEnvConfig:
    if not math.isfinite(args.hz) or args.hz <= 0:
        raise ValueError(f"--hz 必须为正有限数，当前为 {args.hz!r}")
    config = load_env_config(args.config, backend=args.backend, camera_backend=args.camera_backend)
    if args.desktop_config:
        _apply_desktop_config(
            config,
            args.desktop_config,
            camera_backend=args.camera_backend,
            port_resolver=port_resolver,
        )
    if config.backend == "sdk" and config.left_can == config.right_can:
        raise ValueError(f"左右臂 CAN 端口重复 ({config.left_can!r})，拒绝启动以防双臂控制错乱")
    # 严禁在 connect() 阶段抢跑使能；使能延后至全部模式/相机/模型预热检查通过后显式执行
    config.enable_on_connect = False
    config.gripper_unit = args.gripper_unit
    if args.speed_ratio is not None:
        if not (1 <= int(args.speed_ratio) <= 100):
            raise ValueError(f"--speed-ratio 必须在 [1, 100] 范围内，当前为 {args.speed_ratio!r}")
        config.speed_ratio = int(args.speed_ratio)
    config.smooth_eef = SmoothEEFConfig(
        hz=args.smooth_eef_hz,
        linear_speed_m_s=args.smooth_eef_linear_speed_m_s,
        angular_speed_rad_s=args.smooth_eef_angular_speed_rad_s,
        gripper_speed_s=args.smooth_eef_gripper_speed_s,
        min_duration_s=args.smooth_eef_min_duration_s,
        max_duration_s=args.smooth_eef_max_duration_s,
    )
    return config


def validate_server_contract(metadata: dict[str, Any], args: argparse.Namespace) -> None:
    """握手后核对服务端契约，避免空 metadata/单位/视角/动作维度/动作模式/prompt 失配直接下发真机。"""
    if not metadata:
        if args.execute:
            raise ValueError("实机执行模式下服务端返回了空 metadata，无法核验夹爪/关节单位与动作契约，拒绝启动")
        return
    server_unit = metadata.get("gripper_unit")
    if server_unit is not None:
        if server_unit not in ("norm", "meter"):
            raise ValueError(f"服务端声明了未知的 gripper_unit={server_unit!r}")
        if server_unit != args.gripper_unit:
            raise ValueError(
                f"夹爪单位不匹配：服务端要求 gripper_unit={server_unit!r}，当前客户端为 {args.gripper_unit!r}。"
                f"请显式传入 --gripper-unit {server_unit}"
            )
    elif args.execute:
        raise ValueError("实机执行模式下服务端 metadata 缺少 gripper_unit，拒绝启动")
    server_joint_unit = metadata.get("joint_unit")
    if server_joint_unit is not None and server_joint_unit != "radian":
        raise ValueError(f"关节单位不匹配：期望 'radian'，服务端声明为 {server_joint_unit!r}")
    server_action_dim = metadata.get("action_dim")
    if isinstance(server_action_dim, int) and server_action_dim > 0 and server_action_dim != args.action_dim:
        raise ValueError(
            f"动作维度不匹配：服务端声明 action_dim={server_action_dim}，当前客户端为 {args.action_dim}"
        )
    server_mode = metadata.get("action_mode")
    if isinstance(server_mode, str) and server_mode and server_mode != args.action_mode:
        raise ValueError(
            f"动作模式不匹配：服务端声明 action_mode={server_mode!r}，当前客户端为 {args.action_mode!r}"
        )
    server_obs_fmt = metadata.get("observation_format")
    if isinstance(server_obs_fmt, str) and server_obs_fmt and server_obs_fmt != args.observation_format:
        raise ValueError(
            f"观测格式不匹配：服务端要求 observation_format={server_obs_fmt!r}，当前客户端为 {args.observation_format!r}"
        )
    server_horizon = metadata.get("action_horizon")
    if isinstance(server_horizon, int) and server_horizon > 0 and args.chunk_size > server_horizon:
        raise ValueError(
            f"--chunk-size ({args.chunk_size}) 超过服务端模型 action_horizon ({server_horizon})"
        )
    if metadata.get("engine") == "apxinf":
        if not str(args.prompt or "").strip() and not bool(metadata.get("has_default_prompt")):
            raise ValueError(
                "APXinf 服务端未配置 --default-prompt 且客户端 --prompt 为空；请显式传入任务 --prompt"
            )


def preflight_and_enable(
    env: DualPiperXEnv,
    policy: Any,
    args: argparse.Namespace,
) -> bool:
    """严格按安全顺序执行起飞前检查：查模式与错误 → 查三路相机 → 无执行干跑校验输出 → 复查模式与相机 → 最后使能双臂。"""
    if args.execute and args.backend == "sdk":
        if args.allow_teaching_mode:
            raise RuntimeError("实机执行模式（--execute --backend sdk）禁止使用 --allow-teaching-mode 绕过安全检查")
        if args.camera_backend == "mock":
            raise RuntimeError("实机执行模式（--execute --backend sdk）禁止使用 mock 相机")

    if args.execute and not args.allow_teaching_mode and hasattr(env, "guard_can_accept_motion"):
        env.guard_can_accept_motion()

    if args.execute:
        missing_cams = [c for c in ("front", "left_wrist", "right_wrist") if c not in env.cameras.cameras]
        if missing_cams:
            raise RuntimeError(f"实机执行缺少必需相机 {missing_cams}，拒绝使能双臂")
        if hasattr(env, "check_cameras_healthy"):
            env.check_cameras_healthy()

    # 无执行干跑 1 帧：完成模型预热并核验首步预测值有限、在安全限位内且与当前姿态偏差合理
    obs = env.get_observation(include_arm=True, include_camera=True)
    state = default_state(obs)
    images = default_images(obs)
    raw_action = predict_with_policy(policy, images, state)
    split_action = split_bimanual_action(raw_action)
    if hasattr(env, "validate_action"):
        env.validate_action(split_action, action_mode=args.action_mode)
    elif hasattr(env, "_validate_action_for_mode") and hasattr(env, "_normalize_action_mode"):
        mode = env._normalize_action_mode(args.action_mode)
        env._validate_action_for_mode(env._validate_action(split_action), mode)

    if args.action_mode == "absolute_joint":
        diffs = []
        for side in ("left", "right"):
            pred = split_action[side]
            cur = np.asarray(obs[f"{side}_joint_pos"], dtype=np.float32)
            if pred is not None:
                diffs.append(float(np.max(np.abs(pred[:6] - cur[:6]))))
        max_diff = max(diffs) if diffs else 0.0
        print(f"Preflight dry-run OK: max_start_joint_diff={max_diff:.4f} rad ({math.degrees(max_diff):.1f} deg)")
        if args.execute and args.max_start_joint_diff_rad > 0 and max_diff > args.max_start_joint_diff_rad:
            raise RuntimeError(
                f"首步预测关节目标与当前位姿偏差过大：{max_diff:.3f} rad ({math.degrees(max_diff):.1f}°) "
                f"> 阈值 {args.max_start_joint_diff_rad:.3f} rad，拒绝使能双臂！"
                "请先将双臂摆到合理起始位或显式调整 --max-start-joint-diff-rad"
            )

    # 清空干跑留下的动作队列（不关底层连接），确保正式闭环第 1 步基于最新实时观测重新推理
    if hasattr(policy, "action_queue"):
        policy.action_queue.clear()
    if hasattr(policy, "_step_index"):
        policy._step_index = 0
    if hasattr(policy, "_next_prefetch_step"):
        policy._next_prefetch_step = 0

    if args.execute:
        # 干跑推理可能耗时数百毫秒，使能前必须再次复核机械臂模式与相机健康
        if not args.allow_teaching_mode and hasattr(env, "guard_can_accept_motion"):
            env.guard_can_accept_motion()
        if hasattr(env, "check_cameras_healthy"):
            env.check_cameras_healthy()
        env.enable_arms()
        return True
    return False


def build_smoother(args: argparse.Namespace) -> BimanualActionSmoother | None:
    if args.no_smooth:
        return None
    is_meter = args.gripper_unit == "meter"
    max_gripper_delta = args.max_gripper_delta
    if max_gripper_delta is None:
        max_gripper_delta = 0.025 if is_meter else 0.3
    return BimanualActionSmoother(
        action_mode=args.action_mode,
        max_joint_delta_rad=args.max_joint_delta_rad,
        max_eef_linear_delta_m=args.max_eef_linear_delta_m,
        max_eef_angular_delta_rad=args.max_eef_angular_delta_rad,
        max_delta_eef_linear_m=args.max_delta_eef_linear_m,
        max_delta_eef_angular_rad=args.max_delta_eef_angular_rad,
        max_gripper_delta=max_gripper_delta,
        gripper_min=0.0,
        gripper_max=0.07 if is_meter else 1.0,
        lowpass_alpha=args.lowpass_alpha,
    )


def read_timed_observation(
    env: DualPiperXEnv,
    *,
    include_camera: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    obs: dict[str, np.ndarray] = {}
    metrics: dict[str, float] = {}
    timestamps = []

    arm_t0 = time.monotonic()
    for side, arm in (("left", env.left_arm), ("right", env.right_arm)):
        state = arm.read_state()
        obs[f"{side}_joint_pos"] = state.joint_pos.copy()
        obs[f"{side}_eef_pos"] = state.eef_pos.copy()
        obs[f"{side}_joint_qvel"] = state.joint_qvel.copy()
        obs[f"{side}_joint_effort"] = state.joint_effort.copy()
        obs[f"{side}_ctrl_mode"] = np.array([-1 if state.ctrl_mode is None else state.ctrl_mode], dtype=np.int32)
        timestamps.append(state.timestamp)
    metrics["arm_ms"] = (time.monotonic() - arm_t0) * 1000.0

    camera_t0 = time.monotonic()
    if include_camera:
        for name, camera in env.cameras.cameras.items():
            one_t0 = time.monotonic()
            obs[f"{name}_color"] = camera.read()
            metrics[f"{name}_ms"] = (time.monotonic() - one_t0) * 1000.0
    metrics["camera_ms"] = (time.monotonic() - camera_t0) * 1000.0
    metrics["obs_ms"] = metrics["arm_ms"] + metrics["camera_ms"]
    metrics["camera_fps"] = 1000.0 / metrics["camera_ms"] if metrics["camera_ms"] > 0 else 0.0
    obs["timestamp"] = np.array([time.time() if not timestamps else max(timestamps)], dtype=np.float64)
    return obs, metrics


def run_timing_profile(
    env: DualPiperXEnv,
    policy: OpenPIRemotePolicy,
    args: argparse.Namespace,
    smoother: BimanualActionSmoother | None,
    max_steps: int | None,
) -> None:
    if args.execute and not args.allow_teaching_mode and hasattr(env, "guard_can_accept_motion"):
        env.guard_can_accept_motion()

    dt = 1.0 / args.hz
    previous_action: dict[str, np.ndarray | None] | None = None
    previous_raw_action: np.ndarray | None = None
    step = 0
    overrun_count = 0
    next_tick = time.monotonic()

    try:
        while max_steps is None or step < max_steps:
            loop_t0 = time.monotonic()

            need_cam = bool(policy.needs_images()) if hasattr(policy, "needs_images") else True
            if not need_cam and args.execute and hasattr(env, "check_cameras_healthy"):
                env.check_cameras_healthy()
            obs, obs_metrics = read_timed_observation(env, include_camera=need_cam)
            if args.execute and not args.allow_teaching_mode and hasattr(env, "guard_can_accept_motion"):
                env.guard_can_accept_motion()
            state = default_state(obs)
            images = default_images(obs)

            infer_t0 = time.monotonic()
            raw_action = predict_with_policy(policy, images, state)
            infer_ms = (time.monotonic() - infer_t0) * 1000.0
            raw_jump = (
                0.0
                if previous_raw_action is None
                else float(np.linalg.norm(np.asarray(raw_action, dtype=np.float32)[:14] - previous_raw_action[:14]))
            )

            action = split_bimanual_action(raw_action)
            if hasattr(env, "validate_action"):
                env.validate_action(action, action_mode=args.action_mode)
            if smoother is not None:
                action = smoother.filter(action, obs, previous_action)

            control_t0 = time.monotonic()
            if args.execute:
                if not args.allow_teaching_mode and hasattr(env, "guard_can_accept_motion"):
                    env.guard_can_accept_motion()
                if hasattr(env, "check_cameras_healthy"):
                    env.check_cameras_healthy()
                env.step(action, action_mode=args.action_mode, return_observation=False)
            control_ms = (time.monotonic() - control_t0) * 1000.0

            now = time.monotonic()
            elapsed_s = now - loop_t0
            next_tick += dt
            sleep_s = next_tick - now
            if sleep_s < 0.0:
                overrun_count += 1
                next_tick = now
            sleep_ms = max(0.0, sleep_s) * 1000.0
            loop_ms = elapsed_s * 1000.0

            if args.print_every > 0 and (step == 0 or (step + 1) % args.print_every == 0):
                source = getattr(policy, "last_predict_source", "policy")
                camera_parts = " ".join(
                    f"{key}={value:.1f}"
                    for key, value in obs_metrics.items()
                    if key.endswith("_ms") and key not in {"obs_ms", "arm_ms", "camera_ms"}
                )
                line = (
                    f"step={step + 1:06d} src={source} "
                    f"loop_ms={loop_ms:.1f} obs_ms={obs_metrics['obs_ms']:.1f} "
                    f"arm_ms={obs_metrics['arm_ms']:.1f} camera_ms={obs_metrics['camera_ms']:.1f} "
                    f"infer_ms={infer_ms:.1f} control_ms={control_ms:.1f} sleep_ms={sleep_ms:.1f} "
                    f"overruns={overrun_count} raw_jump={raw_jump:.4f}"
                )
                if camera_parts:
                    line = f"{line} {camera_parts}"
                if args.profile_print_actions:
                    left = action["left"]
                    right = action["right"]
                    line = (
                        f"{line} "
                        f"left={np.array2string(left, precision=4, suppress_small=True) if left is not None else None} "
                        f"right={np.array2string(right, precision=4, suppress_small=True) if right is not None else None}"
                    )
                print(line)

            previous_action = action
            previous_raw_action = np.asarray(raw_action, dtype=np.float32).reshape(-1).copy()
            step += 1
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        return


def main() -> None:
    args = build_parser().parse_args()
    setup_logging()

    def _handle_sigterm(signum, _frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    env_cfg = build_env_config(args)
    env = DualPiperXEnv(env_cfg, auto_connect=False)
    policy: OpenPIRemotePolicy | None = None
    arms_enabled = False

    try:
        def _validate_raw_vec(vec: np.ndarray) -> None:
            env.validate_action(split_bimanual_action(vec), action_mode=args.action_mode)

        policy = OpenPIRemotePolicy(
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            prompt=args.prompt,
            observation_format=args.observation_format,
            resize=args.image_resize,
            action_dim=args.action_dim,
            chunk_size=args.chunk_size,
            exec_chunk_size=args.exec_chunk_size,
            async_prefetch=args.async_prefetch,
            prefetch_lead_steps=args.prefetch_lead_steps,
            blend_steps=args.chunk_blend_steps,
            infer_timeout_s=args.infer_timeout_s,
            control_hz=args.hz,
            require_all_cameras=bool(args.execute),
            action_validator=_validate_raw_vec,
        )
        metadata = policy.get_server_metadata()
        if metadata:
            print(f"OpenPI server metadata: {metadata}")
        validate_server_contract(metadata or {}, args)

        env.connect()
        max_steps = resolve_max_steps(args)
        smoother = build_smoother(args)
        effective_exec_chunk = policy.exec_chunk_size or args.chunk_size

        prefetch_desc = (
            f"on(lead={args.prefetch_lead_steps},blend={args.chunk_blend_steps})"
            if args.async_prefetch
            else "off"
        )
        print(
            f"action_mode={args.action_mode} chunk_size={args.chunk_size} "
            f"exec_chunk_size={effective_exec_chunk} hz={args.hz} speed_ratio={env_cfg.speed_ratio} "
            f"host={args.host}:{args.port} smooth={'off' if smoother is None else 'on'} "
            f"async_prefetch={prefetch_desc}"
        )
        print("DRY-RUN: actions will not be sent." if not args.execute else "EXECUTE: actions will be sent to the robot.")

        arms_enabled = preflight_and_enable(env, policy, args)

        if args.profile_timing:
            run_timing_profile(env, policy, args, smoother=smoother, max_steps=max_steps)
        else:
            runner = PolicyRunner(
                env,
                policy=policy,
                action_mode=args.action_mode,
                hz=args.hz,
                guard_motion_mode=not args.allow_teaching_mode,
                smoother=smoother,
                smooth_actions=smoother is not None,
                execute=args.execute,
                print_every=args.print_every,
            )
            runner.run(max_steps=max_steps)
    except KeyboardInterrupt:
        print("Interrupted, stopping deployment safely.")
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        # 优先立即停稳机械臂，避免网络关闭阻塞延迟硬件停机
        if arms_enabled:
            env.safe_stop()
        if policy is not None:
            try:
                policy.close()
            except Exception:
                pass
        env.close()


if __name__ == "__main__":
    main()
