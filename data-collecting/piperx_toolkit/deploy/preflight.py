"""双臂部署共享起飞前安全检查（desktop.json 解析、服务端契约核验、首步位姿偏差与实机标志检查）。

作为单一安全真源，供 `deploy_openpi_bimanual.py`、`deploy_openpi_bimanual_step.py`
以及 Robonix VLA 插件适配器共同复用，避免各入口手写一份校验逻辑产生漂移。
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

from piperx_toolkit.env.cameras import CameraConfig
from piperx_toolkit.env.dual_piper_env import DualPiperXEnvConfig

REQUIRED_CAMERAS: tuple[str, ...] = ("front", "left_wrist", "right_wrist")


def _ensure_repo_root_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    if repo_root.is_dir() and str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))


def apply_desktop_config(
    config: DualPiperXEnvConfig,
    desktop_config_path: str | Path,
    *,
    camera_backend: str,
    port_resolver: Callable[[], dict[str, str]] | None = None,
    require_both_arms: bool = False,
) -> DualPiperXEnvConfig:
    """将 desktop.json 中的双臂 CAN 映射与三路相机序列号安全合并进 DualPiperXEnvConfig。"""
    _ensure_repo_root_on_path()
    from ui.device_mapping import arm_pairs, load_device_settings

    settings = load_device_settings(Path(desktop_config_path))
    if not settings:
        raise FileNotFoundError(f"未找到或空的本机设备配置: {desktop_config_path}")

    pairs = arm_pairs(settings)
    if require_both_arms and config.backend == "sdk":
        missing_arms = [side for side in ("left", "right") if side not in pairs]
        if missing_arms:
            raise ValueError(
                f"实机设备配置 {desktop_config_path} 缺少 {missing_arms} 臂 CAN 映射，拒绝回退到默认 YAML 端口"
            )
    if port_resolver is not None:
        ports = port_resolver()
    else:
        from piperx_toolkit.can_input import socketcan_ports

        ports = socketcan_ports()

    for side in ("left", "right"):
        if side in pairs:
            port_key = pairs[side].port
            resolved = ports.get(port_key, port_key)
            if config.backend == "sdk" and port_key.startswith("usb-") and resolved == port_key:
                raise RuntimeError(
                    f"未找到 {side} 臂 USB-CAN 适配器 {port_key}（请检查连接并确认 can 接口已 up）"
                )
            setattr(config, f"{side}_can", resolved)

    if config.backend == "sdk" and config.left_can == config.right_can:
        raise ValueError(f"左右臂 CAN 端口重复 ({config.left_can!r})，拒绝启动以防双臂控制错乱")

    cameras = dict(config.cameras)
    for cam in REQUIRED_CAMERAS:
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


def validate_execution_safety_flags(
    *,
    execute: bool,
    backend: str,
    camera_backend: str,
    allow_teaching_mode: bool,
) -> None:
    """阻止实机执行模式下绕过模式检查或使用 mock 相机。"""
    if execute and backend == "sdk":
        if allow_teaching_mode:
            raise RuntimeError("实机执行模式（--execute --backend sdk）禁止使用 --allow-teaching-mode 绕过安全检查")
        if camera_backend == "mock":
            raise RuntimeError("实机执行模式（--execute --backend sdk）禁止使用 mock 相机")


def check_required_cameras_present(
    env: Any,
    required: tuple[str, ...] = REQUIRED_CAMERAS,
) -> None:
    """确认运行环境已配置全部必需视角相机。"""
    cameras_obj = getattr(env, "cameras", None)
    cam_map = getattr(cameras_obj, "cameras", None)
    if not isinstance(cam_map, dict):
        raise RuntimeError("环境对象缺少 cameras.cameras 字典，无法校验三路相机完整性")
    missing = [cam for cam in required if cam not in cam_map]
    if missing:
        raise RuntimeError(f"实机执行缺少必需相机 {missing}，拒绝使能双臂")


def validate_server_contract(
    metadata: dict[str, Any] | None,
    *,
    execute: bool,
    gripper_unit: str,
    action_dim: int,
    action_mode: str,
    observation_format: str,
    chunk_size: int,
    prompt: str = "",
    strict_contract: bool = False,
) -> None:
    """握手后核对服务端契约，避免空 metadata/单位/视角/动作维度/动作模式/prompt 失配直接下发真机。"""
    if not metadata:
        if execute:
            raise ValueError("实机执行模式下服务端返回了空 metadata，无法核验夹爪/关节单位与动作契约，拒绝启动")
        return

    server_unit = metadata.get("gripper_unit")
    if server_unit is not None:
        if server_unit not in ("norm", "meter"):
            raise ValueError(f"服务端声明了未知的 gripper_unit={server_unit!r}")
        if server_unit != gripper_unit:
            raise ValueError(
                f"夹爪单位不匹配：服务端要求 gripper_unit={server_unit!r}，当前客户端为 {gripper_unit!r}。"
                f"请显式配置 gripper_unit={server_unit}"
            )
    elif execute:
        raise ValueError("实机执行模式下服务端 metadata 缺少 gripper_unit，拒绝启动")

    server_joint_unit = metadata.get("joint_unit")
    if server_joint_unit is not None and server_joint_unit != "radian":
        raise ValueError(f"关节单位不匹配：期望 'radian'，服务端声明为 {server_joint_unit!r}")

    server_action_dim = metadata.get("action_dim")
    if server_action_dim is not None:
        if isinstance(server_action_dim, bool) or not isinstance(server_action_dim, int) or server_action_dim <= 0:
            raise ValueError(f"服务端声明了非法的 action_dim={server_action_dim!r}")
        if server_action_dim != action_dim:
            raise ValueError(
                f"动作维度不匹配：服务端声明 action_dim={server_action_dim}，当前客户端为 {action_dim}"
            )

    server_mode = metadata.get("action_mode")
    if server_mode is not None:
        if not isinstance(server_mode, str) or not server_mode:
            raise ValueError(f"服务端声明了非法的 action_mode={server_mode!r}")
        if server_mode != action_mode:
            raise ValueError(
                f"动作模式不匹配：服务端声明 action_mode={server_mode!r}，当前客户端为 {action_mode!r}"
            )

    server_obs_fmt = metadata.get("observation_format")
    if server_obs_fmt is not None:
        if not isinstance(server_obs_fmt, str) or not server_obs_fmt:
            raise ValueError(f"服务端声明了非法的 observation_format={server_obs_fmt!r}")
        if server_obs_fmt != observation_format:
            raise ValueError(
                f"观测格式不匹配：服务端要求 observation_format={server_obs_fmt!r}，当前客户端为 {observation_format!r}"
            )

    server_horizon = metadata.get("action_horizon")
    if server_horizon is not None:
        if isinstance(server_horizon, bool) or not isinstance(server_horizon, int) or server_horizon <= 0:
            raise ValueError(f"服务端声明了非法的 action_horizon={server_horizon!r}")
        if chunk_size > server_horizon:
            raise ValueError(
                f"chunk_size ({chunk_size}) 超过服务端模型 action_horizon ({server_horizon})"
            )

    if execute and strict_contract:
        required_keys = (
            "gripper_unit",
            "joint_unit",
            "action_dim",
            "action_mode",
            "observation_format",
            "action_horizon",
        )
        missing = [k for k in required_keys if metadata.get(k) is None]
        if missing:
            raise ValueError(
                f"实机严格契约校验失败：服务端 metadata 缺少必需字段 {missing}，拒绝启动"
            )

    if metadata.get("engine") == "apxinf":
        if not str(prompt or "").strip() and not bool(metadata.get("has_default_prompt")):
            raise ValueError(
                "APXinf 服务端未配置 --default-prompt 且客户端 prompt 为空；请显式传入任务 prompt"
            )


def compute_start_joint_diff(
    obs: dict[str, np.ndarray],
    split_action: dict[str, np.ndarray | None],
) -> float:
    """计算首步双臂 6 关节预测目标与当前关节观测的最大绝对偏差（rad）。"""
    diffs: list[float] = []
    for side in ("left", "right"):
        pred = split_action.get(side)
        if pred is None:
            continue
        key = f"{side}_joint_pos"
        if key not in obs:
            raise ValueError(f"当前观测缺少 {key}，无法核验首步关节偏差")
        cur = np.asarray(obs[key], dtype=np.float32).reshape(-1)
        pred_arr = np.asarray(pred, dtype=np.float32).reshape(-1)
        if cur.shape[0] < 6 or pred_arr.shape[0] < 6:
            raise ValueError(f"{side} 关节向量长度不足 6，无法核验首步关节偏差")
        diffs.append(float(np.max(np.abs(pred_arr[:6] - cur[:6]))))
    return max(diffs) if diffs else 0.0


def check_start_joint_diff(
    obs: dict[str, np.ndarray],
    split_action: dict[str, np.ndarray | None],
    *,
    execute: bool,
    action_mode: str,
    max_start_joint_diff_rad: float,
) -> float:
    """在 absolute_joint 模式下校验首步关节偏差，超限时在实机模式直接拒绝使能。"""
    if action_mode != "absolute_joint":
        return 0.0
    max_diff = compute_start_joint_diff(obs, split_action)
    if execute and max_start_joint_diff_rad > 0 and max_diff > max_start_joint_diff_rad:
        raise RuntimeError(
            f"首步预测关节目标与当前位姿偏差过大：{max_diff:.3f} rad ({math.degrees(max_diff):.1f}°) "
            f"> 阈值 {max_start_joint_diff_rad:.3f} rad，拒绝使能双臂！"
            "请先将双臂摆到合理起始位或显式调整 max_start_joint_diff_rad"
        )
    return max_diff
