from __future__ import annotations

import dataclasses
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from piperx_toolkit.env import units
from piperx_toolkit.env.mock_sdk import MockPiperInterface
from piperx_toolkit.types import Backend

logger = logging.getLogger(__name__)

PIPER_JOINT_NAMES = ("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6")
TEACHING_ROLE_CODE = 0xFA
FOLLOWER_ROLE_CODE = 0xFC
CTRL_MODE_STANDBY = 0x00
CTRL_MODE_CAN = 0x01
CTRL_MODE_TEACH = 0x02
CTRL_MODE_LINKAGE_TEACH_INPUT = 0x06
ALLOWED_MOTION_CTRL_MODES = frozenset({CTRL_MODE_STANDBY, CTRL_MODE_CAN})
# 松灵 PiPER 6 关节安全软限位（弧度），对齐官方 C_PiperParamManager 并对 J2/J3 零点留 ±0.08 rad 微偏余量、J6 兼容 V3 ±180°
PIPER_JOINT_LIMITS_RAD: tuple[tuple[float, float], ...] = (
    (-2.65, 2.65),
    (-0.08, 3.18),
    (-3.00, 0.08),
    (-1.80, 1.80),
    (-1.28, 1.28),
    (-3.16, 3.16),
)


@dataclass
class PiperArmConfig:
    name: str
    can_name: str
    backend: Backend = "sdk"
    judge_flag: bool = False
    can_auto_init: bool = True
    log_level: str = "WARNING"
    startup_sleep_s: float = 0.1
    enable_on_connect: bool = False
    enable_timeout_s: float = 3.0
    speed_ratio: int = 100
    high_follow: bool = True
    mode_refresh_interval_s: float = 1.0
    gripper_open_raw: int = 70_000
    gripper_closed_raw: int = 0
    gripper_unit: Literal["norm", "meter"] = "norm"
    gripper_effort: int = 1000
    gripper_status_code: int = 0x01
    max_feedback_age_s: float = 0.5
    enforce_joint_limits: bool = True
    joint_limits_rad: tuple[tuple[float, float], ...] = PIPER_JOINT_LIMITS_RAD


@dataclass
class PiperArmState:
    joint_pos: np.ndarray
    eef_pos: np.ndarray
    joint_qvel: np.ndarray
    joint_effort: np.ndarray
    timestamp: float
    ctrl_mode: int | None = None
    feedback_timestamp: float = 0.0
    arm_error_code: int | None = None


def _safe_call(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(obj, method_name)
    try:
        return method(*args, **kwargs)
    except TypeError:
        if kwargs:
            return method(*args)
        raise


def _to_plain(value: Any, depth: int = 0) -> Any:
    if depth > 5:
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_plain(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_plain(v, depth + 1) for k, v in value.items()}
    if hasattr(value, "__dict__"):
        return {
            str(k): _to_plain(v, depth + 1)
            for k, v in vars(value).items()
            if not str(k).startswith("_")
        }
    return repr(value)


def _child(obj: Any, *names: str) -> Any | None:
    for name in names:
        if obj is not None and hasattr(obj, name):
            return getattr(obj, name)
    return None


def _value(obj: Any, candidates: tuple[str, ...], default: float = 0.0) -> float:
    if obj is None:
        return float(default)
    for name in candidates:
        if hasattr(obj, name):
            try:
                return float(getattr(obj, name))
            except (TypeError, ValueError):
                continue
    return float(default)


def _require_value(obj: Any, candidates: tuple[str, ...], *, label: str) -> float:
    if obj is None:
        raise RuntimeError(f"Missing feedback container for {label}")
    for name in candidates:
        if hasattr(obj, name):
            raw = getattr(obj, name)
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid non-numeric feedback for {label}.{name}: {raw!r}") from exc
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite feedback for {label}.{name}: {val!r}")
            return val
    raise RuntimeError(f"Missing required feedback field for {label} (tried {candidates})")


def _enum_to_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return int(value)
    if hasattr(value, "value"):
        try:
            return int(value.value)
        except (TypeError, ValueError):
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_log_level(level_name: str) -> Any | None:
    try:
        from piper_sdk import LogLevel  # type: ignore
    except ModuleNotFoundError:
        return None
    return getattr(LogLevel, level_name.upper(), None)


class PiperArm:
    """Thin adapter around one Piper SDK interface."""

    def __init__(self, config: PiperArmConfig):
        self.config = config
        self.arm: Any | None = None
        self.connected = False
        self._last_mode_refresh_t = 0.0
        self._last_state: PiperArmState | None = None

    def connect(self, start_thread: bool = True) -> None:
        if self.connected:
            return
        if self.config.backend == "mock":
            interface_cls = MockPiperInterface
            kwargs: dict[str, Any] = {"can_name": self.config.can_name}
        else:
            try:
                from piper_sdk import C_PiperInterface_V3  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "The hardware backend requires Piper V3. Install the local piper_sdk "
                    "checkout or use backend='mock' for offline tests."
                ) from exc
            interface_cls = C_PiperInterface_V3
            kwargs = {
                "can_name": self.config.can_name,
                "judge_flag": self.config.judge_flag,
                "can_auto_init": self.config.can_auto_init,
            }
            log_level = _parse_log_level(self.config.log_level)
            if log_level is not None:
                kwargs["logger_level"] = log_level

        self.arm = interface_cls(**kwargs)
        _safe_call(self.arm, "ConnectPort", start_thread=start_thread)
        if self.config.startup_sleep_s > 0:
            time.sleep(self.config.startup_sleep_s)
        self.connected = True
        if self.config.enable_on_connect:
            self.enable_or_raise()

    def disconnect(self) -> None:
        if self.arm is None:
            self.connected = False
            return
        try:
            self.arm.DisconnectPort()
        finally:
            self.connected = False

    def ensure_connected(self) -> Any:
        if self.arm is None or not self.connected:
            raise RuntimeError(f"{self.config.name} arm is not connected")
        return self.arm

    def enable(self) -> bool:
        arm = self.ensure_connected()
        deadline = time.monotonic() + max(0.0, self.config.enable_timeout_s)
        while time.monotonic() <= deadline:
            if bool(arm.EnablePiper()):
                return True
            time.sleep(0.05)
        return False

    def enable_or_raise(self) -> None:
        if not self.enable():
            raise RuntimeError(
                f"{self.config.name} arm ({self.config.can_name}) failed to enable within "
                f"{self.config.enable_timeout_s:.1f}s"
            )

    def disable(self) -> None:
        arm = self.ensure_connected()
        if hasattr(arm, "DisableArm"):
            arm.DisableArm(7)

    def safe_stop(self) -> bool:
        """安全停机：仅在当前模式允许且拿到新鲜反馈时下发保持当前位姿指令，绝不发送陈旧目标，也不盲目失能掉臂。

        返回 True 表示未连接（无需停机）或已成功下发保持指令；返回 False 表示停机命令未能确认发送。
        """
        if not self.connected or self.arm is None:
            return True
        try:
            try:
                self.guard_can_accept_motion()
            except Exception as exc:
                logger.warning(
                    "Skipping safe_stop hold command on %s arm because arm status/mode is unsafe: %s",
                    self.config.name,
                    exc,
                )
                return False

            hold_pos: np.ndarray | None = None
            try:
                hold_pos = self.read_state().joint_pos.copy()
            except Exception as exc:
                # 仅允许使用仍在新鲜度窗口内的缓存；过期缓存绝不下发，防止把旧姿态发出去甩臂
                last = self._last_state
                max_age = self.config.max_feedback_age_s if self.config.max_feedback_age_s > 0 else 0.5
                if last is not None and (time.time() - float(last.timestamp)) <= max_age:
                    hold_pos = last.joint_pos.copy()
                else:
                    logger.warning(
                        "Skipping safe_stop hold command on %s arm: live feedback failed (%s) and cached state is stale/absent",
                        self.config.name,
                        exc,
                    )
                    return False

            if hold_pos is not None and np.all(np.isfinite(hold_pos)):
                # 发送保持指令前再做一次快速模式与错误复核，防止读状态期间切入示教/故障仍发 JointCtrl
                try:
                    self.guard_can_accept_motion()
                except Exception as exc:
                    logger.warning("Aborting safe_stop hold on %s arm after mode/status change: %s", self.config.name, exc)
                    return False
                # 以保守低速刷新一次当前姿态指令，令底层平滑停稳在当前位置；并校验底层 CAN 发送结果
                arm_can = getattr(self.arm, "_arm_can", None)
                orig_send = getattr(arm_can, "SendCanMessage", None) if arm_can is not None else None
                can_status = getattr(arm_can, "CAN_STATUS", None) if arm_can is not None else None
                success_status = getattr(can_status, "SEND_MESSAGE_SUCCESS", None) if can_status is not None else None
                can_results: list[Any] = []
                wrap_can = callable(orig_send) and success_status is not None
                if wrap_can:
                    def _observed_send(*args, **kwargs):
                        res = orig_send(*args, **kwargs)
                        can_results.append(res)
                        return res

                    arm_can.SendCanMessage = _observed_send
                try:
                    sent_any_cmd = False
                    if hasattr(self.arm, "MotionCtrl_2"):
                        sent_any_cmd = True
                        if self.arm.MotionCtrl_2(0x01, 0x01, min(20, max(1, int(self.config.speed_ratio))), 0x00) is False:
                            return False
                    if hasattr(self.arm, "JointCtrl"):
                        sent_any_cmd = True
                        if self.arm.JointCtrl(*units.rad_to_joint_raw(hold_pos[:6])) is False:
                            return False
                finally:
                    if wrap_can:
                        arm_can.SendCanMessage = orig_send
                if wrap_can and sent_any_cmd:
                    if not can_results or any(res is not success_status for res in can_results):
                        logger.error(
                            "safe_stop CAN send failed on %s arm: results=%r",
                            self.config.name,
                            can_results,
                        )
                        return False
                return True
            return False
        except Exception:
            logger.exception("Failed to send safe_stop hold command to %s arm", self.config.name)
            return False

    def set_teaching_input_role(self) -> None:
        arm = self.ensure_connected()
        arm.MasterSlaveConfig(TEACHING_ROLE_CODE, 0x00, 0x00, 0x00)

    def set_motion_output_role(self) -> None:
        arm = self.ensure_connected()
        arm.MasterSlaveConfig(FOLLOWER_ROLE_CODE, 0x00, 0x00, 0x00)

    def reset_after_teaching(self) -> None:
        arm = self.ensure_connected()
        arm.MotionCtrl_1(0x02, 0x00, 0x00)

    def configure_gripper_teaching_pendant(self, teaching_range: int = 100, max_range_mm: int = 70) -> None:
        arm = self.ensure_connected()
        if hasattr(arm, "GripperTeachingPendantParamConfig"):
            arm.GripperTeachingPendantParamConfig(teaching_range, max_range_mm, 1)
        if hasattr(arm, "ArmParamEnquiryAndConfig"):
            arm.ArmParamEnquiryAndConfig(4)

    def _extract_feedback_timestamp(self, msg: Any, *, label: str, now: float) -> float:
        if msg is None:
            raise RuntimeError(f"{self.config.name} arm returned None for {label}")
        if hasattr(msg, "time_stamp"):
            raw_ts = getattr(msg, "time_stamp")
            try:
                ts = float(raw_ts)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{self.config.name} arm {label} has invalid time_stamp={raw_ts!r}"
                ) from exc
            if not math.isfinite(ts) or ts <= 0.0:
                raise RuntimeError(
                    f"{self.config.name} arm {label} has missing/zero CAN feedback timestamp ({ts!r})"
                )
            if self.config.max_feedback_age_s > 0.0:
                age_s = now - ts
                if age_s > self.config.max_feedback_age_s:
                    raise RuntimeError(
                        f"{self.config.name} arm {label} feedback is stale "
                        f"(age={age_s:.3f}s > max_feedback_age_s={self.config.max_feedback_age_s:.3f}s)"
                    )
            return ts
        if self.config.backend == "sdk":
            raise RuntimeError(f"{self.config.name} arm {label} missing time_stamp on SDK backend")
        return now

    def read_status_summary(self) -> tuple[int | None, int | None, float]:
        arm = self.ensure_connected()
        now = time.time()
        msg = arm.GetArmStatus()
        ts = self._extract_feedback_timestamp(msg, label="GetArmStatus", now=now)
        status = _child(msg, "arm_status", "status")
        ctrl_mode = _enum_to_int(_child(status, "ctrl_mode") if status is not None else None)
        arm_status_code = _enum_to_int(_child(status, "arm_status") if status is not None else None)
        err_code = _enum_to_int(_child(status, "err_code") if status is not None else None)
        error_value = arm_status_code if (arm_status_code is not None and arm_status_code != 0) else err_code
        return ctrl_mode, error_value, ts

    def read_ctrl_mode(self) -> int | None:
        arm = self.ensure_connected()
        msg = arm.GetArmStatus()
        status = _child(msg, "arm_status", "status")
        return _enum_to_int(_child(status, "ctrl_mode") if status is not None else None)

    def guard_can_accept_motion(self) -> None:
        mode, error_code, _ = self.read_status_summary()
        if mode is None:
            raise RuntimeError(
                f"{self.config.name} arm ({self.config.can_name}) returned unknown ctrl_mode=None; "
                "refusing to enable or send motion commands."
            )
        if mode in {CTRL_MODE_TEACH, CTRL_MODE_LINKAGE_TEACH_INPUT}:
            raise RuntimeError(
                f"{self.config.name} arm appears to be in teaching/master input mode "
                f"(ctrl_mode=0x{mode:02X}). Switch it to motion/follower role and power-cycle "
                "before policy deployment."
            )
        if mode not in ALLOWED_MOTION_CTRL_MODES:
            raise RuntimeError(
                f"{self.config.name} arm is in unsupported ctrl_mode=0x{mode:02X} "
                f"(allowed: {sorted(hex(m) for m in ALLOWED_MOTION_CTRL_MODES)})."
            )
        if error_code is not None and error_code != 0:
            raise RuntimeError(
                f"{self.config.name} arm ({self.config.can_name}) reports non-zero error/status code "
                f"0x{error_code:02X}; clear arm fault before policy deployment."
            )

    def _send_motion_mode(self, motion_type: str) -> None:
        arm = self.ensure_connected()
        move_mode = 0x01 if motion_type == "joint" else 0x00
        mit_mode = 0xAD if self.config.high_follow else 0x00
        arm.MotionCtrl_2(0x01, move_mode, self.config.speed_ratio, mit_mode)
        self._last_mode_refresh_t = time.monotonic()

    def _refresh_motion_mode_if_needed(self, motion_type: str) -> None:
        interval = self.config.mode_refresh_interval_s
        if interval <= 0:
            return
        if time.monotonic() - self._last_mode_refresh_t >= interval:
            self._send_motion_mode(motion_type)

    def _gripper_raw_to_public(self, raw: float) -> float:
        if self.config.gripper_unit == "meter":
            # 与 vla/src/openpi/training/piper_sqlite.py 保持一致：µm -> m，保留原始测量值不截断
            return float(raw) / 1_000_000.0
        return units.gripper_raw_to_norm(
            raw,
            open_raw=self.config.gripper_open_raw,
            closed_raw=self.config.gripper_closed_raw,
        )

    def _gripper_public_to_raw(self, value: float) -> int:
        if self.config.gripper_unit == "meter":
            low = min(self.config.gripper_closed_raw, self.config.gripper_open_raw)
            high = max(self.config.gripper_closed_raw, self.config.gripper_open_raw)
            return int(round(float(np.clip(float(value) * 1_000_000.0, low, high))))
        return units.gripper_norm_to_raw(
            float(value),
            open_raw=self.config.gripper_open_raw,
            closed_raw=self.config.gripper_closed_raw,
        )

    def validate_joint_target(self, target: np.ndarray) -> np.ndarray:
        arr = np.asarray(target, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 7:
            raise ValueError(f"{self.config.name} joint target must have shape (7,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.config.name} joint target contains NaN/Inf: {arr.tolist()}")
        if self.config.enforce_joint_limits:
            for idx, (lo, hi) in enumerate(self.config.joint_limits_rad):
                val = float(arr[idx])
                if val < lo or val > hi:
                    raise ValueError(
                        f"{self.config.name} joint_{idx + 1} target {val:.4f} rad out of safe limit [{lo:.3f}, {hi:.3f}]"
                    )
            g_val = float(arr[6])
            if self.config.gripper_unit == "meter":
                if g_val < -0.02 or g_val > 0.15:
                    raise ValueError(
                        f"{self.config.name} gripper target {g_val:.4f} m out of safe sanity bounds [-0.02, 0.15]"
                    )
            else:
                if g_val < -0.2 or g_val > 1.2:
                    raise ValueError(
                        f"{self.config.name} gripper target {g_val:.4f} out of safe norm bounds [-0.2, 1.2]"
                    )
        return arr

    def validate_eef_target(self, target: np.ndarray) -> np.ndarray:
        arr = np.asarray(target, dtype=np.float32).reshape(-1)
        if arr.shape[0] != 7:
            raise ValueError(f"{self.config.name} EEF target must have shape (7,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.config.name} EEF target contains NaN/Inf: {arr.tolist()}")
        return arr

    def send_joint_target(self, target: np.ndarray) -> None:
        arm = self.ensure_connected()
        arr = self.validate_joint_target(target)
        self._refresh_motion_mode_if_needed("joint")
        joint_raw = units.rad_to_joint_raw(arr[:6])
        grip_raw = self._gripper_public_to_raw(float(arr[6]))
        arm.JointCtrl(*joint_raw)
        arm.GripperCtrl(abs(grip_raw), self.config.gripper_effort, self.config.gripper_status_code, 0x00)

    def send_eef_target(self, target: np.ndarray) -> None:
        arm = self.ensure_connected()
        arr = self.validate_eef_target(target)
        self._refresh_motion_mode_if_needed("eef")
        pose_raw, _ = units.eef_to_raw(
            arr,
            open_raw=self.config.gripper_open_raw,
            closed_raw=self.config.gripper_closed_raw,
        )
        grip_raw = self._gripper_public_to_raw(float(arr[6]))
        arm.EndPoseCtrl(*pose_raw)
        arm.GripperCtrl(abs(grip_raw), self.config.gripper_effort, self.config.gripper_status_code, 0x00)

    def _snapshot_joint_raw_and_ts(self, arm: Any, now: float) -> tuple[list[float], float]:
        """读取 6 关节与时间戳，并在 SDK 共享对象存在并发更新风险时做一致性重试；多次仍撕裂直接拒绝。"""
        for _ in range(5):
            joint_msg = arm.GetArmJointMsgs()
            ts_before = self._extract_feedback_timestamp(joint_msg, label="GetArmJointMsgs", now=now)
            joint_state = _child(joint_msg, "joint_state", "joint", "arm_joint")
            vals = [
                _require_value(
                    joint_state,
                    (name, name.upper(), name.replace("_", ""), f"{name}_pos"),
                    label=f"{self.config.name}.{name}",
                )
                for name in PIPER_JOINT_NAMES
            ]
            ts_after = getattr(joint_msg, "time_stamp", ts_before)
            if not hasattr(joint_msg, "time_stamp") or float(ts_after) == ts_before:
                return vals, ts_before
        raise RuntimeError(
            f"{self.config.name} arm failed to obtain a consistent CAN joint snapshot after 5 attempts"
        )

    def read_state(self) -> PiperArmState:
        arm = self.ensure_connected()
        now = time.time()
        joint_raw, joint_ts = self._snapshot_joint_raw_and_ts(arm, now)

        # V3 固件额外提供 GetArmGripperMsgs_V3，包含 mode(0=宽度/1=角度)，严格核验避免角度被当成米
        gripper_msg = None
        gripper_state = None
        if hasattr(arm, "GetArmGripperMsgs_V3"):
            v3_msg = arm.GetArmGripperMsgs_V3()
            v3_ts = getattr(v3_msg, "time_stamp", 0.0) if v3_msg is not None else 0.0
            if isinstance(v3_ts, (int, float)) and v3_ts > 0.0:
                gripper_msg = v3_msg
                gripper_state = _child(v3_msg, "gripper_state", "gripper", "gripper_msg")
                g_mode = _enum_to_int(_child(gripper_state, "mode") if gripper_state is not None else None)
                if g_mode is None:
                    raise RuntimeError(
                        f"{self.config.name} arm V3 gripper feedback missing mode field; refusing to interpret unit"
                    )
                if g_mode != 0:
                    raise RuntimeError(
                        f"{self.config.name} arm V3 gripper is in non-width mode (mode=0x{g_mode:02X}); "
                        "width mode (0x00) is required for meter/norm control."
                    )
            elif self.config.backend == "sdk":
                raise RuntimeError(
                    f"{self.config.name} arm V3 GetArmGripperMsgs_V3 has missing/zero timestamp ({v3_ts!r})"
                )
        if gripper_msg is None:
            gripper_msg = arm.GetArmGripperMsgs()
            gripper_state = _child(gripper_msg, "gripper_state", "gripper", "gripper_msg")
        gripper_ts = self._extract_feedback_timestamp(gripper_msg, label="GetArmGripperMsgs", now=now)
        eef_msg = arm.GetArmEndPoseMsgs()

        gripper_raw = _require_value(
            gripper_state,
            ("grippers_val", "grippers_angle", "gripper_angle", "angle", "pos"),
            label=f"{self.config.name}.gripper",
        )
        gripper_val = self._gripper_raw_to_public(gripper_raw)

        joint_pos = np.concatenate(
            [units.joint_raw_to_rad(joint_raw), np.array([gripper_val], dtype=np.float32)]
        ).astype(np.float32)
        if not np.all(np.isfinite(joint_pos)):
            raise RuntimeError(f"{self.config.name} arm produced non-finite joint_pos: {joint_pos.tolist()}")

        eef_state = _child(eef_msg, "end_pose", "tcp_pose", "arm_end_pose", "pose")
        raw_pose = [
            _value(eef_state, ("X_axis", "x_axis", "x", "X", "pose_x")),
            _value(eef_state, ("Y_axis", "y_axis", "y", "Y", "pose_y")),
            _value(eef_state, ("Z_axis", "z_axis", "z", "Z", "pose_z")),
            _value(eef_state, ("RX_axis", "rx_axis", "rx", "RX", "roll")),
            _value(eef_state, ("RY_axis", "ry_axis", "ry", "RY", "pitch")),
            _value(eef_state, ("RZ_axis", "rz_axis", "rz", "RZ", "yaw")),
        ]
        eef_pos = units.raw_to_eef(
            raw_pose,
            gripper_raw=gripper_raw,
            open_raw=self.config.gripper_open_raw,
            closed_raw=self.config.gripper_closed_raw,
        )
        eef_pos[6] = np.float32(gripper_val)

        fb_ts = min(joint_ts, gripper_ts)
        if self._last_state is None:
            qvel = np.zeros(7, dtype=np.float32)
        else:
            dt = max(1e-6, fb_ts - self._last_state.timestamp)
            qvel = ((joint_pos - self._last_state.joint_pos) / dt).astype(np.float32)

        effort = np.zeros(7, dtype=np.float32)
        ctrl_mode = None
        arm_error_code = None
        try:
            ctrl_mode, arm_error_code, _ = self.read_status_summary()
        except Exception:
            logger.debug("Could not read status summary for %s", self.config.name, exc_info=True)

        state = PiperArmState(
            joint_pos=joint_pos,
            eef_pos=eef_pos,
            joint_qvel=qvel,
            joint_effort=effort,
            timestamp=fb_ts,
            ctrl_mode=ctrl_mode,
            feedback_timestamp=fb_ts,
            arm_error_code=arm_error_code,
        )
        self._last_state = state
        return state

    def diagnostics_snapshot(self) -> dict[str, Any]:
        arm = self.ensure_connected()
        out: dict[str, Any] = {"config": dataclasses.asdict(self.config)}
        for name in (
            "GetArmStatus",
            "GetArmJointMsgs",
            "GetArmGripperMsgs",
            "GetArmEndPoseMsgs",
            "GetArmJointCtrl",
            "GetArmGripperCtrl",
            "GetGripperTeachingPendantParamFeedback",
        ):
            if not hasattr(arm, name):
                continue
            try:
                out[name] = _to_plain(getattr(arm, name)())
            except Exception as exc:
                out[name] = {"error": repr(exc)}
        return out

