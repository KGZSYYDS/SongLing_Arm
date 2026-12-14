"""Passive Piper CAN decoding and front-camera-driven timestamp matching."""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Generic, TypeVar

import can
from piper_sdk.piper_msgs.msg_v3 import ArmMsgFeedbackGripperEnums_V3, CanIDPiper, PiperMessage
from piper_sdk.protocol.protocol_v3 import C_PiperParserV3


CAMERA_NAMES = ("front", "left_wrist", "right_wrist")
ARM_NAMES = ("left", "right")
OFFSETS = (0x00, 0x10, 0x20)
JOINT_IDS = (
    CanIDPiper.ARM_JOINT_FEEDBACK_12.value,
    CanIDPiper.ARM_JOINT_FEEDBACK_34.value,
    CanIDPiper.ARM_JOINT_FEEDBACK_56.value,
)
GRIPPER_ID = CanIDPiper.ARM_GRIPPER_FEEDBACK.value
TARGET_IDS = (
    CanIDPiper.ARM_JOINT_CTRL_12.value,
    CanIDPiper.ARM_JOINT_CTRL_34.value,
    CanIDPiper.ARM_JOINT_CTRL_56.value,
)
TARGET_GRIPPER_ID = CanIDPiper.ARM_GRIPPER_CTRL.value
JOINT_FIELDS = (
    ("joint_1", "joint_2"),
    ("joint_3", "joint_4"),
    ("joint_5", "joint_6"),
)


@dataclass(frozen=True)
class Frame:
    timestamp: float
    number: int
    jpeg: bytes
    clock: str
    device_number: int | None = None


@dataclass(frozen=True)
class JointSample:
    timestamp: float
    axes: tuple[float, ...]
    joint_span: float


@dataclass(frozen=True)
class GripperSample:
    timestamp: float
    value: float
    unit: str = "mm"
    status_code: int | None = field(default=None, compare=False)
    set_zero: int | None = field(default=None, compare=False)
    effort: float | None = field(default=None, compare=False)


def camera_time(milliseconds: float, domain: str, arrival: float) -> tuple[float, str]:
    """A camera-relative clock cannot be compared to the CAN host clock."""
    seconds = milliseconds / 1000
    if domain in {"global_time", "system_time"} and isfinite(seconds):
        if -2.0 <= seconds - arrival <= 0.1:
            return seconds, domain
    return arrival, "host_arrival"


class JointAssembler:
    def __init__(
        self,
        max_span: float = 0.015,
        id_offset: int = 0,
        *,
        leader: bool = False,
        max_pair_gap: float | None = None,
    ):
        self.max_span = max_span
        # 200Hz CAN 周期约 5ms，同周期连续子包间隔通常 <=2ms；限制包间最大间隔防止(旧J1J2 + 新J3J4J5J6)跨周期拼包
        self.max_pair_gap = min(max_span, 0.0035) if max_pair_gap is None else float(max_pair_gap)
        self.id_offset = id_offset
        self.leader = leader
        self.joint_ids = TARGET_IDS if leader else JOINT_IDS
        self.gripper_id = TARGET_GRIPPER_ID if leader else GRIPPER_ID
        self.parts: dict[int, tuple[float, tuple[int, int]]] = {}
        self.last_part_time: float | None = None
        self.skipped = 0
        self.parser = C_PiperParserV3()
        self.message = PiperMessage()

    def feed(self, can_id: int, payload: bytes, timestamp: float) -> JointSample | GripperSample | None:
        can_id -= self.id_offset
        if len(payload) != 8 or not isfinite(timestamp) or timestamp <= 0:
            return None
        if can_id not in self.joint_ids and can_id != self.gripper_id:
            return None
        frame = can.Message(arbitration_id=can_id, data=payload, timestamp=timestamp, is_extended_id=False)
        if not self.parser.DecodeMessage(frame, self.message):
            return None
        if can_id == self.gripper_id:
            if self.leader:
                gripper = self.message.arm_gripper_ctrl_v3
                status = gripper.status_code
                if not 0 <= status <= 7:
                    return None
                return GripperSample(
                    timestamp,
                    gripper.grippers_val / 1000,
                    "deg" if status & 4 else "mm",
                    status_code=int(status),
                    set_zero=int(getattr(gripper, "set_zero", 0)),
                    effort=float(getattr(gripper, "grippers_effort", 0)) / 1000.0,
                )
            gripper = self.message.gripper_feedback_v3
            mode = ArmMsgFeedbackGripperEnums_V3.CtrlMode
            unit = {mode.WIDTH: "mm", mode.ANGLE: "deg"}.get(gripper.mode)
            if not unit:
                return None
            return GripperSample(
                timestamp,
                gripper.grippers_val / 1000,
                unit,
                effort=float(getattr(gripper, "grippers_effort", 0)) / 1000.0,
            )

        # 收到重复包、新周期起始包(J1/J2)、包间间隔超紧阈值或总跨度超限时，清空旧残包避免跨周期拼装混合姿态
        if self.parts and (
            can_id in self.parts
            or can_id == self.joint_ids[0]
            or (self.last_part_time is not None and (timestamp - self.last_part_time) > self.max_pair_gap)
            or timestamp - min(part[0] for part in self.parts.values()) > self.max_span
        ):
            self.parts.clear()
            self.last_part_time = None
            self.skipped += 1
        joint = self.message.arm_joint_ctrl if self.leader else self.message.arm_joint_feedback
        first, second = JOINT_FIELDS[self.joint_ids.index(can_id)]
        self.parts[can_id] = (timestamp, (getattr(joint, first), getattr(joint, second)))
        self.last_part_time = timestamp
        if len(self.parts) < len(self.joint_ids):
            return None

        times = sorted(part[0] for part in self.parts.values())
        axes_deg = tuple(raw / 1000 for pair in self.joint_ids for raw in self.parts[pair][1])
        self.parts.clear()
        self.last_part_time = None
        span = times[-1] - times[0]
        if span > self.max_span:
            self.skipped += 1
            return None
        return JointSample(times[1], axes_deg, span)


Timed = TypeVar("Timed", Frame, JointSample, GripperSample)


class SampleBuffer(Generic[Timed]):
    def __init__(self, length: int):
        self.samples: deque[Timed] = deque(maxlen=length)
        self.latest_time = float("-inf")

    def append(self, value: Timed) -> None:
        if value.timestamp < self.latest_time - 0.5:
            self.samples.clear()
            self.latest_time = float("-inf")
        self.samples.append(value)
        self.latest_time = max(self.latest_time, value.timestamp)

    def nearest(self, timestamp: float, tolerance: float) -> Timed | None:
        # Prefer the earlier observation if two candidates are equally distant.
        best = min(self.samples,
                   key=lambda item: (abs(item.timestamp - timestamp), item.timestamp), default=None)
        if best is not None and abs(best.timestamp - timestamp) <= tolerance:
            return best
        return None

    def latest_at_or_before(self, timestamp: float, max_future: float = 0.0) -> Timed | None:
        """零阶保持（ZOH）：返回不晚于 timestamp + max_future 的最新有效样本。"""
        limit = timestamp + max_future
        for item in reversed(self.samples):
            if item.timestamp <= limit:
                return item
        return None


@dataclass(frozen=True)
class Match:
    anchor: Frame
    cameras: dict[str, Frame | None]
    joints: dict[str, JointSample | None]
    grippers: dict[str, GripperSample | None]
    targets: dict[str, tuple[JointSample | None, GripperSample | None]] = field(default_factory=dict)
    required_targets: tuple[str, ...] = ()
    target_held: dict[str, tuple[bool, bool]] = field(default_factory=dict)

    @property
    def missing(self) -> list[str]:
        missing = (
            [name for name, frame in self.cameras.items() if frame is None]
            + [name + "_joints" for name, joint in self.joints.items() if joint is None]
            + [name + "_gripper" for name, grip in self.grippers.items() if grip is None]
        )
        for arm in self.required_targets:
            joint, grip = self.targets.get(arm, (None, None))
            if joint is None:
                missing.append(f"{arm}_target_joints")
            if grip is None:
                missing.append(f"{arm}_target_gripper")
        return missing

    @property
    def paired(self) -> bool:
        return not self.missing


class CameraMatcher:
    """Each front frame produces exactly one Match, even when sources are missing."""

    def __init__(self, cameras: tuple[str, ...], arms: tuple[str, ...], *, max_skew: float,
                 max_gripper_skew: float = 0.035, wait: float = 0.12,
                 required_targets: tuple[str, ...] = (), hold_targets: bool = False):
        self.wrists: dict[str, SampleBuffer[Frame]] = {name: SampleBuffer(120) for name in cameras if name != "front"}
        self.joints: dict[str, SampleBuffer[JointSample]] = {name: SampleBuffer(600) for name in arms}
        self.grippers: dict[str, SampleBuffer[GripperSample]] = {name: SampleBuffer(600) for name in arms}
        self.target_joints: dict[str, SampleBuffer[JointSample]] = {name: SampleBuffer(600) for name in arms}
        self.target_grippers: dict[str, SampleBuffer[GripperSample]] = {name: SampleBuffer(600) for name in arms}
        self.required_targets = tuple(arm for arm in required_targets if arm in self.target_joints)
        self.hold_targets = bool(hold_targets)
        # 启用主臂静止零阶保持(hold_targets)时，静止主臂会停发 CAN 帧，因此等待集合不阻塞等待目标新包，避免每帧白等 120ms
        waited_targets = (
            ()
            if self.hold_targets
            else (
                *(self.target_joints[arm] for arm in self.required_targets),
                *(self.target_grippers[arm] for arm in self.required_targets),
            )
        )
        self.buffers = (
            *self.wrists.values(),
            *self.joints.values(),
            *self.grippers.values(),
            *waited_targets,
        )
        self.pending: deque[tuple[Frame, float]] = deque()
        self.max_skew = max_skew
        self.max_gripper_skew = max_gripper_skew
        self.wait = wait
        self.last_front_number = -1

    def push_frame(self, name: str, frame: Frame, arrived: float) -> None:
        if name != "front":
            self.wrists[name].append(frame)
        elif frame.number > self.last_front_number:
            self.last_front_number = frame.number
            self.pending.append((frame, arrived + self.wait))

    def push_joint(self, arm: str, sample: JointSample, *, leader: bool = False) -> None:
        (self.target_joints if leader else self.joints)[arm].append(sample)

    def push_gripper(self, arm: str, sample: GripperSample, *, leader: bool = False) -> None:
        (self.target_grippers if leader else self.grippers)[arm].append(sample)

    def _targets_with_hold(self, timestamp: float):
        targets: dict[str, tuple[JointSample | None, GripperSample | None]] = {}
        held: dict[str, tuple[bool, bool]] = {}
        for name, j_buf in self.target_joints.items():
            g_buf = self.target_grippers[name]
            joint = j_buf.nearest(timestamp, self.max_skew)
            j_held = False
            if joint is None and self.hold_targets:
                joint = j_buf.latest_at_or_before(timestamp, self.max_skew)
                j_held = joint is not None
            grip = g_buf.nearest(timestamp, self.max_gripper_skew)
            g_held = False
            if grip is None and self.hold_targets:
                grip = g_buf.latest_at_or_before(timestamp, self.max_gripper_skew)
                g_held = grip is not None
            targets[name] = (joint, grip)
            if j_held or g_held:
                held[name] = (j_held, g_held)
        return targets, held

    def targets_at(self, timestamp: float):
        targets, _ = self._targets_with_hold(timestamp)
        return targets

    def resolve(self, now: float, *, flush: bool = False) -> list[Match]:
        results = []
        while self.pending:
            frame, deadline = self.pending[0]
            anchor = frame.timestamp
            if not flush and now < deadline and any(buffer.latest_time < anchor for buffer in self.buffers):
                break
            self.pending.popleft()
            targets, held = self._targets_with_hold(anchor)
            results.append(Match(
                frame,
                {"front": frame, **{name: buf.nearest(anchor, self.max_skew) for name, buf in self.wrists.items()}},
                {name: buf.nearest(anchor, self.max_skew) for name, buf in self.joints.items()},
                {name: buf.nearest(anchor, self.max_gripper_skew) for name, buf in self.grippers.items()},
                targets,
                required_targets=self.required_targets,
                target_held=held,
            ))
        return results


def camera_view(frame: Frame, reference: float | None = None, *, image: bool = False) -> dict:
    view = {"time": frame.timestamp, "number": frame.number, "device_number": frame.device_number,
            "clock": frame.clock, "delta_ms": delta_ms(frame.timestamp, reference)}
    if image:
        view["jpeg"] = base64.b64encode(frame.jpeg).decode("ascii")
    return view


def delta_ms(timestamp: float, reference: float | None) -> float | None:
    return None if reference is None else round((timestamp - reference) * 1000, 3)


def arm_view(
    joint: JointSample | None,
    grip: GripperSample | None,
    reference: float | None = None,
    *,
    joint_held: bool = False,
    gripper_held: bool = False,
) -> dict:
    view = {
        "axes": [*(joint.axes if joint else [None] * 6), grip.value if grip else None],
        "gripper_unit": grip.unit if grip else None,
        "joint_time": joint.timestamp if joint else None,
        "joint_delta_ms": delta_ms(joint.timestamp, reference) if joint else None,
        "joint_span_ms": round(joint.joint_span * 1000, 3) if joint else None,
        "gripper_time": grip.timestamp if grip else None,
        "gripper_delta_ms": delta_ms(grip.timestamp, reference) if grip else None,
    }
    if joint_held:
        view["joint_held"] = True
    if gripper_held:
        view["gripper_held"] = True
    if grip is not None:
        if grip.status_code is not None:
            view["gripper_status_code"] = grip.status_code
        if grip.set_zero is not None:
            view["gripper_set_zero"] = grip.set_zero
        if grip.effort is not None:
            view["gripper_effort"] = round(grip.effort, 4)
    return view


def sample_view(match: Match, *, images: bool = False) -> dict:
    t = match.anchor.timestamp
    return {
        "time": t, "front_number": match.anchor.number, "paired": match.paired, "missing": match.missing,
        "cameras": {name: camera_view(frame, t, image=images) if frame else None for name, frame in match.cameras.items()},
        "arms": {name: arm_view(joint, match.grippers[name], t) for name, joint in match.joints.items()},
        "targets": {
            name: arm_view(
                joint,
                grip,
                t,
                joint_held=match.target_held.get(name, (False, False))[0],
                gripper_held=match.target_held.get(name, (False, False))[1],
            )
            for name, (joint, grip) in match.targets.items()
        },
    }


def chart_row(sample: dict) -> dict:
    return {
        "time": sample["time"],
        "axes": {name: arm["axes"] for name, arm in sample["arms"].items()},
        "gripper_units": {name: arm.get("gripper_unit", "mm") for name, arm in sample["arms"].items()},
        "targets": {name: arm["axes"] for name, arm in sample.get("targets", {}).items()},
        "target_units": {name: arm.get("gripper_unit", "mm") for name, arm in sample.get("targets", {}).items()},
    }
