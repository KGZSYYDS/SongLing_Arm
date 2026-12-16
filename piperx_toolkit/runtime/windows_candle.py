"""Piper V3 CAN monitoring, isolated control and diagnostic logs."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from errno import EACCES, EBUSY
import gzip
import json
from pathlib import Path
from queue import Empty, Queue
from struct import unpack
from threading import Event, Thread
from time import monotonic

import can
import libusb_package
import usb.core
import usb.util
from gs_usb.constants import GS_CAN_MODE_HW_TIMESTAMP, GS_CAN_MODE_LISTEN_ONLY
from gs_usb.gs_usb import GsUsb
from gs_usb.gs_usb_frame import GS_USB_NONE_ECHO_ID, GsUsbFrame
from piper_sdk.piper_msgs.msg_v3 import (
    ArmMsgJointCtrl, ArmMsgMasterSlaveModeConfig, ArmMsgMotionCtrl_1,
    ArmMsgMotionCtrl_2, ArmMsgMotorEnableDisableConfig,
    ArmMsgSearchMotorMaxAngleSpdAccLimit, ArmMsgType, PiperMessage,
)
from piper_sdk.protocol.protocol_v3 import C_PiperParserV3

from .paths import find_repo_root


WORK = find_repo_root(__file__) / ".work" / "piper-debug"
CAN_BITRATE = 1_000_000
OFFSETS = (0, 0x10, 0x20)
FEEDBACK_IDS = (0x2A5, 0x2A6, 0x2A7)
PERIODIC_FEEDBACK_IDS = range(0x2A1, 0x2A9)
TARGET_IDS = (0x155, 0x156, 0x157)
CONTROL_IDS = (0x151, *TARGET_IDS, 0x159)
LOW_SPEED_IDS = tuple(range(0x261, 0x267))
JOINT_TYPES = (
    ArmMsgType.PiperMsgJointCtrl_12,
    ArmMsgType.PiperMsgJointCtrl_34,
    ArmMsgType.PiperMsgJointCtrl_56,
)
FRESH = 0.30
ERROR_BURST_GAP = 1.0
STEP_PERIOD = 0.10
STEP_DEGREES = 0.5
POSITION_TOLERANCE = 0.18


def hex_id(value):
    return f"0x{value:03X}"


def joint_target_frames(angles_deg, control_offset=0, *, speed_ratio=5, high_follow=False):
    """The same SDK encoder for debugger and model-driven joint commands."""
    parser = C_PiperParserV3()
    joint = ArmMsgJointCtrl(*(round(angle*1000) for angle in angles_deg))
    commands = [(ArmMsgType.PiperMsgMotionCtrl_2, 'arm_motion_ctrl_2',
                 ArmMsgMotionCtrl_2(1, 1, speed_ratio, 0xAD if high_follow else 0))]
    commands.extend((kind, 'arm_joint_ctrl', joint) for kind in JOINT_TYPES)
    frames = []
    for kind, field, value in commands:
        frame = can.Message(is_extended_id=False)
        message = PiperMessage(type_=kind, **{field:value})
        if not parser.EncodeMessage(message, frame):
            raise RuntimeError('SDK 无法编码关节目标')
        frames.append((frame.arbitration_id+control_offset, bytes(frame.data)))
    return frames


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Profile:
    role: str
    feedback: int
    control: int
    linkage: int

    def __post_init__(self):
        if self.role not in ("leader", "follower"):
            raise ValueError("角色无效")
        if any(offset not in OFFSETS for offset in (self.feedback, self.control, self.linkage)):
            raise ValueError("偏移必须为 0x00、0x10 或 0x20")

    @property
    def joint_ids(self):
        ids, offset = (TARGET_IDS, self.linkage) if self.role == "leader" else (FEEDBACK_IDS, self.feedback)
        return tuple(value + offset for value in ids)


GROUPS = {
    base[0] + offset: (role, offset, tuple(address + offset for address in base))
    for role, base in (("leader", TARGET_IDS), ("follower", FEEDBACK_IDS))
    for offset in OFFSETS
}


def load_profiles():
    path = WORK / "profiles.json"
    if not path.is_file():
        return {}
    profiles = {}
    for row in json.loads(path.read_text(encoding="utf-8")):
        row.pop("name", None)
        profile = Profile(**row)
        profiles[profile.joint_ids[0]] = profile
    return profiles


def save_profiles(profiles):
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "profiles.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps([asdict(p) for p in profiles.values()], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_aliases():
    path = WORK / "aliases.json"
    if not path.is_file():
        return {}
    aliases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(aliases, dict) or any(not isinstance(name, str) for name in aliases.values()):
        raise ValueError("机械臂别名格式错误")
    return {int(arm_id, 16): name for arm_id, name in aliases.items()}


def save_aliases(aliases):
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "aliases.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({hex_id(arm_id): name for arm_id, name in sorted(aliases.items())},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def scan_adapters():
    backend = libusb_package.get_libusb1_backend()
    if backend is None:
        raise RuntimeError("找不到 libusb 后端")
    devices = usb.core.find(find_all=True, custom_match=GsUsb.is_gs_usb_device, backend=backend)
    return [GsUsb(device) for device in devices]


def usb_port(adapter, index):
    usb = adapter.gs_usb
    numbers = ".".join(map(str, usb.port_numbers or ()))
    return f"{usb.bus}:{numbers}" if numbers else f"can{index}"


class CandleBus:
    def __init__(self, index, listening, *, device=None):
        if device is None:
            devices = scan_adapters()
            if not 0 <= index < len(devices):
                raise RuntimeError("找不到所选 USB-CAN。请检查 USB 插口，再搜索适配器。")
            device = devices[index]
        self.device = device
        self.frame = GsUsbFrame()
        self.closed = False
        started = False
        try:
            capability = self.device.device_capability
            self.features = capability.feature
            if listening and not self.features & GS_CAN_MODE_LISTEN_ONLY:
                raise RuntimeError("该 USB-CAN 不支持硬件监听")
            usb_device = self.device.gs_usb
            self.sample_point = 87.5
            if capability.fclk_can == 48_000_000 and (usb_device.idVendor, usb_device.idProduct) == (0x1D50, 0x606F):
                # 48 MHz / 3 / 16 = 1 Mbit/s. The adapter samples at 12 of 16 time quanta.
                self.device.set_timing(1, 10, 4, 1, 3)
                self.sample_point = 75.0
            elif not self.device.set_bitrate(CAN_BITRATE):
                raise RuntimeError("USB-CAN 无法使用 1 Mbit/s")
            started = True
            self.start_mode(listening)
        except Exception as error:
            if started:
                self.close()
            else:
                usb.util.dispose_resources(self.device.gs_usb)
            if isinstance(error, usb.core.USBError) and error.errno in (EACCES, EBUSY):
                raise RuntimeError(f"USB-CAN 无法打开（占用或访问受限，{error}）") from error
            raise

    def start_mode(self, listening):
        flags = GS_CAN_MODE_HW_TIMESTAMP | (GS_CAN_MODE_LISTEN_ONLY if listening else 0)
        self.device.start(flags)
        self.listening = bool(self.device.device_flags & GS_CAN_MODE_LISTEN_ONLY)
        if self.listening != listening:
            raise RuntimeError("USB-CAN 模式切换失败")
        self.timestamped = bool(self.device.device_flags & GS_CAN_MODE_HW_TIMESTAMP)

    def set_listening(self, listening):
        if self.closed:
            raise RuntimeError("USB-CAN 已关闭")
        if self.listening != listening:
            self.device.stop()
            self.start_mode(listening)

    def read(self):
        # The gs_usb helper suppresses unplug and I/O errors along with read timeouts.
        try:
            packet = self.device.gs_usb.read(0x81, self.frame.__sizeof__(self.timestamped), 8)
        except usb.core.USBTimeoutError:
            return None
        frame = self.frame
        GsUsbFrame.unpack_into(frame, packet, self.timestamped)
        kind = "rx"
        if frame.is_error_frame:
            kind = "error"
        elif frame.echo_id != GS_USB_NONE_ECHO_ID:
            kind = "echo"
        return (
            kind, frame.arbitration_id, bytes(frame.data[:frame.can_dlc]), frame.flags,
            frame.timestamp_us if self.timestamped else None, frame.is_extended_id, frame.is_remote_frame,
        )

    def send(self, address, payload):
        if self.closed or self.listening:
            raise RuntimeError("USB-CAN 禁止发送")
        self.device.send(GsUsbFrame(address, payload))

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.device.stop()
        finally:
            usb.util.dispose_resources(self.device.gs_usb)


class SessionLog:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = directory / f"piper_{stamp}.jsonl"
        self.file = self.path.open("x", encoding="utf-8", buffering=1)
        self.origin = monotonic()
        self.capture = None
        self.capture_until = 0.0
        self.capture_count = 0

    def event(self, kind, **fields):
        row = {"time": now_utc(), "elapsed_ms": self.elapsed(), "event": kind, **fields}
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def elapsed(self, at=None):
        return round(1000 * ((monotonic() if at is None else at) - self.origin), 3)

    def start_capture(self):
        if self.capture:
            raise RuntimeError("已有抓包正在运行")
        self.capture_count += 1
        path = self.path.with_name(f"{self.path.stem}_raw{self.capture_count}.tsv.gz")
        self.capture = gzip.open(path, "xt", encoding="utf-8")
        self.capture.write("elapsed_ms\tdongle_us\tdirection\tid\tflags\textended\trtr\tdata_hex\n")
        self.capture_until = monotonic() + 10
        self.event("capture_started", file=path.name, duration_s=10)
        return path.name

    def frame(self, at, direction, address, payload, flags=0, hardware_us=None, extended=False, rtr=False):
        if self.capture:
            tick = "" if hardware_us is None else str(hardware_us)
            self.capture.write(
                f"{self.elapsed(at)}\t{tick}\t{direction}\t{hex_id(address)}\t{flags}\t"
                f"{int(extended)}\t{int(rtr)}\t{payload.hex(' ')}\n"
            )

    def finish_capture(self, reason):
        if self.capture:
            self.capture.close()
            self.capture = None
            self.event("capture_finished", reason=reason)

    def close(self):
        self.finish_capture("disconnected")
        self.file.close()


@dataclass
class Motion:
    arm_id: int
    label: str
    start: list[float]
    target: list[float]
    started: float
    until: float
    next_step: float
    next_report: float
    reached_since: float | None = None
    direct_target: bool = False


class Session:
    """All bus access and log writes happen on this session's worker thread."""

    def __init__(self, index, profiles, bus_factory=CandleBus, log_dir=None):
        self.index = index
        self.control_id = None
        self.profiles = dict(profiles)
        self.bus_factory = bus_factory
        self.log_dir = WORK / "logs" if log_dir is None else log_dir
        self.actions = Queue()
        self.messages = Queue()
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.snapshot = None
        self.displayed_groups = ((), ())
        self.parser = C_PiperParserV3()
        self.bus = None
        self.log = None
        self.latest = {}
        self.limits = {}
        self.limits_requested = None
        self.enable_pending = None
        self.ids = Counter()
        self.errors = Counter()
        self.error_samples = Counter()
        self.samples = {}
        self.total_rx = 0
        self.total_errors = 0
        self.last_error = float("-inf")
        self.detected = set()
        self.seen_leaders = set()
        self.motion = None
        self.master_home_until = None
        self.master_home_id = None
        self.config_check = None

    def report_error(self, error, **details):
        self.messages.put(("error", str(error)))
        self.log.event("operation_error", message=str(error), **details)

    def run(self):
        try:
            self.log = SessionLog(self.log_dir)
            self.log.event("session_start", adapter_index=self.index, bitrate=CAN_BITRATE,
                           profiles=[asdict(p) for p in self.profiles.values()])
            self.bus = self.bus_factory(self.index, listening=True)
            self.log.event("adapter_open", features=self.bus.features, hardware_listen_only=True,
                           hardware_timestamp=self.bus.timestamped, sample_point_percent=self.bus.sample_point)
            self.log.start_capture()
            self.messages.put(("connected", None))
            next_summary = monotonic() + 1
            next_view = 0.0
            while not self.stop.is_set():
                self.run_actions()
                frame = self.bus.read()
                current_time = monotonic()
                if frame is not None:
                    self.receive(current_time, *frame)
                self.advance(current_time)
                if current_time >= next_summary:
                    self.summarize()
                    next_summary = current_time + 1
                if current_time >= next_view:
                    self.snapshot = self.view(current_time)
                    next_view = current_time + 0.20
        except Exception as error:
            self.messages.put(("fatal", str(error)))
            if self.log:
                self.log.event("connection_error", message=str(error))
        finally:
            try:
                if self.bus:
                    self.bus.close()
            finally:
                if self.log:
                    if self.motion:
                        self.finish_motion("cancelled", "连接关闭")
                    self.summarize()
                    self.log.event("session_end", received=self.total_rx, errors=self.total_errors)
                    self.log.close()
                self.messages.put(("closed", None))

    def run_actions(self):
        for _ in range(8):
            if self.stop.is_set():
                return
            try:
                name, arm_id, arg = self.actions.get_nowait()
            except Empty:
                return
            try:
                self.log.event("action", name=name, arm=hex_id(arm_id),
                               value=asdict(arg) if isinstance(arg, Profile) else arg)
                self.handle(name, arg, monotonic(), arm_id)
            except ConnectionError:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                self.report_error(error, action=name, arm=hex_id(arm_id))

    def receive(self, at, kind, address, payload, flags=0, hardware_us=None, extended=False, rtr=False):
        self.log.frame(at, kind, address, payload, flags, hardware_us, extended, rtr)
        if kind == "error":
            if at - self.last_error >= ERROR_BURST_GAP:
                self.log.event("can_error_started", error_id=hex_id(address),
                               error_data=payload.hex(" "), **self.display_fields())
            self.total_errors += 1
            self.last_error = at
            self.errors[hex_id(address)] += 1
            key = f"{hex_id(address)} {payload.hex(' ')}"
            if key in self.error_samples or len(self.error_samples) < 24:
                self.error_samples[key] += 1
            return
        if kind != "rx" or extended or rtr:
            return
        self.total_rx += 1
        self.ids[hex_id(address)] += 1
        self.latest[address] = (at, payload)
        key = hex_id(address)
        self.samples.setdefault(key, payload.hex(" "))
        if address == 0x473 and self.limits_requested is not None and len(payload) >= 5:
            motor, maximum, minimum = unpack(">Bhh", payload[:5])
            if 1 <= motor <= 6 and minimum < maximum:
                self.limits[motor] = (minimum / 10, maximum / 10)

    def summarize(self):
        self.log.event("bus_sample", rx=dict(self.ids), first_data=self.samples,
                       errors=dict(self.errors), error_examples=dict(self.error_samples),
                       **self.display_fields())
        self.ids.clear()
        self.errors.clear()
        self.error_samples.clear()
        self.samples = {}

    def display_fields(self):
        displayed_ids, online_ids = self.displayed_groups
        return {"displayed_ids": displayed_ids, "displayed_id_count": len(displayed_ids),
                "online_ids": online_ids, "online_id_count": len(online_ids)}

    def recent(self, address, at, size=1):
        received = self.latest.get(address)
        if received and at - received[0] <= FRESH and len(received[1]) >= size:
            return received[1]
        return None

    def angles(self, ids, at):
        fields = [self.recent(address, at, 8) for address in ids]
        if any(value is None for value in fields):
            return None
        times = [self.latest[address][0] for address in ids]
        if max(times) - min(times) > FRESH / 2:
            return None
        return [raw / 1000 for value in fields for raw in unpack(">ii", value[:8])]

    def view(self, at):
        active = self.active_groups(at)
        present = self.present_groups(at)
        for arm_id in present - self.detected:
            self.log.event("group_detected", id=hex_id(arm_id), ids=list(map(hex_id, GROUPS[arm_id][2])))
        for arm_id in self.detected - present:
            self.log.event("group_lost", id=hex_id(arm_id))
        self.detected = present
        self.seen_leaders.update(arm_id for arm_id in active if GROUPS[arm_id][0] == "leader")
        return {
            "rows": {arm_id: active.get(arm_id) for arm_id in sorted(present)},
            "present": present,
            "silent_leaders": self.seen_leaders - present,
            "control_id": self.control_id,
            "errors": self.total_errors,
            "busy": bool(self.motion or self.master_home_until or self.enable_pending or self.config_check
                         or self.limits_requested is not None),
            "limits_ready": len(self.limits) == 6 and self.limits_requested is None,
            "limits_pending": self.limits_requested is not None,
            "homed_leader": self.master_home_id,
            "enabled": [None if (status := self.recent(i, at, 6)) is None else bool(status[5] & 0x40)
                        for i in LOW_SPEED_IDS] if self.control_id is not None else [],
        }

    def present_groups(self, at):
        present = set()
        for arm_id, (role, offset, ids) in GROUPS.items():
            addresses = ((*ids, 0x151 + offset) if role == "leader"
                         else (base + offset for base in PERIODIC_FEEDBACK_IDS))
            if any(self.recent(address, at, 8) is not None for address in addresses):
                present.add(arm_id)
        return present

    def active_groups(self, at):
        return {arm_id: angles for arm_id, (_, _, ids) in GROUPS.items()
                if (angles := self.angles(ids, at)) is not None}

    def tx(self, address, payload):
        if self.control_id is None:
            raise RuntimeError("未选择控制目标")
        payload = bytes(payload)
        self.bus.send(address, payload)
        self.log.event("tx_dispatched", id=hex_id(address), data=payload.hex(" "))
        self.log.frame(monotonic(), "tx", address, payload)

    def encode(self, kind, field, value, offset=0):
        tx = can.Message(is_extended_id=False)
        message = PiperMessage(type_=kind, **{field: value})
        if not self.parser.EncodeMessage(message, tx):
            raise RuntimeError("SDK 无法编码这条指令")
        self.tx(tx.arbitration_id + offset, tx.data)

    def isolate(self, at, arm_id, healthy=True, allow_silent=False):
        if self.control_id != arm_id:
            raise RuntimeError("该 ID 未启用控制")
        present = self.present_groups(at)
        active = self.active_groups(at)
        if len(present) > 1:
            raise RuntimeError("多组 CAN ID")
        if arm_id not in active and (present or not allow_silent):
            raise RuntimeError("目标 ID 无反馈")
        if healthy and at - self.last_error < FRESH:
            raise RuntimeError("CAN 总线错误")

    def set_control_target(self, arm_id):
        try:
            self.bus.set_listening(arm_id is None)
        except (OSError, RuntimeError) as error:
            raise ConnectionError(f"USB-CAN 模式切换失败（{error}）") from error
        self.control_id = arm_id
        self.latest.clear()
        self.limits.clear()
        self.limits_requested = None
        self.last_error = float("-inf")
        self.log.event("control_target", id=None if arm_id is None else hex_id(arm_id),
                       hardware_listen_only=arm_id is None)

    def follower_state(self, profile, at, require_enable=False):
        if profile.role != "follower":
            raise RuntimeError("普通关节点动需要运动输出臂")
        if any(self.recent(address + offset, at) is not None
               for offset in OFFSETS for address in CONTROL_IDS):
            raise RuntimeError("收到外部控制指令，请断开其余主臂或控制器")
        current = self.angles(profile.joint_ids, at)
        status = self.recent(0x2A1 + profile.feedback, at, 8)
        if current is None or status is None:
            raise RuntimeError("没有新鲜的三组关节角度和整机状态，检查反馈偏移")
        if status[0] not in (0, 1) or status[1] != 0 or any(status[6:8]):
            raise RuntimeError(f"当前控制模式或错误状态不允许动作（{status.hex(' ')}）")
        if require_enable:
            motors = [self.recent(address, at, 6) for address in LOW_SPEED_IDS]
            if any(value is None or not value[5] & 0x40 for value in motors):
                raise RuntimeError("等待六个关节电机的实际使能反馈")
        return current

    def send_joint_target(self, profile, angles):
        for address, payload in joint_target_frames(angles, profile.control):
            self.tx(address, payload)

    def command_motors(self, value):
        for motor in range(1, 7):
            self.encode(ArmMsgType.PiperMsgMotorEnableDisableConfig, "arm_motor_enable",
                        ArmMsgMotorEnableDisableConfig(motor, value))

    def request_joint_limits(self, at):
        self.limits.clear()
        self.limits_requested = at
        for axis in range(1, 7):
            self.encode(ArmMsgType.PiperMsgSearchMotorMaxAngleSpdAccLimit,
                        "arm_search_motor_max_angle_spd_acc_limit",
                        ArmMsgSearchMotorMaxAngleSpdAccLimit(axis, 1))

    def handle(self, name, arg, at, arm_id):
        busy = (self.motion or self.master_home_until or self.enable_pending or self.config_check
                or self.limits_requested is not None)
        if name == "start_control":
            if self.control_id is not None:
                raise RuntimeError("已有控制目标")
            present = self.present_groups(at)
            if present - {arm_id}:
                raise RuntimeError("多组 CAN ID")
            if arm_id not in present:
                raise RuntimeError("目标 ID 无反馈")
            self.set_control_target(arm_id)
            return
        if name == "stop_control":
            if self.control_id != arm_id:
                raise RuntimeError("该 ID 未启用控制")
            if busy:
                raise RuntimeError("操作进行中")
            self.set_control_target(None)
            return
        self.isolate(at, arm_id, healthy=name not in ("emergency", "disable"),
                     allow_silent=name == "master_resume" and self.master_home_id == arm_id)
        if busy and name != "emergency":
            raise RuntimeError("操作进行中")
        role = GROUPS[arm_id][0]
        if name == "write_profile":
            self.encode(ArmMsgType.PiperMsgMasterSlaveModeConfig, "arm_ms_config",
                        ArmMsgMasterSlaveModeConfig(0xFA if arg.role == "leader" else 0xFC,
                                                    arg.feedback, arg.control, arg.linkage))
            self.profiles.pop(arm_id, None)
            self.profiles[arg.joint_ids[0]] = arg
            self.latest.clear()
            self.limits.clear()
            self.limits_requested = None
            self.master_home_id = None
            self.config_check = (arm_id, arg, at + 5)
            self.messages.put(("profiles", dict(self.profiles)))
            return
        if name in ("master_home", "master_resume"):
            if role != "leader":
                raise RuntimeError("仅限主臂")
            payload = b"\x01\x01\x01" if name == "master_home" else b"\x01\x00\x00"
            self.tx(0x191, payload.ljust(8, b"\x00"))
            if name == "master_home":
                self.master_home_id = arm_id
                self.master_home_until = at + 15
            else:
                self.master_home_id = None
            return
        if role != "follower":
            raise RuntimeError("仅限从臂")
        if name == "disable":
            self.command_motors(1)
            return
        profile = self.profiles.get(arm_id)
        if profile is None:
            raise RuntimeError("控制偏移未设置")
        if name == "read_limits":
            self.follower_state(profile, at, require_enable=True)
            self.request_joint_limits(at)
        elif name == "enable":
            self.follower_state(profile, at)
            if len(self.limits) == 6:
                self.enable(arm_id, at)
            else:
                self.request_joint_limits(at)
                self.enable_pending = arm_id
        elif name == "emergency":
            self.enable_pending = None
            if self.motion:
                self.finish_motion("cancelled", "操作者请求急停")
            self.encode(ArmMsgType.PiperMsgMotionCtrl_1, "arm_motion_ctrl_1", ArmMsgMotionCtrl_1(1, 0, 0),
                        profile.control)
        elif name in ("zero", "nudge", "probe_joint"):
            current = self.follower_state(profile, at, require_enable=True)
            if name in ("nudge", "probe_joint"):
                axis, delta = arg
                if name == "probe_joint" and (axis != 3 or not 0 < abs(delta) <= 10):
                    raise ValueError("上位机测试仅支持 J4 单轴、相对当前位置不超过 10°")
                if name == "nudge" and (not 0 <= axis < 6 or not -STEP_DEGREES <= delta <= STEP_DEGREES):
                    raise ValueError("点动仅支持单轴 ±0.5°")
                target = current.copy()
                target[axis] += delta
            else:
                target = [0.0] * 6
            self.check_limits(current)
            self.check_limits(target, position="目标位置")
            distance = max(abs(q - goal) for q, goal in zip(current, target))
            label = "回零" if name == "zero" else "J4 单轴上位机测试" if name == "probe_joint" else "点动"
            self.motion = Motion(arm_id, label, current, target, at, at + 10 + distance / 1.5, at, at,
                                 direct_target=name == "probe_joint")
            self.log.event("motion_started", name=label, arm=hex_id(arm_id), before=current, target=target)

    def enable(self, arm_id, at):
        self.isolate(at, arm_id)
        profile = self.profiles[arm_id]
        current = self.follower_state(profile, at)
        self.check_limits(current)
        self.send_joint_target(profile, current)
        self.command_motors(2)

    def check_limits(self, angles, *, position="当前位置"):
        if len(self.limits) != 6:
            raise RuntimeError("六轴限位未读齐")
        if len(angles) != 6:
            raise ValueError(f"{position}的六轴角度不完整")
        violations = [
            {"axis": axis, "actual": angle, "minimum": self.limits[axis][0], "maximum": self.limits[axis][1]}
            for axis, angle in enumerate(angles, 1)
            if not self.limits[axis][0] - 0.001 <= angle <= self.limits[axis][1] + 0.001
        ]
        if violations:
            self.log.event("joint_limit_violation", position=position, actual=angles,
                           violations=violations)
            details = "；".join(
                f"J{item['axis']}={item['actual']:.3f}°（允许 {item['minimum']:.1f}°～{item['maximum']:.1f}°）"
                for item in violations
            )
            raise ValueError(f"{position}超出限位：{details}")

    def advance(self, at):
        if self.log.capture and at >= self.log.capture_until:
            self.log.finish_capture("10s")
        if self.config_check:
            previous_id, profile, deadline = self.config_check
            new_id = profile.joint_ids[0]
            confirmed = self.present_groups(at) == {new_id} and self.angles(profile.joint_ids, at) is not None
            if confirmed or at >= deadline:
                self.log.event("configuration_observation", profile=asdict(profile),
                               expected_ids=list(map(hex_id, profile.joint_ids)), observed=confirmed)
                self.config_check = None
                if not confirmed:
                    self.report_error("新配置 ID 无反馈")
                else:
                    self.control_id = new_id
                    if previous_id != new_id:
                        self.seen_leaders.discard(previous_id)
                        self.log.event("control_target", id=hex_id(new_id), hardware_listen_only=False)
        if self.limits_requested is not None and (len(self.limits) == 6 or at - self.limits_requested > 2):
            self.log.event("joint_limits", ranges=self.limits)
            self.limits_requested = None
            arm_id, self.enable_pending = self.enable_pending, None
            if arm_id is not None:
                try:
                    self.enable(arm_id, at)
                except (OSError, ValueError, RuntimeError) as error:
                    self.report_error(error, action="enable", arm=hex_id(arm_id))
        if self.master_home_until and at >= self.master_home_until:
            self.master_home_until = None
            self.log.event("master_home_window_ended", arm=hex_id(self.master_home_id))
        motion = self.motion
        if not motion or at < motion.next_step:
            return
        try:
            self.isolate(at, motion.arm_id)
            profile = self.profiles[motion.arm_id]
            actual = self.follower_state(profile, at, require_enable=True)
            self.check_limits(actual)
            if motion.direct_target and any(abs(actual[i]-motion.start[i]) > 1 for i in (0, 1, 2, 4, 5)):
                self.finish_motion("aborted", "非 J4 轴反馈变化超过 1°，单轴测试已停止", actual)
                return
            if at >= motion.until:
                self.finish_motion("timeout", "未在时限内到位", actual)
                return
            if at >= motion.next_report:
                self.log.event("motion_feedback", arm=hex_id(motion.arm_id), actual=actual, target=motion.target)
                motion.next_report = at + 0.25
            if max(abs(q - goal) for q, goal in zip(actual, motion.target)) <= POSITION_TOLERANCE:
                if motion.reached_since is None:
                    motion.reached_since = at
                elif at - motion.reached_since >= 0.25:
                    self.finish_motion("reached", "反馈已到位（±0.18°）", actual)
                    return
            else:
                motion.reached_since = None
                if at - motion.started > 3 and max(abs(q - begin) for q, begin in zip(actual, motion.start)) < 0.12:
                    self.finish_motion("no_movement", "反馈未显示关节移动", actual)
                    return
            commanded = (motion.target.copy() if motion.direct_target else
                         [q + max(-STEP_DEGREES, min(STEP_DEGREES, goal - q))
                          for q, goal in zip(actual, motion.target)])
            self.send_joint_target(profile, commanded)
            motion.next_step = at + STEP_PERIOD
        except (OSError, ValueError, RuntimeError) as error:
            self.finish_motion("aborted", str(error))

    def finish_motion(self, result, reason, actual=None):
        motion, self.motion = self.motion, None
        self.log.event("motion_result", outcome=result, reason=reason, arm=hex_id(motion.arm_id),
                       target=motion.target, actual=actual)
        if result not in ("reached", "cancelled"):
            self.report_error(reason, action=motion.label)
        self.messages.put(("motion_result", (result, reason)))
