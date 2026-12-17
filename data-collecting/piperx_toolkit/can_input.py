"""Read-only CAN capture via Windows USB-CAN or Linux SocketCAN."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event
from time import monotonic

import can

from .sync_monitor import JOINT_IDS, OFFSETS

if sys.platform == "win32":
    from . import windows_can
else:
    windows_can = None


@dataclass(frozen=True)
class ArmChannel:
    port: str
    arm_id: int
    interface: str | None = None

    @property
    def key(self):
        return f"{self.port}:{self.arm_id:X}"


def socketcan_ports(net_root=Path("/sys/class/net")):
    if windows_can is not None:
        return {}
    channels = []
    for path in sorted(net_root.iterdir()):
        try:
            if (path / "type").read_text().strip() != "280":  # ARPHRD_CAN
                continue
        except OSError:
            continue
        try:
            serial = ((path / "device").resolve().parent / "serial").read_text().strip()
        except OSError:
            serial = ""
        channels.append((path.name, serial))
    serials = Counter(serial for _, serial in channels if serial)
    return {f"usb-{serial}" if serials[serial] == 1 else channel: channel
            for channel, serial in channels}


@contextmanager
def can_frames(port, stop, connected, *, interrupt=None):
    if windows_can is not None:
        with closing(windows_can.can_frames(port, stop, connected, interrupt=interrupt)) as frames:
            yield frames
        return

    ports = socketcan_ports()
    channel = ports.get(port, port)
    if channel not in ports.values():
        raise RuntimeError(f"SocketCAN · {port} 已断开")
    device = Path("/sys/class/net") / channel / "ifindex"
    try:
        index = device.read_text().strip() if device.is_file() else None
    except OSError:
        raise RuntimeError(f"SocketCAN · {channel} 已断开") from None

    def receive(bus):
        while not stop.is_set() and (interrupt is None or not interrupt()):
            message = bus.recv(timeout=0.1)
            if message is None:
                if index is not None:
                    try:
                        current_index = device.read_text().strip()
                    except OSError:
                        raise RuntimeError(f"SocketCAN · {channel} 已断开") from None
                    if current_index != index:
                        raise RuntimeError(f"SocketCAN · {channel} 已重新枚举")
            elif (message.is_rx and not message.is_error_frame
                  and not message.is_remote_frame and not message.is_extended_id):
                yield message.arbitration_id, bytes(message.data), message.timestamp

    try:
        with can.Bus(interface="socketcan", channel=channel, receive_own_messages=False) as bus:
            connected(f"SocketCAN {channel}")
            yield receive(bus)
    except can.CanError as error:
        raise RuntimeError(f"{channel}：{error}") from error


def discover_arms(exclude_ports=()):
    if windows_can is not None:
        arms, errors = windows_can.discover_arms(exclude_ports=exclude_ports)
        return [ArmChannel(arm.port, arm.arm_id) for arm in arms], errors

    items = [(port, channel) for port, channel in socketcan_ports().items()
             if port not in exclude_ports and channel not in exclude_ports]
    stop = Event()

    def listen(item):
        port, channel = item
        deadline = monotonic() + 1
        seen = set()
        try:
            with can_frames(port, stop, lambda _label: None,
                            interrupt=lambda: monotonic() >= deadline) as frames:
                for address, _, _ in frames:
                    seen.add(address)
        except (OSError, RuntimeError) as error:
            return [], str(error)
        arms = [ArmChannel(port, JOINT_IDS[0] + offset, channel) for offset in OFFSETS
                if seen.issuperset(address + offset for address in JOINT_IDS)]
        return arms, None if arms else f"{channel}：未收到完整的从臂关节反馈"

    with ThreadPoolExecutor() as pool:
        results = list(pool.map(listen, items))
    return [arm for arms, _ in results for arm in arms], [error for _, error in results if error]
