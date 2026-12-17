"""Listen via the same Windows USB-CAN transport used by the PiPER debugger."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from time import monotonic, time

from ui.piper_debug_core import CandleBus, GROUPS, scan_adapters, usb_port


def receive(bus):
    frame = bus.read()
    if frame is None:
        return None
    kind, address, payload, _, _, extended, remote = frame
    if kind == "error":
        return kind, address, payload
    if kind == "rx" and not (extended or remote):
        return kind, address, payload
    return None


def adapter_on_port(port):
    entry = next(((index, adapter) for index, adapter in enumerate(scan_adapters())
                  if usb_port(adapter, index) == port), None)
    if entry is None:
        raise RuntimeError(f"USB-CAN · {port} 已断开")
    return entry


def can_frames(port, stop, connected, *, interrupt=None):
    index, adapter = adapter_on_port(port)
    with closing(CandleBus(index, listening=True, device=adapter)) as bus:
        connected(f"USB-CAN {index}")
        while not stop.is_set() and (interrupt is None or not interrupt()):
            frame = receive(bus)
            if frame is not None and frame[0] == "rx":
                _, address, payload = frame
                yield address, payload, time()


@dataclass(frozen=True)
class ArmChannel:
    adapter: int | None
    port: str
    arm_id: int
    offset: int

    @property
    def key(self):
        return f"{self.port}:{self.arm_id:X}"


def discover_arms(exclude_ports=()):
    devices = [(index, adapter) for index, adapter in enumerate(scan_adapters())
               if usb_port(adapter, index) not in exclude_ports]

    def listen(item):
        index, adapter = item
        seen = set()
        errors = 0
        try:
            with closing(CandleBus(index, listening=True, device=adapter)) as bus:
                port = usb_port(adapter, index)
                deadline = monotonic() + 1
                while monotonic() < deadline:
                    frame = receive(bus)
                    if frame is not None:
                        kind, address, _ = frame
                        if kind == "rx":
                            seen.add(address)
                        else:
                            errors += 1
        except (RuntimeError, OSError) as exc:
            return [], f"USB-CAN {index}: {exc}"
        groups = [ArmChannel(index, port, first, offset) for first, (role, offset, ids) in GROUPS.items()
                  if role == "follower" and seen.issuperset(ids)]
        error = f"USB-CAN {index}: {errors} 个错误帧" if errors else None
        if not groups and not error:
            error = f"USB-CAN {port} 未收到完整的从臂关节反馈"
        return groups, error

    with ThreadPoolExecutor() as pool:
        result = list(pool.map(listen, devices))
    return [arm for arms, _ in result for arm in arms], [error for _, error in result if error]
