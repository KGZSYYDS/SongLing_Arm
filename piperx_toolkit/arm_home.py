"""One-shot follower homing through the debugger's guarded CAN session."""

from dataclasses import dataclass, field
from functools import partial
from queue import Empty
from threading import Event
from time import monotonic

from .runtime.windows_candle import CandleBus, Profile, Session
from .windows_can import adapter_on_port


@dataclass
class HomeRequest:
    side: str
    profile: Profile
    cancel: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    status: str = "检查从臂"
    error: str | None = None


class HomeCancelled(Exception):
    pass


def home_follower(port, request, stop):
    session = None
    result = None
    arm_id = request.profile.joint_ids[0]

    def check_cancel():
        if request.cancel.is_set() or stop.is_set():
            raise HomeCancelled

    def wait_for(ready, timeout, message):
        nonlocal result
        deadline = None if timeout is None else monotonic() + timeout
        while True:
            check_cancel()
            try:
                while True:
                    kind, value = session.messages.get_nowait()
                    if kind in ("error", "fatal"):
                        raise RuntimeError(value)
                    if kind == "motion_result":
                        result = value
                    if kind == "closed":
                        raise RuntimeError("USB-CAN 连接已关闭")
            except Empty:
                pass
            if ready(session.snapshot or {}):
                return
            if not session.thread.is_alive():
                raise RuntimeError("USB-CAN 连接已关闭")
            if deadline is not None and monotonic() >= deadline:
                raise RuntimeError(message)
            request.cancel.wait(.02)

    def isolated(view):
        if view.get("present", set()) - {arm_id}:
            raise RuntimeError("请断开同一 CAN 总线上的其他机械臂或控制器")
        return view.get("rows", {}).get(arm_id) is not None

    def enabled(view):
        if view.get("control_id") != arm_id or not isolated(view):
            return False
        motors = view.get("enabled", [])
        if False in motors:
            raise RuntimeError("从臂未使能")
        return len(motors) == 6 and all(motors)

    def command(name):
        check_cancel()
        session.actions.put((name, arm_id, None))

    try:
        check_cancel()
        index, adapter = adapter_on_port(port)
        session = Session(index, {arm_id: request.profile}, bus_factory=partial(CandleBus, device=adapter))
        session.thread.start()
        wait_for(isolated, 3, "未收到目标从臂的六轴反馈")
        command("start_control")
        wait_for(enabled, 3, "未收到六轴使能反馈")
        command("read_limits")
        wait_for(lambda view: view.get("limits_ready"), 3, "六轴限位未读齐")
        request.status = "回零中"
        command("zero")
        wait_for(lambda _view: result is not None, None, "")
        if result[0] != "reached":
            raise RuntimeError(result[1])
        request.status = "回零完成"
    except HomeCancelled:
        request.status = "回零已停止"
    except (OSError, RuntimeError, ValueError) as error:
        request.error = str(error)
        if "超出限位" in request.error:
            request.status = "回零失败：限位"
        elif "CAN 总线错误" in request.error:
            request.status = "回零失败：CAN"
        else:
            request.status = "回零失败"
    finally:
        if session is not None and session.thread.ident is not None:
            session.stop.set()
            session.thread.join()
        request.done.set()
