"""Read-only PiPER and RealSense capture for the desktop collector."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time

import numpy as np

from .can_input import can_frames
from .env.cameras import CameraConfig, RealSenseCamera, load_realsense
from .sync_episode import EpisodeStore, EpisodeWriter
from .sync_monitor import (
    ARM_NAMES, CAMERA_NAMES, JOINT_IDS, TARGET_IDS, CameraMatcher, Frame, GripperSample,
    JointAssembler, JointSample, arm_view, camera_time, camera_view, chart_row,
)


EPISODE_ROOT = Path(__file__).resolve().parents[2] / "data"


def resolve_episode_root(cli_root: str | Path | None = None) -> Path:
    """按 CLI > PIPER_EPISODE_ROOT > 默认目录 解析录制存储根目录。"""
    raw = cli_root or os.environ.get("PIPER_EPISODE_ROOT")
    if raw:
        return Path(raw).expanduser().resolve(strict=False)
    return EPISODE_ROOT


@dataclass(frozen=True)
class CaptureSettings:
    mock: bool = False
    width: int = 640
    height: int = 480
    fps: int = 30
    max_skew_ms: float = 35
    max_joint_span_ms: float = 15
    max_gripper_age_ms: float = 35
    wait_ms: float = 120


@dataclass
class SourceStatus:
    label: str = "等待数据"
    error: str | None = None
    seen: float | None = None
    times: deque[float] = field(default_factory=lambda: deque(maxlen=800))
    grip_times: deque[float] = field(default_factory=lambda: deque(maxlen=800))
    incomplete: int = 0
    target_seen: float | None = None
    target_times: deque[float] = field(default_factory=lambda: deque(maxlen=800))
    target_grip_times: deque[float] = field(default_factory=lambda: deque(maxlen=800))
    target_incomplete: int = 0
    has_target_joint: bool = False
    has_target_gripper: bool = False

    def payload(self, now: float) -> dict:
        def rate(times: deque[float]) -> float:
            recent = [t for t in times if now - t <= 1.5]
            if len(recent) < 2 or recent[-1] <= recent[0]:
                return 0.0
            return round((len(recent) - 1) / (recent[-1] - recent[0]), 1)

        return {
            "label": self.label,
            "error": self.error,
            "age_ms": None if self.seen is None else round((now - self.seen) * 1000),
            "rate": rate(self.times),
            "gripper_rate": rate(self.grip_times),
            "incomplete": self.incomplete,
            "target_age_ms": None if self.target_seen is None else round((now - self.target_seen) * 1000),
            "target_rate": rate(self.target_times),
            "target_gripper_rate": rate(self.target_grip_times),
            "target_incomplete": self.target_incomplete,
            "target_ready": bool(self.has_target_joint and self.has_target_gripper),
        }


class Monitor:
    def __init__(self, args: CaptureSettings, cameras: tuple[str, ...], arms: tuple[str, ...],
                 store: EpisodeStore, *, required_targets: tuple[str, ...] = (),
                 require_all_sources: bool = False, hold_targets: bool = False):
        self.required_targets = tuple(required_targets)
        self.require_all_sources = bool(require_all_sources)
        self.hold_targets = bool(hold_targets)
        self.matcher = CameraMatcher(tuple(cameras), tuple(arms), max_skew=args.max_skew_ms / 1000,
                                     max_gripper_skew=args.max_gripper_age_ms / 1000, wait=args.wait_ms / 1000,
                                     required_targets=self.required_targets, hold_targets=self.hold_targets)
        self.layout = {
            "cameras": list(cameras),
            "arms": list(arms),
            "mock": args.mock,
            "required_targets": list(self.required_targets),
            "hold_targets": self.hold_targets,
        }
        self.config = {"max_skew_ms": args.max_skew_ms, "max_gripper_skew_ms": args.max_gripper_age_ms,
                       "wait_ms": args.wait_ms, "width": args.width, "height": args.height, "fps": args.fps}
        self.store = store
        self.writer: EpisodeWriter | None = None
        self.record_from = -1
        self.lock = threading.Lock()
        self.status = {name: SourceStatus() for name in (*cameras, *arms)}
        self.latest_frames: dict[str, Frame] = {}
        self.history: deque[dict] = deque(maxlen=400)
        self.received = 0
        self.paired = 0
        self.missed = 0

    def set_status(self, source: str, label: str, error: str | None = None) -> None:
        with self.lock:
            self.status[source].label = label
            self.status[source].error = error

    def has_recent_feedback(self, arm, max_age):
        with self.lock:
            status = self.status[arm]
            cutoff = time.monotonic() - max_age
            return not status.error and all(times and times[-1] >= cutoff
                                            for times in (status.times, status.grip_times))

    def reset_can(self):
        # A held leader target from before homing must not enter the next episode.
        with self.lock:
            for arm in self.layout["arms"]:
                self.status[arm] = SourceStatus()
                for buffers in (self.matcher.joints, self.matcher.grippers,
                                self.matcher.target_joints, self.matcher.target_grippers):
                    buffers[arm].samples.clear()
                    buffers[arm].latest_time = float("-inf")

    def add_frame(self, name: str, frame: Frame) -> None:
        now = time.monotonic()
        with self.lock:
            self.status[name].seen = now
            self.status[name].times.append(now)
            self.latest_frames[name] = frame
            self.matcher.push_frame(name, frame, now)
            if name == "front":
                self.received += 1
            self.resolve(now)

    def add_can(self, arm: str, sample: JointSample | GripperSample | None, skipped: int = 0,
                *, leader: bool = False) -> None:
        now = time.monotonic()
        with self.lock:
            status = self.status[arm]
            if leader:
                status.target_seen = now
                status.target_incomplete += skipped
            else:
                status.seen = now
                status.incomplete += skipped
            if isinstance(sample, JointSample):
                if leader:
                    status.has_target_joint = True
                (status.target_times if leader else status.times).append(now)
                self.matcher.push_joint(arm, sample, leader=leader)
            elif isinstance(sample, GripperSample):
                if leader:
                    status.has_target_gripper = True
                (status.target_grip_times if leader else status.grip_times).append(now)
                self.matcher.push_gripper(arm, sample, leader=leader)
            else:
                return
            self.update_live_history(time.time())
            self.resolve(now)

    def resolve(self, now: float, *, flush: bool = False) -> None:
        for match in self.matcher.resolve(now, flush=flush):
            self.paired += int(match.paired)
            self.missed += int(not match.paired)
            if self.writer is not None and match.anchor.number > self.record_from:
                self.writer.submit(match)

    def update_live_history(self, wall: float) -> None:
        if self.history:
            elapsed = wall - self.history[-1]["time"]
            if elapsed < -.5:
                self.history.clear()
            elif elapsed < .025:
                return

        def latest(buffer, max_age):
            if buffer.samples:
                sample = buffer.samples[-1]
                if max_age is None or -.1 <= wall - sample.timestamp <= max_age:
                    return sample
            return None

        target_age = None if self.hold_targets else .1
        self.history.append(chart_row({
            "time": wall,
            "arms": {arm: arm_view(latest(self.matcher.joints[arm], .2), latest(self.matcher.grippers[arm], .2))
                     for arm in self.layout["arms"]},
            "targets": {arm: arm_view(latest(self.matcher.target_joints[arm], target_age),
                                     latest(self.matcher.target_grippers[arm], target_age))
                        for arm in self.layout["arms"]},
        }))

    def front_is_live(self, now: float) -> bool:
        status = self.status.get("front")
        return status is not None and status.seen is not None and now - status.seen < .8

    def readiness_issues(self, now: float) -> list[str]:
        issues: list[str] = []
        if not self.front_is_live(now):
            issues.append("前视相机没有画面")
        if not self.require_all_sources:
            return issues
        for cam in CAMERA_NAMES:
            st = self.status.get(cam)
            if st is None or st.seen is None or now - st.seen >= 0.8:
                issues.append(f"相机 {cam} 未在线")
        for arm in ARM_NAMES:
            st = self.status.get(arm)
            if st is None or st.seen is None or now - st.seen >= 0.8:
                issues.append(f"从臂 {arm} 无反馈")
            else:
                p = st.payload(now)
                if p["rate"] <= 0 or p["gripper_rate"] <= 0:
                    issues.append(f"从臂 {arm} 关节或夹爪反馈频率为 0")
        for arm in self.required_targets:
            st = self.status.get(arm)
            if st is None:
                issues.append(f"主臂目标 {arm} 未配置")
            elif self.hold_targets:
                # 零阶保持模式：只要连接后收到过该侧主臂的关节+夹爪目标即可，静止停发时自动保持最后目标
                if not (st.has_target_joint and st.has_target_gripper):
                    issues.append(f"主臂目标 {arm} 尚未激活（请轻晃一下该侧主臂和夹爪）")
            else:
                if st.target_seen is None or now - st.target_seen >= 0.8:
                    issues.append(f"主臂目标 {arm} 未在线")
                else:
                    p = st.payload(now)
                    if p["target_rate"] <= 0 or p["target_gripper_rate"] <= 0:
                        issues.append(f"主臂目标 {arm} 关节或夹爪指令频率为 0")
        return issues

    def start_episode(self) -> dict:
        with self.lock:
            if self.writer is not None and not self.writer.done.is_set():
                raise RuntimeError("当前已有 episode 正在录制或保存")
            issues = self.readiness_issues(time.monotonic())
            if issues:
                raise RuntimeError("；".join(issues))
            self.record_from = self.matcher.last_front_number
            meta = {**self.layout, **self.config,
                    "sources": {name: status.label for name, status in self.status.items()}}
            self.writer = self.store.start(meta)
            return self.writer.status()

    def stop_episode(self) -> dict:
        with self.lock:
            if self.writer is None:
                raise RuntimeError("当前没有或尚未开始录制")
            writer = self.writer
            if not writer.finalize.is_set():
                self.resolve(time.monotonic(), flush=True)
                writer.stop()
        return writer.status()

    def discard_episode(self) -> dict:
        with self.lock:
            if self.writer is None:
                raise RuntimeError("当前没有或尚未开始录制")
            self.writer.discard()
            return self.writer.status()

    def snapshot(self) -> dict:
        with self.lock:
            now, wall = time.monotonic(), time.time()
            self.resolve(now)
            self.update_live_history(wall)
            images = {}
            for name in self.layout["cameras"]:
                seen = self.status[name].seen
                images[name] = self.latest_frames.get(name) if seen is not None and now - seen < .8 else None
            sample = {"time": wall,
                      "cameras": {name: camera_view(frame) if frame else None for name, frame in images.items()}}
            issues = self.readiness_issues(now)
            payload = {
                "layout": self.layout, "sample": sample,
                "history": [row for row in self.history if wall - 6 <= row["time"] <= wall],
                "record_ready": not issues,
                "readiness_issues": issues,
                "counts": {"received": self.received, "paired": self.paired, "missed": self.missed,
                           "pending": len(self.matcher.pending)},
                "sources": {name: status.payload(now) for name, status in self.status.items()},
                "recording": self.writer.status() if self.writer else None,
            }
        for name, frame in images.items():
            if frame is not None:
                sample["cameras"][name]["jpeg"] = frame.jpeg
        return payload


def encode_frame(cv2, image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed")
    return encoded.tobytes()


def _camera_capture_loop(name, serial, args, monitor, stop):
    import cv2

    sequence = 0
    while not stop.is_set():
        camera = None
        try:
            if serial not in _camera_devices():
                raise RuntimeError(f"未找到相机 {serial}，请检查连接或重新选择相机序列号")
            # 桌面采集器每路相机已是独立子进程且直接消费 camera.pipeline，必须关闭内部读帧线程避免双线程抢帧导致帧率腰斩
            camera = RealSenseCamera(
                CameraConfig(name, "realsense", serial, args.width, args.height, args.fps),
                threaded=False,
            )
            camera.connect()
            monitor.set_status(name, f"RealSense · {serial}")
            prev_number = None
            while not stop.is_set():
                ready, frames = camera.pipeline.try_wait_for_frames(1000)
                arrival = time.time()
                if not ready:
                    raise RuntimeError("一秒内没有收到相机图像")
                color = frames.get_color_frame()
                if not color:
                    continue
                device_number = color.get_frame_number()
                if device_number == prev_number:
                    continue
                prev_number = device_number
                domain = str(color.get_frame_timestamp_domain()).rsplit(".", 1)[-1]
                stamp, clock = camera_time(color.get_timestamp(), domain, arrival)
                sequence += 1
                jpg = encode_frame(cv2, np.asanyarray(color.get_data()))
                monitor.add_frame(name, Frame(stamp, sequence, jpg, clock, device_number))
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            monitor.set_status(name, "等待相机", str(exc))
        finally:
            if camera is not None:
                camera.close()
        stop.wait(1.0)


class _CameraMessages:
    """Only immutable JPEG frames and status cross the process boundary."""

    def __init__(self, messages):
        self.messages = messages

    def set_status(self, name, label, error=None):
        self._send(("status", label, error))

    def add_frame(self, name, frame):
        self._send(("frame", frame))

    def _send(self, message):
        try:
            self.messages.put_nowait(message)
        except Full:
            # A bounded queue prevents an unresponsive preview consuming RAM.
            pass


def _camera_process(name, serial, args, messages, stop):
    # Never let a queue feeder hold a child alive during shutdown.
    messages.cancel_join_thread()
    _camera_capture_loop(name, serial, args, _CameraMessages(messages), stop)


def _stop_camera_process(process, stop):
    stop.set()
    if process.pid is not None:
        process.join(1)
        if process.is_alive():
            process.terminate()
            process.join(1)
        if process.is_alive():
            process.kill()
            process.join(1)
    process.close()


def camera_worker(name: str, serial: str, args: CaptureSettings, monitor: Monitor, stop: threading.Event,
                  *, timeout: float = 15, process_target=None) -> None:
    # Some RealSense native calls retain the GIL. A thread cannot protect Tk
    # from a stalled driver; spawn also keeps native handles out of the UI.
    context = mp.get_context("spawn")
    sequence = 0
    while not stop.is_set():
        messages = context.Queue(maxsize=8)
        child_stop = context.Event()
        process = context.Process(target=process_target or _camera_process,
                                  args=(name, serial, args, messages, child_stop), daemon=True)
        monitor.set_status(name, f"连接相机 · {serial}")
        try:
            process.start()
            last_message = time.monotonic()
            while not stop.is_set():
                try:
                    message = messages.get(timeout=.1)
                except Empty:
                    if not process.is_alive():
                        raise RuntimeError(f"相机进程已退出（{process.exitcode}）")
                    if time.monotonic() - last_message > timeout:
                        raise RuntimeError(f"相机 {serial} 响应超时，正在重新连接")
                    continue
                last_message = time.monotonic()
                if message[0] == "status":
                    monitor.set_status(name, *message[1:])
                elif message[0] == "frame":
                    # Recording IDs must remain unique even after a child restarts.
                    sequence += 1
                    monitor.add_frame(name, replace(message[1], number=sequence))
        except (OSError, RuntimeError, ValueError) as exc:
            monitor.set_status(name, "等待相机", str(exc))
        finally:
            _stop_camera_process(process, child_stop)
            messages.close()
        stop.wait(1)


def can_worker(port: str, arms: dict[str, tuple[int, int | None]], args: CaptureSettings,
               monitor: Monitor, stop: threading.Event) -> None:
    def connected(label):
        for arm, (feedback, target) in arms.items():
            follower = f"0x{JOINT_IDS[0] + feedback:X}"
            target_label = f"0x{TARGET_IDS[0] + target:X} → " if target is not None else ""
            monitor.set_status(arm, f"{label} · {target_label}{follower}")

    while not stop.is_set():
        dispatch = {}
        for arm, (feedback, target) in arms.items():
            for leader, offset in ((False, feedback), (True, target)):
                if offset is None:
                    continue
                assembler = JointAssembler(args.max_joint_span_ms / 1000, offset, leader=leader)
                for address in (*assembler.joint_ids, assembler.gripper_id):
                    dispatch[address + offset] = (arm, assembler)
        try:
            with can_frames(port, stop, connected) as frames:
                for address, payload, timestamp in frames:
                    if address not in dispatch:
                        continue
                    arm, assembler = dispatch[address]
                    previous = assembler.skipped
                    sample = assembler.feed(address, payload, timestamp)
                    monitor.add_can(arm, sample, assembler.skipped - previous, leader=assembler.leader)
        except (OSError, RuntimeError, ValueError) as exc:
            for arm in arms:
                monitor.set_status(arm, f"USB-CAN {port} · 等待连接", str(exc))
            stop.wait(1.0)


def mock_camera_worker(name: str, args: CaptureSettings, monitor: Monitor, stop: threading.Event) -> None:
    import cv2

    monitor.set_status(name, "模拟相机")
    sequence = 0
    view = CAMERA_NAMES.index(name)
    while not stop.is_set():
        start = time.monotonic()
        t = time.time()
        displacement = math.sin(t * 2.6 + view * .65)
        image = np.full((args.height, args.width, 3), (48 + view * 14, 39 + view * 5, 31), np.uint8)
        x = int(args.width * (0.5 + 0.25 * displacement))
        cv2.circle(image, (x, args.height // 2), min(args.width, args.height) // 10, (100, 211, 232), -1)
        cv2.putText(image, f"MOCK / {name.upper()}", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, .78, (222, 234, 244), 2)
        sequence += 1
        monitor.add_frame(name, Frame(t, sequence,
                                      encode_frame(cv2, image), "mock", sequence))
        stop.wait(max(0.0, 1 / args.fps - (time.monotonic() - start)))


def mock_can_worker(arm: str, monitor: Monitor, stop: threading.Event) -> None:
    monitor.set_status(arm, "模拟关节")
    phase = .9 * ARM_NAMES.index(arm)
    count = 0
    while not stop.is_set():
        t = time.time()
        for leader, delay in ((True, 0), (False, .06)):
            motion_phase = (t - delay) * 2.6 + phase
            axes = tuple((20 - index * 2) * math.sin(motion_phase + index * .38) for index in range(6))
            monitor.add_can(arm, JointSample(t, axes, .001), leader=leader)
            if count % 4 == 0:
                monitor.add_can(arm, GripperSample(t, 30 + 12 * math.sin(motion_phase + 2.3)), leader=leader)
        count += 1
        stop.wait(.005)


def _camera_devices():
    rs = load_realsense()
    return {device.get_info(rs.camera_info.serial_number): device.get_info(rs.camera_info.name)
            for device in rs.context().query_devices()}


def _camera_probe(messages):
    try:
        messages.put((True, _camera_devices()))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        messages.put((False, str(exc)))


def camera_devices(*, timeout=10):
    """Enumeration must not load a potentially blocking SDK into the UI either."""
    context = mp.get_context("spawn")
    messages, stop = context.Queue(maxsize=1), context.Event()
    process = context.Process(target=_camera_probe, args=(messages,), daemon=True)
    try:
        process.start()
        try:
            ok, result = messages.get(timeout=timeout)
        except Empty:
            raise RuntimeError("搜索相机超时，请检查 USB 连接") from None
        if not ok:
            raise RuntimeError(result)
        return result
    finally:
        _stop_camera_process(process, stop)
        messages.close()


class CaptureSession:
    def __init__(self, store: EpisodeStore, cameras: dict[str, str], arms: dict[str, tuple[str, int, int | None]],
                 *, mock: bool = False, require_targets: bool = False, require_all_sources: bool = False,
                 can_worker_target=None):
        self.args = args = CaptureSettings(mock=mock)
        self.arms = arms
        self.can_stop = threading.Event()
        self.can_threads = []
        require_all_sources = require_all_sources or require_targets
        self.stop = threading.Event()
        self.home_requests = {} if mock else {port: Queue() for port, _, _ in arms.values()}
        workers = []
        if mock:
            req_targets = ARM_NAMES if require_targets else ()
            self.monitor = Monitor(
                args, CAMERA_NAMES, ARM_NAMES, store,
                required_targets=req_targets, require_all_sources=require_all_sources,
                hold_targets=True,
            )
            workers.extend((mock_camera_worker, (name, args)) for name in CAMERA_NAMES)
            workers.extend((mock_can_worker, (name,)) for name in ARM_NAMES)
        else:
            configured_targets = tuple(name for name, (_, _, target) in arms.items() if target is not None)
            # 正式模式强制要求左右双臂目标，绝不因漏选配置而回退为空集合；启用 hold_targets 适配主臂静止停发特性
            req_targets = ARM_NAMES if require_targets else configured_targets
            self.monitor = Monitor(
                args, tuple(cameras), tuple(arms), store,
                required_targets=req_targets, require_all_sources=require_all_sources,
                hold_targets=True,
            )
            self.monitor.layout["can_ids"] = {
                name: ([TARGET_IDS[0] + target] if target is not None else []) + [JOINT_IDS[0] + feedback]
                for name, (_, feedback, target) in arms.items()
            }
            workers.extend((camera_worker, (name, serial, args)) for name, serial in cameras.items())
        self.threads = [threading.Thread(target=target, args=(*values, self.monitor, self.stop), daemon=True)
                        for target, values in workers]
        for thread in self.threads:
            thread.start()
        if not mock:
            self.start_can(arms, can_worker_target)

    @property
    def can_stopped(self):
        return not any(thread.is_alive() for thread in self.can_threads)

    def start_can(self, arms, can_worker_target=None):
        """Switch CAN readers without restarting the camera processes."""
        if self.stop.is_set() or not self.can_stopped:
            raise RuntimeError("USB-CAN 尚未释放或采集已关闭")
        if self.can_threads:
            self.monitor.reset_can()
        self.can_threads = []
        self.can_stop.clear()
        channels = {}
        for name, (port, feedback, target) in arms.items():
            channels.setdefault(port, {})[name] = (feedback, target)
        for port, bindings in channels.items():
            values = (port, bindings)
            if can_worker_target is not None:
                values += (self.home_requests[port],)
            thread = threading.Thread(target=can_worker_target or can_worker,
                                      args=(*values, self.args, self.monitor, self.can_stop), daemon=True)
            self.can_threads.append(thread)
            thread.start()

    def disconnect(self):
        self.stop.set()
        self.can_stop.set()
        if self.monitor.writer is not None:
            self.monitor.stop_episode()

    @property
    def stopped(self):
        writer = self.monitor.writer
        return (self.stop.is_set() and self.can_stopped and not any(thread.is_alive() for thread in self.threads)
                and (writer is None or writer.done.is_set()))
