"""Absolute VLA action output over the collector's Windows CAN transport.

Stopping/closing only stops transmission. It never sends disable, reset,
drag-teach, or a replacement position command during shutdown.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
from pathlib import Path
from queue import Queue, Empty
from struct import pack, unpack
import logging
import threading
import time

import numpy as np
import can
from piper_sdk.piper_msgs.msg_v3 import ArmMsgMotorEnableDisableConfig, ArmMsgType, PiperMessage
from piper_sdk.protocol.protocol_v3 import C_PiperParserV3
from ui.device_mapping import SIDES, hex_id
from ui.piper_debug_core import CandleBus, CONTROL_IDS, OFFSETS, joint_target_frames
from piperx_toolkit.windows_can import adapter_on_port
from piperx_toolkit.sync_monitor import JointAssembler, JOINT_IDS, TARGET_IDS
from .coherent_trajectory import CoherentTrajectory


ACTION_HORIZON = 50
ACTION_FPS = 30
MAX_INFERENCE_LATENCY = .60
LOG = logging.getLogger('piper.deployment')
CAN_OPEN_LOCK = threading.Lock()
CAN_WAIT_SECONDS = 5


def control_time():
    # Python 3.10 on Windows uses the coarse GetTickCount64 for monotonic().
    # QPC avoids quantizing a 33.3 ms control period into ~46.9 ms steps.
    return time.perf_counter()


class CANReceiver:
    """Drain the USB IN endpoint independently of blocking USB writes."""
    def __init__(self, bus, stop):
        self.bus, self.stop = bus, stop
        self.done = threading.Event()
        self.frames = Queue(maxsize=8192)
        self.error = None
        self.thread = threading.Thread(target=self.run, name='CAN-receive', daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def run(self):
        try:
            while not self.done.is_set() and not self.stop.is_set():
                frame = self.bus.read()
                if frame is not None:
                    self.frames.put_nowait((frame, control_time(), time.time()))
        except Exception as exc:
            self.error = exc

    def read(self):
        if self.error is not None:
            raise self.error
        try:
            return self.frames.get(timeout=.008)
        except Empty:
            return None, control_time(), time.time()

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=1)


def validate_controller_status(status, side):
    # Match the verified debugger: standby (0) can enter CAN control through
    # the MotionCtrl_2 frame sent together with each position target.
    if len(status) < 8 or status[0] not in (0, 1) or status[1] != 0 or any(status[6:8]):
        raise RuntimeError(f'{side}: controller status forbids motion: {status.hex(" ")}')


def external_control_ids(latest, now):
    return sorted({base+offset for offset in OFFSETS for base in CONTROL_IDS
                   if (item := latest.get(base+offset)) is not None
                   and 0 <= now-item[0] < .15 and len(item[1]) >= 8})


def motor_enable_frames():
    parser = C_PiperParserV3()
    frames = []
    for axis in range(1, 7):
        frame = can.Message(is_extended_id=False)
        message = PiperMessage(type_=ArmMsgType.PiperMsgMotorEnableDisableConfig,
                               arm_motor_enable=ArmMsgMotorEnableDisableConfig(axis, 2))
        if not parser.EncodeMessage(message, frame):
            raise RuntimeError('SDK cannot encode motor enable')
        frames.append((frame.arbitration_id, bytes(frame.data)))
    return frames


def policy_target(desired, measured, limits):
    desired = np.asarray(desired, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    if desired.shape != (7,) or not np.isfinite(desired).all():
        raise ValueError('Expected seven finite joint/gripper targets')
    bounds = np.asarray(limits, dtype=np.float64)
    if measured.shape != (7,) or not np.isfinite(measured).all():
        raise ValueError('Expected seven finite feedback values')
    if bounds.shape != (6, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('Invalid firmware joint limits')
    lo, hi = bounds.T
    # Like SDK JointCtrl/_CalJointSDKLimit, bound the requested target only.
    # Feedback is observation, not a prerequisite that the current pose already
    # lies inside the requested target range. Firmware limits remain unchanged.
    target = np.clip(np.rad2deg(desired[:6]), lo, hi)
    width = float(np.clip(desired[6], 0, .070))
    return np.r_[np.deg2rad(target), width]


def target_frames(target, control_offset, *, include_gripper=True, speed_ratio=5, high_follow=False):
    frames = joint_target_frames(np.rad2deg(target[:6]), control_offset,
                                 speed_ratio=speed_ratio, high_follow=high_follow)
    # Meters -> micrometers; width mode, SDK reference effort 1 N.m.
    if include_gripper:
        frames.append((0x159+control_offset, pack('>iHBB', round(float(target[6])*1_000_000), 1000, 1, 0)))
    return frames


class OutputGate:
    def __init__(self):
        self.lock = threading.RLock()
        self.enabled = True
        self.closed = False
        self.last_write_at = None
        self.stopped_at = None
        self.frames_written = 0

    def stop(self, *, close=False):
        # This barrier waits for an already-started frame group to finish.
        # No writer can start after this method returns.
        with self.lock:
            self.enabled = False
            self.closed |= close
            self.stopped_at = time.time()

    def start(self):
        with self.lock:
            if self.closed:
                raise RuntimeError('Control window has closed')
            self.enabled = True
            self.stopped_at = None

    def write(self, writer, frames):
        with self.lock:
            if self.closed or not self.enabled:
                return False
            for address, payload in frames:
                writer(address, payload)
                self.frames_written += 1
                self.last_write_at = time.time()
            return True


class WindowsPolicyControl:
    def __init__(self, *, speed_ratio=10, auto_home=False, home_speed_ratio=5,
                 trajectory_speed_deg_s=10., execution_rows=25, output_hz=50., trace_path=None):
        if not isinstance(speed_ratio, int) or not 1 <= speed_ratio <= 100:
            raise ValueError('SDK speed ratio must be an integer from 1 to 100')
        self.gate = OutputGate()
        self.packet = None
        self.generation = 0
        self.telemetry = {}
        self.speed_ratio = speed_ratio
        self.high_follow = True
        self.output_hz=float(output_hz)
        self.trajectory_speed_deg_s=float(trajectory_speed_deg_s)
        self.trajectory=CoherentTrajectory(execution_rows=execution_rows,joint_speed_deg_s=trajectory_speed_deg_s)
        self.sample_sequence=0
        self.cached_sample=None
        self.written_sides=set()
        self.next_policy_tick=0.
        self.last_rejection_log = 0.
        if not isinstance(home_speed_ratio, int) or not 1 <= home_speed_ratio <= 100:
            raise ValueError('Home speed ratio must be from 1 to 100')
        self.home_speed_ratio = home_speed_ratio
        self.mode = 'policy'
        self.startup_home_completed = not auto_home
        self.home_generation = 0
        self.homing = dict(state='not_requested')
        self.observation_not_before = 0.
        self.last_chunk_timing = None
        self.trace = None
        if trace_path is not None:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.trace = path.open('a', encoding='utf-8', buffering=1)
        if auto_home:
            self.request_home(resume_after=True)

    def trace_event(self, event, **fields):
        if self.trace is not None and not self.trace.closed:
            self.trace.write(json.dumps(dict(event=event, wall_time=time.time(),
                                             monotonic=control_time(), **fields), ensure_ascii=False)+'\n')

    def inference_allowed(self):
        with self.gate.lock:
            return self.mode == 'policy' and self.gate.enabled and not self.gate.closed

    def capture_execution_step(self):
        with self.gate.lock:
            return self.trajectory.completed_steps

    def reset_trajectory(self):
        self.packet=None
        self.trajectory.reset()
        self.cached_sample=None
        self.written_sides.clear()
        self.next_policy_tick=0.
        self.last_chunk_timing=None

    def _discard_delayed_sample(self, now):
        # A feedback interruption can leave one arm waiting for the other
        # to consume a sample from before the interruption.
        if not self.trajectory.adaptive or self.packet is None:
            return False
        late = self.cached_sample is not None and now - self.next_policy_tick > .15
        wall = time.time()
        if not late and wall - self.packet[1] <= MAX_INFERENCE_LATENCY:
            return False
        LOG.warning('discarding_delayed_sample generation=%s feedback_gap=%s', self.generation, late)
        self.reset_trajectory()
        self.observation_not_before = wall
        return True

    def request_home(self, *, resume_after=False, from_collector=False):
        with self.gate.lock:
            if self.gate.closed:
                raise RuntimeError('Control window has closed')
            if any(info.get('error') for info in self.telemetry.values()):
                raise RuntimeError('请排除设备故障后重新打开部署窗口')
            self.reset_trajectory()
            self.home_generation += 1
            self.mode = 'homing'
            self.homing = dict(state='homing', generation=self.home_generation,
                               resume_after=resume_after, requested_at=time.time(), from_collector=from_collector)
            for info in self.telemetry.values():
                info.update(homed=False, home_generation=None)
            self.gate.start()
            self.trace_event('home_requested', **self.homing)
        LOG.info('home_requested generation=%s resume_after=%s', self.home_generation, resume_after)

    def mark_homed(self, side, generation):
        with self.gate.lock:
            if self.mode != 'homing' or generation != self.home_generation or not self.gate.enabled:
                return
            self.telemetry[side].update(homed=True, home_generation=generation, state='homed')
            self.trace_event('arm_homed', side=side, generation=generation)
            if all(self.telemetry.get(s, {}).get('home_generation') == generation
                   and self.telemetry[s].get('homed') for s in ('left', 'right')):
                self.homing.update(state='completed', completed_at=time.time())
                self.startup_home_completed = True
                self.observation_not_before = time.time()
                self.mode = 'policy' if self.homing['resume_after'] else 'stopped'
                self.packet = None
                if self.mode == 'stopped':
                    self.gate.stop()
                self.trace_event('home_completed', resume_after=self.homing['resume_after'])
                LOG.info('home_completed both_arms=true resume_after=%s', self.homing['resume_after'])

    def write_homing(self, writer, frames, generation):
        with self.gate.lock:
            if self.mode != 'homing' or generation != self.home_generation:
                return False
            return self.gate.write(writer, frames)

    def submit_prediction(self, actions, observation_time, *, execution_step=None):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ValueError('Invalid policy action chunk')
        with self.gate.lock:
            if self.gate.closed or not self.gate.enabled or self.mode != 'policy':
                return False
            age = time.time()-observation_time
            if observation_time < self.observation_not_before or age < 0:
                if control_time()-self.last_rejection_log > 2:
                    LOG.warning('prediction_rejected observation_age_ms=%.1f observation_before_epoch=%s',
                                age*1000, observation_time<self.observation_not_before)
                    self.last_rejection_log = control_time()
                return False
            now = control_time()
            observed_step=self.trajectory.completed_steps if execution_step is None else execution_step
            self.generation += 1
            self.packet = (actions.copy(), observation_time, now, self.generation)
            self.trajectory.offer(actions,generation=self.generation,observed_step=observed_step)
            self.last_chunk_timing = dict(generation=self.generation, observation_age_ms=age*1000,
                                          observed_execution_step=observed_step,
                                          skipped_prefix_rows=0,phase_horizon=self.trajectory.execution_rows,
                                          raw_switch_jump_deg=None, blended_switch_jump_deg=None)
            self.trace_event('chunk_received', **self.last_chunk_timing, observation_time=observation_time,
                             raw_actions=actions.tolist())
            LOG.info('trajectory_buffered generation=%s observation_age_ms=%.1f observed_step=%s',
                     self.generation,age*1000,observed_step)
            return True

    def policy_sample(self, side, now):
        with self.gate.lock:
            if self.mode!='policy' or not self.gate.enabled or self.gate.closed:return None
            if self._discard_delayed_sample(now):
                return None
            if self.cached_sample is not None and side not in self.written_sides:
                return self.cached_sample
            if self.cached_sample is not None and len(self.written_sides)<2:return None
            if now<self.next_policy_tick:return None
            for arm in ('left','right'):
                info=self.telemetry.get(arm,{})
                if info.get('measured') is None or now-info.get('measured_at',float('-inf'))>.15:
                    return None
                if len(info.get('motor_enabled',[]))!=6 or not all(info['motor_enabled']):return None
            anchor=np.r_[self.telemetry['left']['measured'],self.telemetry['right']['measured']]
            sample=self.trajectory.advance(1/self.output_hz,anchor)
            if sample is None:return None
            self.sample_sequence+=1
            self.cached_sample=(self.sample_sequence,sample)
            self.written_sides.clear()
            self.next_policy_tick=now+1/self.output_hz
            if sample.activated:
                self.trace_event('trajectory_activated',**self.trajectory.last_activation)
                LOG.info('trajectory_activated %s',self.trajectory.last_activation)
            return self.cached_sample

    def stop_output(self, *, close=False):
        self.gate.stop(close=close)
        with self.gate.lock:
            self.reset_trajectory()
            if self.mode == 'homing':
                self.homing['state'] = 'cancelled'
            self.mode = 'stopped'
            self.trace_event('output_stopped', close=close)
            if close and self.trace is not None:
                self.trace.close()
        LOG.info('output_stopped close=%s frames_written=%s exit_action=stop_sending_only',
                 close, self.gate.frames_written)

    def start_output(self):
        with self.gate.lock:
            if self.gate.closed:
                raise RuntimeError('Control window has closed')
            if self.mode == 'homing':
                raise RuntimeError('请先等待双从臂回零完成')
            if any(info.get('error') for info in self.telemetry.values()):
                raise RuntimeError('请排除设备故障后重新打开部署窗口')
            if not self.startup_home_completed:
                self.request_home(resume_after=True)
                return
            for info in self.telemetry.values():
                info.update(state='waiting', error=None)
            self.reset_trajectory()
            self.gate.start()
            self.mode = 'policy'
            self.observation_not_before = time.time()
            self.trace_event('output_resumed', observation_not_before=self.observation_not_before)
        LOG.info('output_resumed waiting_for_new_prediction=true')

    def observe_external_control(self, side, latest, now):
        ids = external_control_ids(latest, now)
        with self.gate.lock:
            if ids and self.mode == 'homing' and self.homing.get('from_collector'):
                self.gate.stop()
                raise RuntimeError(f'检测到其他控制源 {hex_id(ids[0])}，已停止双臂回零')
            info = self.telemetry[side]
            previous = info.get('external_control_ids', [])
            info.update(external_control_ids=ids, external_control_present=bool(ids),
                        warning='检测到主臂或其他控制源指令，可能争控；仅提示，继续下发' if ids else None)
        if bool(previous) != bool(ids):
            LOG.log(logging.WARNING if ids else logging.INFO,
                    'external_control side=%s present=%s ids=%s policy=warn_only',
                    side, bool(ids), [f'0x{i:03X}' for i in ids])

    def write_prediction(self, writer, frames, token, *, side=None):
        with self.gate.lock:
            # Stop/resume and a newer inference may invalidate a packet while
            # a CAN worker is computing targets. Recheck at the send boundary.
            if self.mode != 'policy' or self.cached_sample is None or self.cached_sample[0]!=token:
                return False
            if self._discard_delayed_sample(control_time()):
                return False
            if side is not None and side in self.written_sides:return False
            sent=self.gate.write(writer, frames)
            if sent and side is not None:self.written_sides.add(side)
            return sent

    def write_initialization(self,writer,frames):
        with self.gate.lock:
            return self.gate.write(writer,frames) if self.mode=='policy' else False

    def snapshot(self):
        with self.gate.lock:
            return dict(enabled=self.gate.enabled, closed=self.gate.closed,
                        exit_action='stop_sending_only', last_write_at=self.gate.last_write_at,
                        stopped_at=self.gate.stopped_at, frames_written=self.gate.frames_written,
                        action_type='absolute_joint_position', gripper_output=True,
                        speed_ratio=self.speed_ratio, high_follow=self.high_follow,
                        mode=self.mode, homing=dict(self.homing), home_speed_ratio=self.home_speed_ratio,
                        startup_home_completed=self.startup_home_completed,
                        execution_strategy='coherent_smoothed_trajectory', mode_refresh='on_mode_or_speed_change',
                        trajectory_speed_deg_s=self.trajectory_speed_deg_s,output_hz=self.output_hz,
                        trajectory=self.trajectory.snapshot(),
                        chunk_timing=self.last_chunk_timing,
                        arms={k: dict(v) for k, v in self.telemetry.items()})

    def can_worker(self, port, arms, requests, args, monitor, stop):
        if len(arms) != 1:
            raise ValueError('Real policy output requires one follower per USB-CAN bus')
        side, (feedback, control) = next(iter(arms.items()))
        label = f'{SIDES[side]}臂（{port} · {hex_id(JOINT_IDS[0]+feedback)}）'
        info = dict(state='waiting', label=label, wait_reason='正在打开 USB-CAN',
                    sent_targets=0, last_command=None, error=None,
                    external_control_present=False, external_control_ids=[], warning=None,
                    received_frames=0, bus_error_frames=0, received_ids={})
        self.telemetry[side] = info
        latest = {}
        limits = {}
        joint = JointAssembler(args.max_joint_span_ms/1000, feedback)
        dispatch = {address+feedback: joint for address in (*joint.joint_ids, joint.gripper_id)}
        target = JointAssembler(args.max_joint_span_ms/1000, control, leader=True)
        dispatch.update({address+control: target for address in (*target.joint_ids, target.gripper_id)})
        last_error = float('-inf')
        required = (0x2A1+feedback, *(i+feedback for i in JOINT_IDS), 0x2A8+feedback)
        queries = 0
        next_query = 0.
        wait_since = None

        def wait_for(state, reason):
            nonlocal wait_since, home_stable_since
            home_stable_since = None
            if wait_since is None:
                wait_since = now
            info.update(state=state, wait_reason=reason)
            if now - wait_since >= CAN_WAIT_SECONDS:
                raise TimeoutError(f'{reason}，等待 {CAN_WAIT_SECONDS} 秒超时')

        def fresh(address, size=8):
            item = latest.get(address)
            return item[1] if item and now-item[0] < .15 and len(item[1]) >= size else None

        @contextmanager
        def stop_on_error():
            try:
                yield
            except Exception as exc:
                # Stop the peer before waiting for the failing USB reader to exit.
                info['error'] = f'{label}：{exc}'
                self.gate.stop()
                raise

        next_send = 0.
        active_mode = None
        last_mode_send = float('-inf')
        enable_started = None
        last_health_log = float('-inf')
        last_health_state = None
        home_generation = None
        home_started = None
        home_stable_since = None
        try:
            LOG.info('can_open side=%s port=%s feedback_offset=%s control_offset=%s', side, port, feedback, control)
            # USB enumeration/reset/start must not race on the two adapters.
            with CAN_OPEN_LOCK:
                index, adapter = adapter_on_port(port)
                bus = CandleBus(index, listening=False, device=adapter)
            # Deployment is an active CAN node from startup. A passive adapter
            # cannot ACK a lone follower when the master is disconnected.
            # Opening active mode itself sends no position/enable/mode command.
            with closing(bus), CANReceiver(bus, stop) as receiver, stop_on_error():
                LOG.info('can_opened side=%s listen_only=false master_required=false', side)
                monitor.set_status(side, label)
                started = control_time()
                while not stop.is_set():
                    frame, received_at, received_wall = receiver.read()
                    now = control_time()
                    if info['state'] != last_health_state or now-last_health_log >= 2:
                        LOG.info('arm_health side=%s state=%s targets=%s status=%s limits_received=%s '
                                 'external_control=%s rx_frames=%s bus_errors=%s measured=%s command=%s error=%s',
                                 side, info['state'], info['sent_targets'], info.get('controller_status'),
                                 len(limits), info.get('external_control_present'), info['received_frames'],
                                 info['bus_error_frames'], info.get('measured'),
                                 info.get('last_command'), info.get('error'))
                        last_health_state, last_health_log = info['state'], now
                    if frame is not None:
                        kind, address, payload, _, _, extended, remote = frame
                        if kind == 'error':
                            last_error = received_at
                            info['bus_error_frames'] += 1
                            info['last_bus_error'] = dict(id=hex(address), data=payload.hex(' '))
                        if kind == 'rx' and not (extended or remote):
                            info['received_frames'] += 1
                            key = hex(address)
                            info['received_ids'][key] = info['received_ids'].get(key, 0)+1
                            latest[address] = (received_at, payload)
                            if address == 0x2A1+feedback:
                                info['controller_status'] = payload.hex(' ')
                            if address == 0x473 and queries and len(payload) >= 5:
                                axis, maximum, minimum = unpack('>Bhh', payload[:5])
                                if 1 <= axis <= 6 and minimum < maximum:
                                    limits[axis] = (minimum/10, maximum/10)
                            if address in dispatch:
                                assembler = dispatch[address]
                                skipped = assembler.skipped
                                sample = assembler.feed(address, payload, received_wall)
                                monitor.add_can(side, sample, assembler.skipped-skipped, leader=assembler.leader)
                    self.observe_external_control(side, latest, now)
                    with self.gate.lock:
                        enabled = self.gate.enabled and not self.gate.closed
                        packet = self.packet
                        mode = self.mode
                        requested_home_generation = self.home_generation
                    if not enabled:
                        wait_since = None
                        info.pop('wait_reason', None)
                        if not queries:
                            started = now
                        if info['state'] != 'error':
                            info['state'] = 'stopped'
                        continue
                    if now < next_send:
                        continue
                    # Missing feedback can itself prevent the next prediction.
                    feedback_frames = [fresh(a) for a in required]
                    status, *q_parts, grip = feedback_frames
                    info.update(controller_status=status.hex(' ') if status is not None else None,
                                feedback_fresh=dict(status=status is not None,
                                                    joints=[p is not None for p in q_parts], gripper=grip is not None))
                    if None in feedback_frames:
                        missing = [a for a, p in zip(required, feedback_frames) if p is None]
                        info['missing_feedback_ids'] = [hex(a) for a in missing]
                        detail = '收到 0 帧' if not info['received_frames'] else '缺少 ' + '、'.join(map(hex_id, missing))
                        wait_for('waiting_feedback', f'等待 CAN 反馈（{detail}）')
                        continue
                    info['missing_feedback_ids'] = []
                    if not queries:
                        if now-started < 1:
                            wait_for('waiting', '正在确认 CAN 反馈')
                            continue
                        wait_since = started = now
                    if len(limits) != 6:
                        missing = [i for i in range(1, 7) if i not in limits]
                        axes = '、'.join(f'J{i}' for i in missing)
                        wait_for('waiting_joint_limits', f'等待关节限位（已收 {len(limits)}/6，缺 {axes}）')
                        if queries < 3 and now >= next_query:
                            frames = [(0x472, bytes([axis, 1, 0, 0, 0, 0, 0, 0])) for axis in missing]
                            if self.gate.write(bus.send, frames):
                                next_query = now + 1
                                queries += 1
                                LOG.info('can_query_limits side=%s attempt=%s axes=%s', side, queries, missing)
                        continue
                    if now-started < .5 or now-last_error < .5:
                        wait_for('waiting_bus_settle', '等待 CAN 总线稳定')
                        continue
                    motors = [fresh(i, 6) for i in range(0x261, 0x267)]
                    info['motor_enabled'] = [bool(m[5]&64) if m is not None else None for m in motors]
                    if None in motors:
                        axes = '、'.join(f'J{i}' for i, m in enumerate(motors, 1) if m is None)
                        wait_for('waiting_motor_feedback', f'等待电机反馈（缺 {axes}）')
                        continue
                    collector_home = mode == 'homing' and self.homing.get('from_collector')
                    if collector_home:
                        # A bus may have disappeared while switching out of listen-only mode.
                        validate_controller_status(status, side)
                        if info.get('home_targets') and not all(info['motor_enabled']):
                            raise RuntimeError('回零途中电机失能，已停止下发')
                        info['ready_at'] = min(latest[i][0] for i in (*required, *range(0x261, 0x267)))
                        peer = 'right' if side == 'left' else 'left'
                        if now - self.telemetry.get(peer, {}).get('ready_at', float('-inf')) >= .15:
                            wait_for('waiting_feedback', f'等待{SIDES[peer]}臂就绪')
                            continue
                    wait_since = None
                    info.pop('wait_reason', None)
                    is_home = mode == 'homing'
                    if is_home:
                        if home_generation != requested_home_generation:
                            home_generation = requested_home_generation
                            home_started, home_stable_since = now, None
                            enable_started = None
                        if info.get('home_generation') == home_generation and info.get('homed'):
                            info['state'] = 'homed'
                            continue
                        generation, row_index = home_generation, None
                    else:
                        if packet is None:
                            info['state'] = 'waiting_prediction'
                            continue
                        _, captured, published, generation = packet
                        row_index = None
                    if not collector_home:
                        validate_controller_status(status, side)
                    measured = np.r_[np.deg2rad([raw/1000 for part in q_parts for raw in unpack('>ii', part)]), unpack('>i', grip[:4])[0]/1_000_000]
                    info.update(measured=measured.tolist(), measured_at=now,
                                limits_deg=[limits[i] for i in range(1, 7)])
                    desired = (np.r_[np.zeros(6), measured[6]] if is_home else
                               measured)
                    command = policy_target(desired, measured, [limits[i] for i in range(1, 7)])
                    speed = self.home_speed_ratio if is_home else self.speed_ratio
                    following = not is_home
                    if not all(m[5]&64 for m in motors):
                        if info['sent_targets'] and not is_home:
                            raise RuntimeError(f'{side}: a motor was disabled during output; stopping without re-enable')
                        if enable_started is None:
                            # Startup only, after fresh follower feedback and
                            # error checks. Never automatically override a motor
                            # disable observed after model motion has started.
                            mode = target_frames(command, control, include_gripper=False,
                                                 speed_ratio=speed, high_follow=following)[0]
                            initialize = (lambda w,f:self.write_homing(w,f,generation)) if is_home else self.write_initialization
                            if initialize(bus.send, [mode, *motor_enable_frames()]):
                                enable_started = now
                                active_mode, last_mode_send = (speed,following), now
                                LOG.info('motors_enable_requested side=%s enabled_before=%s', side, info['motor_enabled'])
                        elif now-enable_started > 5:
                            raise RuntimeError(f'等待电机使能超时，六轴使能反馈 {info["motor_enabled"]}')
                        info['state'] = 'waiting_motor_enable'
                        continue
                    if enable_started is not None:
                        LOG.info('motors_enabled side=%s all_six=true', side)
                        enable_started = None
                    if is_home:
                        error_deg = float(np.max(np.abs(np.rad2deg(measured[:6]-command[:6]))))
                        info.update(home_error_deg=error_deg, state='homing')
                        if error_deg <= .5:
                            if home_stable_since is None:
                                home_stable_since = now
                            elif now-home_stable_since >= .5:
                                LOG.info('arm_homed side=%s max_error_deg=%.3f', side, error_deg)
                                self.mark_homed(side, home_generation)
                                continue
                        else:
                            home_stable_since = None
                        if now-home_started > 120:
                            raise RuntimeError(f'回零超时，最大关节误差 {error_deg:.3f}°，要求不超过 0.5°')
                    else:
                        point=self.policy_sample(side,now)
                        if point is None:
                            info['state']='output' if info['sent_targets'] else 'waiting_shared_sample'
                            continue
                        token,sample=point
                        generation=sample.generation
                        row_index=sample.source_row
                        desired=sample.target[:7] if side=='left' else sample.target[7:]
                        command=policy_target(desired,measured,[limits[i] for i in range(1,7)])
                    frames = target_frames(command, control, include_gripper=not is_home,
                                           speed_ratio=speed, high_follow=following)
                    refresh_mode = active_mode != (speed,following) or status[0] != 1
                    if not refresh_mode:
                        frames = frames[1:]
                    sent=(self.write_homing(bus.send,frames,generation) if is_home else
                          self.write_prediction(bus.send,frames,token,side=side))
                    if sent:
                        if refresh_mode:
                            active_mode, last_mode_send = (speed,following), now
                            info['mode_updates'] = info.get('mode_updates',0)+1
                        next_send = now+1/(ACTION_FPS if is_home else self.output_hz)
                        counter = 'home_targets' if is_home else 'sent_targets'
                        info.update(state='homing' if is_home else 'output',
                                    last_command=command.tolist(), last_send=time.time(), error=None)
                        info[counter] = info.get(counter, 0)+1
                        if not is_home:
                            info.update(trajectory_generation=generation,sample_token=token,
                                        source_row=row_index,completed_steps=sample.completed_steps)
                        with self.gate.lock:
                            self.trace_event('command', side=side, source='home' if is_home else 'policy',
                                             generation=generation, row=row_index, command=command.tolist(),
                                             sample_token=None if is_home else token,
                                             measured=measured.tolist(), received_feedback_age_ms=(now-received_at)*1000)
        except Exception as exc:
            error = f'{label}：{exc}'
            info.pop('wait_reason', None)
            info.update(state='error', error=error)
            self.stop_output()
            LOG.exception('can_worker_failed side=%s reason=%s', side, error)
            monitor.set_status(side, '控制输出已停止', error)
        finally:
            # Deliberately no hold, disable, reset, or mode frame here.
            info['state'] = 'closed' if self.gate.closed else info['state']
            LOG.info('can_closed side=%s state=%s targets=%s error=%s', side, info['state'], info['sent_targets'], info.get('error'))
