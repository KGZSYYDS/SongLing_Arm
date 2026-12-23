"""Windows live VLA preview and absolute model-action follower output."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'piper_sdk'), str(ROOT/'data-collecting'),
                str(ROOT/'local/live-inference-deps'), str(ROOT/'vla/scripts'),
                str(ROOT/'vla/packages/openpi-client/src')]

import numpy as np
from PIL import Image, ImageTk
from ui.device_mapping import load_device_settings
from piperx_toolkit.capture import CaptureSession
from piperx_toolkit.desktop import CaptureApp
from piperx_toolkit.sync_episode import EpisodeStore
from piperx_toolkit.deploy.artifact_writer import LatestArtifactWriter
from openpi_client import msgpack_numpy
from websockets.sync.client import connect

CAMERAS = ('front', 'left_wrist', 'right_wrist')
SIDES = ('left', 'right')
ARM_STATUS = {
    'homed': '已回零', 'homing': '回零中', 'waiting_motor_enable': '等待使能',
    'waiting_prediction': '等待预测', 'waiting_shared_sample': '等待双臂同步',
    'output': '正在下发', 'stopped': '已停止', 'error': '设备异常', 'closed': '已关闭',
}
MODEL_CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
LOG = logging.getLogger('piper.deployment')


def control_message(control):
    arms = control['arms']
    errors = [arm['error'] for arm in arms.values() if arm.get('error')]
    if errors:
        return '已停止双臂输出 | ' + ' | '.join(errors) + ' | 排除故障后请重新打开部署窗口'
    if not control['enabled']:
        return '回零完成，等待恢复输出' if control['homing']['state'] == 'completed' else '动作输出已停止'
    waiting = [f"{arm['label']} {arm['wait_reason']}" for arm in arms.values() if arm.get('wait_reason')]
    if waiting:
        return ' | '.join(waiting)
    if control['mode'] == 'homing' and arms:
        return '双从臂回零中，完成后开始推理' if control['homing']['resume_after'] else '双从臂回零中'
    return ''


def configure_logging(output, directory=None):
    directory = Path(directory) if directory else ROOT/'logs/deployment'
    directory.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    path = directory/f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}.log'
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s [%(threadName)s] %(message)s'))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handler)
    LOG.propagate = False
    (output/'latest_log.txt').write_text(str(path), encoding='utf-8')
    print(f'Deployment log: {path}', flush=True)
    return path


class LiveInference:
    server_name = '模型服务'
    response_timeout = 15

    def connect_model(self):
        return connect(f'ws://{self.args.host}:{self.args.port}', compression=None,
                       max_size=16*1024*1024, open_timeout=5, close_timeout=1)

    def retry_model(self):
        self.stop.wait(2)

    def read_prediction(self, ws, stamp):
        payload = ws.recv(timeout=self.response_timeout)
        if isinstance(payload, str):
            raise RuntimeError(payload)
        return msgpack_numpy.unpackb(payload)

    def prepare_request(self, observation):
        from piper_inference import resize_observation
        return resize_observation(observation)

    def validate_server_metadata(self, metadata):
        pass

    def __init__(self, args, *, can_worker_target=None):
        self.args = args
        self.output = args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.settings = load_device_settings()
        LOG.info('startup pid=%s execute=%s endpoint=%s:%s trajectory_speed_deg_s=%s strategy=coherent_smoothed_trajectory devices=%s',
                 os.getpid(), args.execute, args.host, args.port, args.trajectory_speed_deg_s,
                 json.dumps(self.settings, ensure_ascii=False))
        cameras, bindings = CaptureApp.assignments(self.settings)
        if set(bindings) != set(SIDES) or set(cameras) != set(CAMERAS):
            raise ValueError('请在数采配置中指定左右从臂和三路相机')
        self.control = None
        if args.execute:
            if any(target is None for _, _, target in bindings.values()):
                raise ValueError('数采配置缺少控制 ID，请核对左右臂的主臂目标 ID')
            if bindings['left'][0] == bindings['right'][0]:
                raise ValueError('部署需要左右从臂分别使用独立的 USB-CAN 端口')
            from piperx_toolkit.deploy.windows_policy_control import WindowsPolicyControl
            self.control = WindowsPolicyControl(trajectory_speed_deg_s=args.trajectory_speed_deg_s,
                                                 auto_home=args.auto_home, home_speed_ratio=args.home_speed_ratio,
                                                 execution_rows=args.execution_rows,output_hz=args.output_hz,
                                                 trace_path=args.log_file.with_suffix('.actions.jsonl'))
        self.stop = threading.Event()
        self.session = CaptureSession(EpisodeStore(self.output/'unused_recording_directory'),
                                      cameras, bindings,
                                      can_worker_target=(can_worker_target or self.control.can_worker)
                                      if self.control else None)
        self.lock = threading.Lock()
        self.latest = None
        self.error = '等待同步观测和模型连接'
        self.count = 0
        self.connection = None
        self.last_health_log = 0.
        self.last_result_at = None
        self.artifacts = LatestArtifactWriter(self.save_artifacts)
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def save_artifacts(self, payload):
        report, actions, rgb, state = payload
        np.savez_compressed(self.output/'latest_observation.npz', state=state, **rgb)
        np.savez_compressed(self.output/'latest_prediction.npz', actions=actions)
        (self.output/'latest_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        for name, value in rgb.items():
            Image.fromarray(value).save(self.output/f'{name}.png')

    def observation(self):
        monitor = self.session.monitor
        with monitor.lock:
            front = monitor.latest_frames.get('front')
            if front is None or not 0 <= time.time()-front.timestamp < .25:
                return None
            stamp = front.timestamp
            frames = {'front': front}
            frames.update({c: monitor.matcher.wrists[c].nearest(stamp, .035) for c in CAMERAS[1:]})
            joints = {s: monitor.matcher.joints[s].nearest(stamp, .035) for s in SIDES}
            grips = {s: monitor.matcher.grippers[s].nearest(stamp, .035) for s in SIDES}
            if any(item is None for item in [*frames.values(), *joints.values(), *grips.values()]):
                return None
            if any(grips[s].unit != 'mm' for s in SIDES):
                raise ValueError('Gripper feedback must use millimeters, matching the training data')
            state = np.concatenate([np.r_[np.deg2rad(joints[s].axes), grips[s].value/1000] for s in SIDES]).astype(np.float32)
            skew = max(abs(item.timestamp-stamp)*1000 for item in [*frames.values(), *joints.values(), *grips.values()])
        rgb = {}
        for name, frame in frames.items():
            with Image.open(BytesIO(frame.jpeg)) as image:
                rgb[name] = np.asarray(image.convert('RGB')).copy()
        obs = {'state': state, 'images': {m: rgb[c].transpose(2, 0, 1) for c, m in zip(CAMERAS, MODEL_CAMERAS)},
               'prompt': self.args.prompt}
        return obs, rgb, stamp, skew

    def run(self):
        while not self.stop.is_set():
            model_request = True
            try:
                with self.connect_model() as ws:
                    self.connection = ws
                    metadata = msgpack_numpy.unpackb(ws.recv(timeout=5))
                    self.validate_server_metadata(metadata)
                    model_request = False
                    LOG.info('model_connected checkpoint=%s', metadata.get('checkpoint'))
                    while not self.stop.is_set():
                        if self.control and not self.control.inference_allowed():
                            self.stop.wait(.03)
                            continue
                        ready = self.observation()
                        if ready is None:
                            if time.monotonic()-self.last_health_log >= 2:
                                LOG.info('waiting_synchronized_observation sources=%s',
                                         json.dumps(self.session.monitor.snapshot()['sources'], ensure_ascii=False))
                                self.last_health_log = time.monotonic()
                            self.stop.wait(.03)
                            continue
                        obs, rgb, stamp, skew = ready
                        if self.control and stamp < self.control.observation_not_before:
                            self.stop.wait(.02)
                            continue
                        execution_step=self.control.capture_execution_step() if self.control else None
                        start = time.perf_counter()
                        request = msgpack_numpy.packb(self.prepare_request(obs))
                        model_request = True
                        ws.send(request)
                        result = self.read_prediction(ws, stamp)
                        if result is None:
                            model_request = False
                            continue
                        actions = np.asarray(result['actions'], dtype=np.float32)
                        if actions.shape != (50, 14) or not np.isfinite(actions).all():
                            raise ValueError('Invalid policy actions')
                        model_request = False
                        elapsed = (time.perf_counter()-start)*1000
                        accepted = self.control.submit_prediction(actions, stamp,execution_step=execution_step) if self.control else False
                        result_at = time.perf_counter()
                        result_period_ms = ((result_at-self.last_result_at)*1000 if self.last_result_at is not None else None)
                        self.last_result_at = result_at
                        control_status = self.control.snapshot() if self.control else None
                        self.count += 1
                        if self.count == 1 or time.monotonic()-self.last_health_log >= 2:
                            LOG.info('inference count=%s request_ms=%.1f input_skew_ms=%.1f '
                                     'observation_age_ms=%.1f accepted=%s control=%s',
                                     self.count, elapsed, skew, (time.time()-stamp)*1000, accepted,
                                     json.dumps(control_status, ensure_ascii=False))
                            self.last_health_log = time.monotonic()
                        report = dict(status='passed', observation_type='live_hardware',
                                      count=self.count, host=self.args.host, port=self.args.port,
                                      checkpoint=metadata.get('checkpoint'), prompt=self.args.prompt,
                                      capture_time=stamp, max_input_skew_ms=skew, request_ms=elapsed,
                                      result_period_ms=result_period_ms,
                                      server_ms=result.get('server_timing', {}).get('total_ms'),
                                      state=obs['state'].tolist(), first_action=actions[0].tolist(),
                                      first_delta=(actions[0]-obs['state']).tolist(),
                                      action_shape=list(actions.shape),
                                      hardware_executed=bool(control_status and any(a['sent_targets'] for a in control_status['arms'].values())),
                                      control=control_status,
                                      devices=self.settings, sources=self.session.monitor.snapshot()['sources'])
                        self.artifacts.submit((report, actions, rgb, obs['state']))
                        with self.lock:
                            self.latest = (report, actions, rgb)
                            self.error = ''
                        print(f'LIVE {self.count}: max_skew={skew:.1f}ms infer={elapsed:.1f}ms actions=(50,14)', flush=True)
                        if self.args.inference_hz > 0:
                            self.stop.wait(max(0., 1/self.args.inference_hz-(time.perf_counter()-start)))
            except Exception as exc:
                if self.stop.is_set():
                    break
                self.error = f'{type(exc).__name__}: {exc}'
                LOG.exception('inference_failed reason=%s', self.error)
                print(self.error, flush=True)
                if model_request:
                    self.retry_model()
                else:
                    self.stop.wait(2)
            finally:
                self.connection = None

    def close(self):
        if self.control:
            self.control.stop_output(close=True)
        self.stop.set()
        self.session.disconnect()
        if self.connection is not None:
            self.connection.close()
        self.worker.join(timeout=3)
        self.artifacts.close()
        deadline = time.monotonic()+5
        while not self.session.stopped and time.monotonic() < deadline:
            time.sleep(.05)
        if self.control:
            payload = json.dumps(self.control.snapshot(), indent=2)
            (self.output/'control_shutdown.json').write_text(payload, encoding='utf-8')
            (self.output/'control_status.json').write_text(payload, encoding='utf-8')
        LOG.info('shutdown inference_count=%s stop_sending_only=true', self.count)

    def stop_motion(self, *, close=False):
        if self.control:
            self.control.stop_output(close=close)

    def home(self):
        if self.control:
            self.control.request_home(resume_after=False)


def arm_poses(fk, state, actions):
    """Both arms in their own base coordinates (mm), observation followed by model rows."""
    joints = np.vstack((state, actions)).reshape(-1, 2, 7)
    xyz = np.zeros((len(joints), 2, 7, 3))
    for frame, pair in enumerate(joints.tolist()):
        for side, arm in enumerate(pair):
            xyz[frame, side, 1:] = [link[:3] for link in fk.CalFK(arm[:6])]
    return xyz


def draw_arm_pose(canvas, title, color, poses, frame, grip_delta):
    """Project onto the X–Z plane, keeping the scale fixed across the entire prediction."""
    w, h = canvas.winfo_width(), canvas.winfo_height()
    canvas.delete('all')
    canvas.create_text(12, 16, text=title, anchor='w', fill=color, font=('Microsoft YaHei UI', 11, 'bold'))
    if poses is None:
        canvas.create_text(w/2, h/2, text='等待新预测', fill='#607489')
        return
    xz = poses[:, :, (0, 2)]
    lo = np.minimum(xz.min(axis=(0, 1)), [-300, 0])
    hi = np.maximum(xz.max(axis=(0, 1)), [200, 380])
    scale = max(.01, min((w-36)/(hi[0]-lo[0]), (h-92)/(hi[1]-lo[1])))
    unit = np.array([scale, -scale])
    origin = np.array([w/2, (h-16)/2]) - (lo+hi)/2*unit
    points = xz*unit + origin
    for axis in range(2):
        for tick in range(int(np.ceil(lo[axis]/100)), int(hi[axis]//100)+1):
            v = origin[axis]+tick*100*unit[axis]
            line = (v, 32, v, h-47) if axis == 0 else (10, v, w-10, v)
            canvas.create_line(*line, fill='#b8cad6' if tick == 0 else '#e1ebf1')
    canvas.create_line(*points[0].ravel(), fill='#8c9eac', width=3, dash=(6, 4))
    canvas.create_line(*points[:, -1].ravel(), fill=color, width=2, dash=(2, 3))
    canvas.create_line(*points[frame].ravel(), fill=color, width=4, joinstyle='round')
    for x, z in points[frame]:
        canvas.create_oval(x-4, z-4, x+4, z+4, outline=color, width=2, fill='white')
    x, z = points[frame, -1]
    canvas.create_oval(x-4, z-4, x+4, z+4, outline=color, fill=color)
    delta = poses[frame, -1]-poses[0, -1]
    canvas.create_text(w-12, 16, anchor='e', fill=color, text=f'末端位移 {np.linalg.norm(delta):.1f} mm')
    canvas.create_text(w/2, h-31, fill='#30495d',
                       text='   '.join(f'Δ{axis} {d:+.1f}' for axis, d in zip('XYZ', delta))+' mm')
    canvas.create_text(w/2, h-12, fill='#30495d', text=f'夹爪变化 {grip_delta:+.1f} mm')


def prediction_deltas(state, actions):
    """Anchor all frames to the observation used for this prediction."""
    delta = (np.asarray(actions) - state).reshape(-1, 2, 7)
    return delta * np.array([180/np.pi]*6 + [1000])


def draw_changes(canvas, delta, frame):
    w, h = canvas.winfo_width(), canvas.winfo_height()
    canvas.delete('all')
    if delta is None:
        canvas.create_text(w/2, h/2, text='等待预测变化曲线', fill='#607489')
        return
    # Both arms share a scale. Avoid magnifying sub-degree noise during holds.
    joint_span = max(5., np.ceil(abs(delta[:, :, :6]).max()/5)*5)
    grip_span = max(5., np.ceil(abs(delta[:, :, 6]).max()/5)*5)
    row = (h-52)/7
    for side, (label, color) in enumerate((('左臂', '#007b79'), ('右臂', '#4b5ab2'))):
        start = side*w/2
        x = np.linspace(start+44, start+w/2-64, len(delta)+1)
        canvas.create_text(start+8, 15, text=label, fill=color, anchor='w',
                           font=('Microsoft YaHei UI', 10, 'bold'))
        canvas.create_text(start+w/2-8, 15, anchor='e', fill='#536a7c',
                           text=f'±{joint_span:g}°   夹爪 ±{grip_span:g} mm')
        for tick in (0, len(delta)//2, len(delta)):
            canvas.create_line(x[tick], 30, x[tick], h-22, fill='#e2e9ef')
            canvas.create_text(x[tick], h-10, text=str(tick) if tick else '输入', fill='#607489')
        canvas.create_line(x[frame], 30, x[frame], h-22, fill=color, dash=(3, 3))
        for i in range(7):
            center = 30 + (i+.5)*row
            values = delta[:, side, i]
            span = grip_span if i == 6 else joint_span
            y = center - np.r_[0., values]*(row*.42/span)
            canvas.create_text(start+8, center, text='夹爪' if i == 6 else f'J{i+1}',
                               anchor='w', fill='#30495d')
            canvas.create_line(x[0], center, x[-1], center, fill='#b8cad6')
            canvas.create_line(*np.column_stack((x, y)).ravel(), fill=color, width=2)
            px, py = x[frame], y[frame]
            canvas.create_oval(px-3, py-3, px+3, py+3, fill=color, outline='')
            value = round(float(values[frame-1]), 1)
            canvas.create_text(start+w/2-8, center, anchor='e', fill=color,
                               text=f'{value:+.1f}' if value else '0')


def show_preview(runtime):
    import tkinter as tk
    from tkinter import ttk
    from piper_sdk import C_PiperForwardKinematics
    root = tk.Tk()
    label = runtime.args.policy_label
    root.title(f'PiPER {label} 实时推理控制' if runtime.control else f'PiPER {label} 实时推理预览')
    root.geometry(f'{min(1360, root.winfo_screenwidth()-32)}x{min(820, root.winfo_screenheight()-80)}')
    root.minsize(1100, 680)
    root.option_add('*Font', '{Microsoft YaHei UI} 10')
    speed = runtime.args.trajectory_speed_deg_s
    timing = f'{speed:g}°/s' if speed else '关节按模型帧率执行 · 夹爪限速保留'
    heading = (label+' · 双从臂 + 三相机 · 同步轨迹平滑 · '+timing if runtime.control
               else f'双从臂 + 三相机 · 实时 {label} 推理（只读预览）')
    ttk.Label(root, text=heading, font=('Microsoft YaHei UI', 14, 'bold')).pack(pady=4)
    server = ttk.Label(root)
    server.pack()
    ttk.Label(root, text=f'日志：{runtime.args.log_file}', wraplength=1060).pack()
    pictures = ttk.Frame(root)
    pictures.pack(fill='x', padx=10, pady=4)
    labels = {}
    for i, (name, title) in enumerate(zip(CAMERAS, ('前视 front', '左腕 left_wrist', '右腕 right_wrist'))):
        box = ttk.LabelFrame(pictures, text=title+' · '+runtime.settings[name])
        box.grid(row=0, column=i, sticky='nsew', padx=3)
        pictures.columnconfigure(i, weight=1)
        labels[name] = ttk.Label(box, text='等待画面', anchor='center')
        labels[name].pack(fill='both', expand=True)
    status = ttk.Label(root, text='连接设备中', foreground='#165d28', wraplength=1300)
    status.pack(fill='x', padx=14, pady=5)
    body = ttk.Frame(root)
    body.pack(fill='both', expand=True, padx=12, pady=(0, 8))
    body.rowconfigure(1, weight=1)
    for column, weight in enumerate((1, 2, 1)):
        body.columnconfigure(column, weight=weight, uniform='panels')
    legend = ttk.Frame(body)
    legend.grid(row=0, column=0, columnspan=3, sticky='ew', pady=(0, 5))
    ttk.Label(legend, text='灰虚线为输入姿态 · 彩线为预测    |    相对输入的变化量 · 关节 ° / 夹爪 mm').pack(side='left')
    horizon = tk.IntVar(value=50)
    frame_label = ttk.Label(legend, width=16, anchor='e')
    frame_label.pack(side='right')
    tk.Scale(legend, from_=1, to=50, variable=horizon, orient='horizontal', showvalue=False,
             length=180, width=10, highlightthickness=0).pack(side='right', padx=6)
    age = ttk.Label(legend, foreground='#536a7c')
    age.pack(side='right', padx=6)
    panels = []
    for column, title, color in ((0, '左臂', '#007b79'), (2, '右臂', '#4b5ab2')):
        canvas = tk.Canvas(body, width=1, height=1, bg='#f6f9fb', highlightthickness=0)
        canvas.grid(row=1, column=column, sticky='nsew')
        panels.append((canvas, title, color))
    fk = C_PiperForwardKinematics()
    poses = delta = drawn = last_report = None
    chart = tk.Canvas(body, width=1, height=1, bg='white', highlightthickness=0)
    chart.grid(row=1, column=1, sticky='nsew', padx=6)
    footer = ttk.Label(root, text=('等待模型动作；停止或关窗后停发。' if runtime.control else '只返回预测动作，CAN 处于硬件监听模式。关闭窗口释放相机和 USB-CAN。'), foreground='#6b4b00', wraplength=1300)
    footer.pack(before=body, fill='x', padx=12, pady=3)
    if runtime.control:
        bar = ttk.Frame(root)
        # Keep stop/resume above the camera/table area on smaller displays.
        bar.pack(before=pictures, fill='x', padx=12, pady=4)
        ttk.Button(bar, text='停止输出（Esc）', command=runtime.stop_motion).pack(side='left', padx=8)
        def resume():
            try:
                runtime.control.start_output()
            except RuntimeError as exc:
                footer.configure(text=str(exc))
        ttk.Button(bar, text='恢复模型动作输出', command=resume).pack(side='left', padx=8)
        def home():
            try:
                runtime.home()
            except RuntimeError as exc:
                footer.configure(text=str(exc))
        ttk.Button(bar, text='回零（双从臂 / Ctrl+H）', command=home).pack(side='left', padx=8)
        ttk.Label(bar, text='停止/关窗：停止所有动作帧；不切模式、不失能。').pack(side='left', padx=8)
        root.bind('<Escape>', lambda _event: runtime.stop_motion())
        root.bind('<Control-h>', lambda _event: home())
    photos = {}
    previous = {}

    def refresh():
        nonlocal poses, delta, drawn, last_report
        server.configure(text=f'{runtime.server_name} {runtime.args.host}:{runtime.args.port}  |  指令：{runtime.args.prompt}')
        snapshot = runtime.session.monitor.snapshot()
        for name in CAMERAS:
            frame = snapshot['sample']['cameras'].get(name)
            if frame and frame.get('jpeg') and frame['jpeg'] is not previous.get(name):
                image = Image.open(BytesIO(frame['jpeg'])).convert('RGB')
                image.thumbnail((420, max(118, min(265, root.winfo_height()-580))))
                photos[name] = ImageTk.PhotoImage(image)
                labels[name].configure(image=photos[name], text='')
                previous[name] = frame['jpeg']
        sources = snapshot['sources']
        health = '  |  '.join(f'{name}: {s["rate"]:.0f}Hz / {s["age_ms"]}ms'
                             +(f' {s["error"]}' if s['error'] and not (runtime.control and name in SIDES) else '')
                             for name, s in sources.items())
        control = runtime.control.snapshot() if runtime.control else None
        with runtime.lock:
            latest = None if runtime.error else runtime.latest
        frame_index = horizon.get()
        if control:
            errors = any(arm.get('error') for arm in control['arms'].values())
            expired = latest and latest[0]['capture_time'] < runtime.control.observation_not_before
            if errors or expired or not control['enabled'] or control['mode'] != 'policy':
                latest = None
        if latest:
            report, actions, _ = latest
            state = np.asarray(report['state'])
            period = report.get('result_period_ms')
            interval = f'{period:.0f} ms' if period is not None else '—'
            text = f'已推理 {report["count"]} 次  |  请求 {report["request_ms"]:.0f} ms  |  推理周期 {interval}  |  输入最大时差 {report["max_input_skew_ms"]:.1f} ms\n'
        else:
            text = (runtime.error or '等待新预测')+'\n'
        # Hardware errors and external-controller warnings must remain visible
        # even when no camera observation/inference has completed yet.
        if control:
            message = control_message(control)
            if message:
                text = message+'\n'
            states = []
            for side, arm in control['arms'].items():
                arm_status = ARM_STATUS.get(arm['state'], '等待设备')
                if arm['state'] == 'homing' and 'home_error_deg' in arm:
                    arm_status += f'（最大误差 {arm["home_error_deg"]:.2f}°）'
                states.append(f'{arm["label"]} {arm_status} / {arm["sent_targets"]}次'
                              +(f' / {arm["warning"]}' if arm.get('warning') else ''))
            warnings = any(arm.get('warning') for arm in control['arms'].values())
            if not message and control.get('chunk_timing'):
                trajectory=control['trajectory']
                states.append(f'轨迹块 {trajectory["active_generation"]} / 帧 {trajectory["block_completed"]}/{trajectory["block_rows"]}')
            footer.configure(text=' | '.join(states) or '等待模型确认，机械臂尚未连接',
                             foreground='#b42318' if errors else '#966000' if warnings else '#165d28')
            status.configure(foreground='#b42318' if errors else '#165d28')
            (runtime.output/'control_status.json').write_text(json.dumps(control, indent=2, ensure_ascii=False), encoding='utf-8')
        status.configure(text=text+health)
        # Draw only from the published observation and model chunk, outside both control locks.
        active = report if latest else None
        if active is not last_report:
            poses = arm_poses(fk, state, actions) if latest else None
            delta = prediction_deltas(state, actions) if latest else None
            last_report = active
            drawn = None
        size = (frame_index, body.winfo_width(), body.winfo_height())
        if drawn != size:
            frame_label.configure(text=f'预测第 {frame_index} / 50 帧')
            draw_changes(chart, delta, frame_index)
            for index, panel in enumerate(panels):
                draw_arm_pose(*panel, poses[:, index] if latest else None, frame_index,
                              delta[frame_index-1, index, 6] if latest else None)
            drawn = size
        age.configure(text=f'输入距今 {max(0., time.time()-report["capture_time"]):.1f} s' if latest else '')
        root.after(120, refresh)

    def close():
        # Set the transmission barrier before destroying the page/window.
        runtime.stop_motion(close=True)
        root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    root.after(100, refresh)
    root.mainloop()


def main(argv=None, *, defaults=None, runtime_class=LiveInference):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='172.28.150.213')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--prompt', default='把盘子放入栏中')
    parser.add_argument('--output', type=Path, default=ROOT/'.work/live-inference')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--duration', type=float, default=15)
    parser.add_argument('--inference-hz', type=float, default=0., help='Maximum inference request rate; zero means no pacing')
    parser.add_argument('--policy-label', default='VLA')
    parser.add_argument('--log-directory', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Send model joint and gripper actions to the followers')
    mode.add_argument('--preview', action='store_false', dest='execute', help='Read-only camera and model-action preview')
    parser.set_defaults(execute=False)
    parser.add_argument('--trajectory-speed-deg-s', type=float, default=10.,
                        help='Joint speed limit in degrees/s. Use 0 for model timing with smooth transitions. Gripper limits still apply.')
    parser.add_argument('--execution-rows',type=int,default=25,help='Committed consecutive model rows before switching to a newer prediction')
    parser.add_argument('--output-hz',type=float,default=50.,help='Synchronized whole-vector interpolation output frequency')
    parser.add_argument('--auto-home', action=argparse.BooleanOptionalAction, default=True,
                        help='Home both follower joints before starting policy inference; default enabled')
    parser.add_argument('--home-speed-ratio', type=int, default=5, help='SDK homing speed percentage')
    if defaults:
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if not np.isfinite(args.trajectory_speed_deg_s) or args.trajectory_speed_deg_s < 0:
        parser.error('--trajectory-speed-deg-s must be finite and nonnegative')
    if args.inference_hz < 0:
        parser.error('--inference-hz must be nonnegative')
    args.log_file = configure_logging(args.output, args.log_directory)
    try:
        runtime = runtime_class(args)
    except Exception:
        LOG.exception('startup_failed')
        raise
    try:
        if args.headless:
            deadline = time.monotonic()+args.duration
            while True:
                if runtime.control:
                    control = runtime.control.snapshot()
                    if any(arm.get('error') for arm in control['arms'].values()):
                        raise RuntimeError(control_message(control))
                if time.monotonic() >= deadline:
                    break
                time.sleep(.2)
            print('SOURCES', json.dumps(runtime.session.monitor.snapshot()['sources'], ensure_ascii=True), flush=True)
            if runtime.count == 0:
                raise RuntimeError('No synchronized real hardware inference completed: '+runtime.error)
        else:
            show_preview(runtime)
    except Exception:
        LOG.exception('deployment_failed')
        raise
    finally:
        runtime.close()


if __name__ == '__main__':
    main()
