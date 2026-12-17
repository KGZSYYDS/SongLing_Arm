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
    if control['mode'] == 'homing':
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

    def __init__(self, args):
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
        self.session = CaptureSession(EpisodeStore(self.output/'unused_recording_directory'),
                                      cameras, bindings,
                                      can_worker_target=self.control.can_worker if self.control else None)
        self.stop = threading.Event()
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


def show_preview(runtime):
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk()
    label = runtime.args.policy_label
    root.title(f'PiPER {label} 实时推理控制' if runtime.control else f'PiPER {label} 实时推理预览')
    root.geometry('1360x820')
    root.minsize(1100, 680)
    root.option_add('*Font', '{Microsoft YaHei UI} 10')
    speed = runtime.args.trajectory_speed_deg_s
    timing = f'{speed:g}°/s' if speed else '关节按模型帧率执行 · 夹爪限速保留'
    heading = (label+' · 双从臂 + 三相机 · 同步轨迹平滑 · '+timing if runtime.control
               else f'双从臂 + 三相机 · 实时 {label} 推理（只读预览）')
    ttk.Label(root, text=heading, font=('Microsoft YaHei UI', 15, 'bold')).pack(pady=8)
    server = ttk.Label(root)
    server.pack()
    ttk.Label(root, text=f'日志：{runtime.args.log_file}', wraplength=1300).pack()
    pictures = ttk.Frame(root)
    pictures.pack(fill='x', padx=10, pady=8)
    labels = {}
    for i, (name, title) in enumerate(zip(CAMERAS, ('前视 front', '左腕 left_wrist', '右腕 right_wrist'))):
        box = ttk.LabelFrame(pictures, text=title+' · '+runtime.settings[name])
        box.grid(row=0, column=i, sticky='nsew', padx=3)
        pictures.columnconfigure(i, weight=1)
        labels[name] = ttk.Label(box, text='等待画面', anchor='center')
        labels[name].pack(fill='both', expand=True)
    status = ttk.Label(root, text='连接设备中', foreground='#165d28', wraplength=1300)
    status.pack(fill='x', padx=14, pady=5)
    table = ttk.Treeview(root, columns=('axis', 'current', 'prediction', 'delta', 'sent'), show='headings', height=14)
    for key, title in zip(('axis', 'current', 'prediction', 'delta', 'sent'), ('关节 / 夹爪', '当前反馈（° / mm）', '同步平滑目标（° / mm）', '平滑目标 - 当前（° / mm）', '实际下发目标（° / mm）')):
        table.heading(key, text=title)
        table.column(key, width=220, anchor='center')
    for side in SIDES:
        for i in range(7):
            table.insert('', 'end', iid=f'{side}{i}', values=(f'{"左" if side=="left" else "右"}臂 {"夹爪" if i==6 else "J"+str(i+1)}', '—', '—', '—'))
    table.pack(fill='both', expand=True, padx=12, pady=5)
    footer = ttk.Label(root, text=('等待模型动作；停止或关窗后停发。' if runtime.control else '只返回预测动作，CAN 处于硬件监听模式。关闭窗口释放相机和 USB-CAN。'), foreground='#6b4b00', wraplength=1300)
    footer.pack(before=table, fill='x', padx=12, pady=7)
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
        server.configure(text=f'{runtime.server_name} {runtime.args.host}:{runtime.args.port}  |  指令：{runtime.args.prompt}')
        snapshot = runtime.session.monitor.snapshot()
        for name in CAMERAS:
            frame = snapshot['sample']['cameras'].get(name)
            if frame and frame.get('jpeg') and frame['jpeg'] is not previous.get(name):
                image = Image.open(BytesIO(frame['jpeg'])).convert('RGB')
                image.thumbnail((420, 265))
                photos[name] = ImageTk.PhotoImage(image)
                labels[name].configure(image=photos[name], text='')
                previous[name] = frame['jpeg']
        sources = snapshot['sources']
        health = '  |  '.join(f'{name}: {s["rate"]:.0f}Hz / {s["age_ms"]}ms'
                             +(f' {s["error"]}' if s['error'] and not (runtime.control and name in SIDES) else '')
                             for name, s in sources.items())
        control = runtime.control.snapshot() if runtime.control else None
        with runtime.lock:
            latest = runtime.latest
        if latest:
            report, actions, _ = latest
            state = np.asarray(report['state'])
            scale = np.asarray([180/np.pi]*6+[1000]+[180/np.pi]*6+[1000])
            trajectory = control.get('trajectory') if control else None
            selected = np.asarray(trajectory['target']) if trajectory and trajectory['target'] is not None else actions[0]
            current, target, delta = state*scale, selected*scale, (selected-state)*scale
            for side_index, side in enumerate(SIDES):
                for i in range(7):
                    k = side_index*7+i
                    table.set(f'{side}{i}', 'current', f'{current[k]:.3f}')
                    table.set(f'{side}{i}', 'prediction', f'{target[k]:.3f}')
                    table.set(f'{side}{i}', 'delta', f'{delta[k]:+.3f}')
            period = report.get('result_period_ms')
            interval = f'{period:.0f} ms' if period is not None else '—'
            text = f'已推理 {report["count"]} 次  |  请求 {report["request_ms"]:.0f} ms  |  推理周期 {interval}  |  输入最大时差 {report["max_input_skew_ms"]:.1f} ms\n'
        else:
            text = runtime.error+'\n'
        # Keep feedback live during homing/stopped periods without inference.
        with runtime.session.monitor.lock:
            for side in SIDES:
                joints = runtime.session.monitor.matcher.joints[side].samples
                grips = runtime.session.monitor.matcher.grippers[side].samples
                if joints and time.time()-joints[-1].timestamp < .25:
                    for i, angle in enumerate(joints[-1].axes):
                        table.set(f'{side}{i}', 'current', f'{angle:.3f}')
                if grips and time.time()-grips[-1].timestamp < .25:
                    table.set(f'{side}6', 'current', f'{grips[-1].value:.3f}')
        # Hardware errors and external-controller warnings must remain visible
        # even when no camera observation/inference has completed yet.
        if control:
            message = control_message(control)
            if message:
                text = message+'\n'
            states = []
            for side, arm in control['arms'].items():
                state = ARM_STATUS.get(arm['state'], '等待设备')
                if arm['state'] == 'homing' and 'home_error_deg' in arm:
                    state += f'（最大误差 {arm["home_error_deg"]:.2f}°）'
                states.append(f'{arm["label"]} {state} / {arm["sent_targets"]}次'
                              +(f' / {arm["warning"]}' if arm.get('warning') else ''))
                if arm.get('last_command') is not None:
                    sent = np.asarray(arm['last_command'])*np.r_[[180/np.pi]*6, 1000]
                    for i in range(7):
                        table.set(f'{side}{i}', 'sent', f'{sent[i]:.3f}')
            errors = any(arm.get('error') for arm in control['arms'].values())
            warnings = any(arm.get('warning') for arm in control['arms'].values())
            if not message and control.get('chunk_timing'):
                trajectory=control['trajectory']
                states.append(f'轨迹块 {trajectory["active_generation"]} / 帧 {trajectory["block_completed"]}/{trajectory["block_rows"]}')
            footer.configure(text=' | '.join(states),
                             foreground='#b42318' if errors else '#966000' if warnings else '#165d28')
            status.configure(foreground='#b42318' if errors else '#165d28')
            (runtime.output/'control_status.json').write_text(json.dumps(control, indent=2, ensure_ascii=False), encoding='utf-8')
        status.configure(text=text+health)
        if runtime.error and latest and not runtime.control:
            footer.configure(text=runtime.error)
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
