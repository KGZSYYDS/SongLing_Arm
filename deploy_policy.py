"""启动 PiPER 双从臂 VLA 模型部署。"""

from contextlib import ExitStack, contextmanager
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


LOG = logging.getLogger('piper.deployment')
IML_ROOT = 'YK/songling_pi05_20261215'
CHECKPOINT = 'models/pi05_piper_full/songling_full_15000/14999'
PROMPT = '将盘子移动到中央'


class DeploymentAlreadyRunning(RuntimeError):
    pass


@contextmanager
def deployment_lock(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise DeploymentAlreadyRunning('部署窗口已运行，请使用现有窗口，或关闭后再启动。') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def deployment_args(argv):
    args = list(argv)
    if '--execute' not in args and '--preview' not in args:
        args.insert(0, '--execute')
    return args


def check_model(metadata):
    if not (metadata.get('config') == 'pi05_piper_full'
            and metadata.get('checkpoint', '').endswith(f'/{IML_ROOT}/{CHECKPOINT}')
            and metadata.get('device') == 'gpu' and metadata.get('action_horizon') == 50
            and metadata.get('joint_unit') == 'radian' and metadata.get('gripper_unit') == 'meter'):
        raise ValueError('IML 服务与 π0.5 全参数 15000 步模型不匹配')


@contextmanager
def iml_service():
    env = os.environ.copy()
    askpass = Path.home()/'.ssh/iml-askpass.cmd'
    if askpass.is_file():
        env.update(SSH_ASKPASS=str(askpass), SSH_ASKPASS_REQUIRE='force', DISPLAY='local')
    command = (
        f'cd {IML_ROOT}/vla_15k_20261222 && '
        'export PIPER_MANAGED_SSH=1 PIPER_TASK_ID=songling-arm-20261215 '
        'PI05_TOKENIZER="$PWD/../models/pretrained/paligemma_tokenizer.model" '
        'XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.83 '
        'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 && '
        'exec ../../songling_inference/.venv/bin/python -IBu scripts/serve_policy.py '
        f'--config pi05_piper_full --checkpoint ../{CHECKPOINT} --host 127.0.0.1 --port 8015'
    )
    ssh = ['ssh.exe', '-T', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no',
           '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=12',
           '-o', 'ServerAliveInterval=12', '-o', 'ServerAliveCountMax=3',
           '-L', '127.0.0.1:18015:127.0.0.1:8015', 'iml', command]
    with subprocess.Popen(ssh, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW) as process:
        try:
            yield process
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                process.terminate()


def main():
    sys.dont_write_bytecode = True
    from piper_debug import SONGLING_PYTHON

    launcher = Path(__file__).resolve()
    if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
        return subprocess.run([str(SONGLING_PYTHON), '-B', str(launcher), *sys.argv[1:]]).returncode

    workspace = launcher.parent
    try:
        with deployment_lock(workspace/'.work/policy-control.lock'), ExitStack() as services:
            sys.path.insert(0, str(workspace/'data-collecting/scripts'))
            import live_inference_windows as live

            class IMLInference(live.LiveInference):
                server_name = 'IML GPU'

                def __init__(self, args, process):
                    self.process = process
                    self.listening = threading.Event()
                    self.verified = threading.Event()
                    super().__init__(args, can_worker_target=self.can_worker)

                def watch_service(self):
                    for raw in self.process.stdout:
                        if b'server listening on 127.0.0.1:8015' in raw:
                            LOG.info('IML service listening')
                            self.listening.set()
                    if not self.stop.is_set():
                        self.error = 'IML 服务已退出，请检查 SSH 和 GPU'
                        self.stop_motion(close=True)
                        LOG.error(self.error)

                def run(self):
                    self.error = '正在加载 IML 模型，等待现场推理'
                    threading.Thread(target=self.watch_service, daemon=True).start()
                    deadline = time.monotonic() + 180
                    while not self.stop.is_set():
                        if self.process.poll() is not None or time.monotonic() >= deadline:
                            self.error = 'IML 启动失败，请检查 SSH、GPU 和部署日志'
                            LOG.error(self.error)
                            return
                        if self.listening.wait(.05):
                            return super().run()

                def can_worker(self, port, arms, requests, args, monitor, stop):
                    # Cameras can start during loading. Only a verified model may trigger homing.
                    while not stop.is_set():
                        if self.verified.wait(.05):
                            if not stop.is_set():
                                self.control.can_worker(port, arms, requests, args, monitor, stop)
                            return

                def validate_server_metadata(self, metadata):
                    check_model(metadata)
                    if self.process.poll() is not None:
                        raise RuntimeError('IML 服务已退出')
                    metadata['checkpoint'] = CHECKPOINT
                    self.verified.set()
                    self.error = '等待现场画面和双臂反馈'

                def connect_model(self):
                    return live.connect(f'ws://{self.args.host}:{self.args.port}', proxy=None,
                                        compression=None, open_timeout=5, close_timeout=1)

                def read_prediction(self, ws, stamp):
                    from piperx_toolkit.deploy.windows_policy_control import MAX_INFERENCE_LATENCY
                    if not self.count:
                        self.error = '正在处理现场画面'
                    result = super().read_prediction(ws, stamp)
                    if self.control and time.time()-stamp > MAX_INFERENCE_LATENCY:
                        LOG.warning('discarding stale IML prediction age_ms=%.1f', (time.time()-stamp)*1000)
                        self.error = '预测已过期，等待新结果'
                        return None
                    return result

            def start(args):
                if (args.host is None) != (args.port is None):
                    raise ValueError('独立服务需要同时指定 --host 和 --port')
                if args.host is not None:
                    return live.LiveInference(args)
                args.host, args.port = '127.0.0.1', 18015
                args.policy_label = 'π0.5 · 15000 步'
                try:
                    process = services.enter_context(iml_service())
                except Exception as exc:
                    if not args.headless:
                        from tkinter import messagebox
                        messagebox.showerror('模型启动失败，未打开机械臂',
                                             f'{exc}\n日志保存在 {args.log_file}')
                    raise
                return IMLInference(args, process)

            return live.main(deployment_args(sys.argv[1:]), runtime_class=start, defaults={
                'host': None, 'port': None, 'prompt': PROMPT, 'trajectory_speed_deg_s': 0.,
            })
    except DeploymentAlreadyRunning as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
