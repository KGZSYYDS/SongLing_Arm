"""启动 PiPER 双从臂 VLA 模型部署。"""

from pathlib import Path
from contextlib import contextmanager
import signal
import subprocess
import sys


def _run_forwarded(cmd: list[str]) -> int:
    """Spawn target interpreter and forward termination signals so cancel never orphans the child."""
    proc = subprocess.Popen(cmd)

    def _forward_stop(_signum, _frame):
        if proc.poll() is None:
            proc.terminate()

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGTERM, _forward_stop)
        signal.signal(signal.SIGINT, _forward_stop)
        return proc.wait()
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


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


def main():
    sys.dont_write_bytecode = True
    from piper_debug import SONGLING_PYTHON

    launcher = Path(__file__).resolve()
    if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
        return _run_forwarded([str(SONGLING_PYTHON), '-B', str(launcher), *sys.argv[1:]])

    workspace = launcher.parent
    try:
        with deployment_lock(workspace/'.work/policy-control.lock'):
            sys.path.insert(0, str(workspace/'deploy/windows'))
            from live_inference_windows import main as run_deployment
            sys.argv = [str(launcher), *deployment_args(sys.argv[1:])]
            return run_deployment()
    except DeploymentAlreadyRunning as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
