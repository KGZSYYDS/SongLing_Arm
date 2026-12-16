"""Launch the independent ACT deployment with the shared follower control lock."""
import importlib.util
from pathlib import Path
import subprocess
import sys


def main():
    sys.dont_write_bytecode = True
    from piper_debug import SONGLING_PYTHON
    from deploy_policy import DeploymentAlreadyRunning, _run_forwarded, deployment_args, deployment_lock

    script = Path(__file__).resolve()
    if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
        return _run_forwarded([str(SONGLING_PYTHON), "-B", str(script), *sys.argv[1:]])
    try:
        with deployment_lock(script.parent / ".work/policy-control.lock"):
            spec = importlib.util.spec_from_file_location("songling_act_live", script.parent / "deploy/windows/live_inference_act.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.main(deployment_args(sys.argv[1:]))
    except DeploymentAlreadyRunning as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
