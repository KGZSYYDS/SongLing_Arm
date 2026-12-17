"""启动 PiPER 数据采集和回放。"""

from pathlib import Path
import subprocess
import sys


def main():
    sys.dont_write_bytecode = True
    launcher = Path(__file__).resolve()
    if sys.platform == "win32":
        from piper_debug import SONGLING_PYTHON

        if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
            return subprocess.run([str(SONGLING_PYTHON), "-B", str(launcher), *sys.argv[1:]]).returncode

    workspace = launcher.parent
    toolkit = workspace / "data-collecting"
    sys.path[:0] = [str(workspace / "piper_sdk"), str(toolkit)]
    try:
        from piperx_toolkit.desktop import main as run_collector
    except ImportError as error:
        from tkinter import messagebox

        messagebox.showerror("PiPER 数据采集", str(error))
        return 1

    return run_collector(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
