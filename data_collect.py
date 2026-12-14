"""启动 PiPER 数据采集和回放。"""

from pathlib import Path
import sys


def main():
    sys.dont_write_bytecode = True
    workspace = Path(__file__).resolve().parent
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
