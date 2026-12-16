"""启动 PiPER 数据采集和回放。"""

from pathlib import Path
import sys


def main():
    sys.dont_write_bytecode = True
    workspace = Path(__file__).resolve().parent
    sdk_dir = workspace.parent / "piper_sdk" if (workspace.parent / "piper_sdk" / "piper_sdk").is_dir() else (workspace / "piper_sdk")
    sys.path[:0] = [str(sdk_dir), str(workspace)]
    try:
        from piperx_toolkit.desktop import main as run_collector
    except ImportError as error:
        from tkinter import messagebox

        messagebox.showerror("PiPER 数据采集", str(error))
        return 1

    return run_collector(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
