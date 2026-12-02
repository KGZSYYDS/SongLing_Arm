"""在 Windows 上启动 PiPER V3 调试台。"""

from pathlib import Path
import subprocess
import sys


SONGLING_PYTHON = Path(r"D:\conda\envs\songling\python.exe")


def main():
    if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
        launcher = Path(__file__).resolve()
        return subprocess.run([str(SONGLING_PYTHON), "-B", str(launcher), *sys.argv[1:]]).returncode

    sys.dont_write_bytecode = True
    try:
        from ui.piper_debug_ui import main as run_ui
    except ImportError as error:
        from tkinter import messagebox

        messagebox.showerror(
            "PiPER 调试台",
            f"无法加载调试台：{error}\n请使用已安装项目依赖的 songling 环境。",
        )
        return 1
    return run_ui()


if __name__ == "__main__":
    raise SystemExit(main())
