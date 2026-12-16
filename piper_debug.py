"""在 Windows 上启动 PiPER V3 调试台。"""

from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".work" / "songling-env.txt"
# A local Conda prefix can be shared by the debug, capture and deployment launchers.
env_dir = ENV_FILE.read_text(encoding="utf-8-sig").strip() if ENV_FILE.is_file() else ""
SONGLING_PYTHON = PROJECT_ROOT / (env_dir or ".work/songling") / "python.exe"


def main():
    if SONGLING_PYTHON.is_file() and Path(sys.prefix).resolve() != SONGLING_PYTHON.parent.resolve():
        launcher = Path(__file__).resolve()
        return subprocess.run([str(SONGLING_PYTHON), "-B", str(launcher), *sys.argv[1:]]).returncode

    sys.dont_write_bytecode = True
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    if str(PROJECT_ROOT / "piper_sdk") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "piper_sdk"))
    try:
        from tools.ui.piper_debug_ui import main as run_ui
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
