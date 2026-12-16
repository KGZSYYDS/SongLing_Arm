"""Compatibility shim redirecting `data-collecting/piperx_toolkit` to top-level `piperx_toolkit`."""
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
_REAL_PKG = _REPO / "piperx_toolkit"
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
__path__ = [str(_REAL_PKG)]
__file__ = str(_REAL_PKG / "__init__.py")
exec(compile((_REAL_PKG / "__init__.py").read_text(encoding="utf-8"), __file__, "exec"), globals())
