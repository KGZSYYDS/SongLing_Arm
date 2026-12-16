"""Compatibility shim redirecting legacy `vla/packages/openpi-client` to `policies/openpi/packages/openpi-client`."""
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[5]
_REAL_SRC = _REPO / "policies" / "openpi" / "packages" / "openpi-client" / "src"
_REAL_PKG = _REAL_SRC / "openpi_client"
if str(_REAL_SRC) not in sys.path:
    sys.path.insert(0, str(_REAL_SRC))
__path__ = [str(_REAL_PKG)]
__file__ = str(_REAL_PKG / "__init__.py")
exec(compile((_REAL_PKG / "__init__.py").read_text(encoding="utf-8"), __file__, "exec"), globals())
