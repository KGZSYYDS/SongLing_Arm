"""Compatibility shim forwarding `vla/scripts/export_apxinf_safetensors.py` -> `policies/openpi/scripts/export_apxinf_safetensors.py`."""
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
_TARGET = _REPO / "policies/openpi/scripts/export_apxinf_safetensors.py"
for _p in (str(_TARGET.parent), str(_REPO), str(_REPO.parent / 'piper_sdk'), str(_REPO / 'piper_sdk')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
__file__ = str(_TARGET)
exec(compile(_TARGET.read_text(encoding="utf-8"), str(_TARGET), "exec"), globals())
