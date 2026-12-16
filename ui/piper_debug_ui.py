"""Compatibility alias -> `tools.ui.piper_debug_ui`."""
import sys
from tools.ui import piper_debug_ui as _target

sys.modules[__name__] = _target
