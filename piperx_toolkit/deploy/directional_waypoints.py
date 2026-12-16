"""PACE phase boundaries plus per-joint directional waypoints for PiPER.

PACE's original selector is vendored under its MIT license. Within its selected
phase, each joint uses its first prominent position extremum (the end of its
initial directional segment), or the phase endpoint. This is our execution-time
adaptation inspired by AWE's segment endpoints; it is not AWE retraining or RTC.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from piperx_toolkit.runtime.paths import find_repo_root
from ._vendor.pace import PaceConfig, select_horizon

ROOT = find_repo_root(__file__)
_CANONICAL_CALIBRATION = ROOT / 'policies/openpi/assets/pi05_piper_lora_30k/waypoint_execution.json'
CALIBRATION = _CANONICAL_CALIBRATION if _CANONICAL_CALIBRATION.exists() else ROOT / 'vla/assets/pi05_piper_lora_30k/waypoint_execution.json'
JOINT_AXES = (*range(6), *range(7, 13))


@dataclass(frozen=True)
class DirectionalWaypoint:
    target: np.ndarray
    indices: tuple[int, ...]
    reasons: tuple[str, ...]
    start_row: int
    phase_horizon: int

    def summary(self):
        return dict(target=self.target.tolist(), indices=list(self.indices), reasons=list(self.reasons),
                    start_row=self.start_row, phase_horizon=self.phase_horizon)


class DirectionalWaypointSelector:
    def __init__(self, *, threshold, turn_prominence_deg=.5, fps=30.):
        if not np.isfinite(turn_prominence_deg) or turn_prominence_deg <= 0:
            raise ValueError('Turn prominence must be positive')
        self.threshold = float(threshold)
        self.prominence = float(np.deg2rad(turn_prominence_deg))
        # Preserve the paper's approximate time windows when using 30, not 50 Hz.
        self.pace_config = PaceConfig(fps=fps, min_distance=6, smoothing_window=7, polynomial_order=3)

    @classmethod
    def from_calibration(cls, path=CALIBRATION, *, turn_prominence_deg=.5):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(threshold=data['threshold'], turn_prominence_deg=turn_prominence_deg, fps=data['fps'])

    def select(self, actions, start_row):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 14 or not np.isfinite(actions).all():
            raise ValueError('Expected finite (time,14) absolute actions')
        if not 0 <= start_row < len(actions):
            raise ValueError('No future actions remain')
        future = actions[start_row:]
        horizon = max(1, select_horizon(future, self.threshold, max_horizon=len(future), config=self.pace_config))
        phase = future[:horizon]
        target = future[0].copy()
        indices = [start_row]*14
        reasons = ['current_gripper']*14
        for axis in JOINT_AXES:
            values = phase[:, axis]
            peaks = find_peaks(values, prominence=self.prominence)[0]
            troughs = find_peaks(-values, prominence=self.prominence)[0]
            extrema = np.sort(np.r_[peaks, troughs])
            index = int(extrema[0]) if len(extrema) else len(phase)-1
            target[axis] = phase[index, axis]
            indices[axis] = start_row+index
            reasons[axis] = 'direction_turn' if len(extrema) else 'phase_endpoint'
        # Grippers use the time-aligned current action, not a future closing event.
        return DirectionalWaypoint(target, tuple(indices), tuple(reasons), start_row, horizon)
