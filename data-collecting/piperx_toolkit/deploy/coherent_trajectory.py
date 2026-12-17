"""A single ordered, retimed trajectory for both arms and both grippers.

Predictions are latest-only pending work. A committed prefix is never replaced
mid-motion. All 14 channels share knot times and one execution cursor, so a
future arm pose cannot be combined with an earlier gripper command.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

JOINT_AXES = (*range(6), *range(7, 13))
GRIPPER_AXES = (6, 13)


def interval_peaks(curve):
    """Maximum absolute speed per interval and channel, including interior extrema."""
    a,b,c,_ = curve.c
    h = np.diff(curve.x)[:,None]
    left = np.abs(c)
    right = np.abs(3*a*h*h+2*b*h+c)
    vertex = np.divide(-b,3*a,out=np.zeros_like(b),where=np.abs(a)>1e-15)
    interior = np.where((vertex>0)&(vertex<h),np.abs(3*a*vertex**2+2*b*vertex+c),0.)
    return np.maximum(np.maximum(left,right),interior)


def peak_derivatives(curve):
    return interval_peaks(curve).max(axis=0)


def grasp_rows(actions, rows):
    """Continue an ongoing grasp only until closure levels off or reverses."""
    widths = np.maximum(0., actions[:rows + 12, GRIPPER_AXES]) * 1000
    if len(widths) <= rows:
        return len(widths)
    end = rows
    for width in widths.T:
        recent = width[rows - 5:rows]
        if recent[0] - recent[-1] < 1.5 or np.any(np.diff(recent) > .1):
            continue
        tail = width[rows - 1:]
        turns = np.flatnonzero(np.diff(tail) >= 0)
        last = int(turns[0]) if turns.size else len(tail) - 1
        if tail[0] - tail[last] >= 2 and width[0] - tail[last] >= 6:
            end = max(end, rows + last)
    # Do not extend a close past the other gripper's release.
    if end > rows:
        extra = widths[rows - 1:end]
        if np.any(extra - np.minimum.accumulate(extra, axis=0) > 2):
            return rows
    return end


def join_gripper_predictions(points):
    """Join a one-way grip motion at the previous command, preserving its endpoint."""
    for axis in GRIPPER_AXES:
        anchor = points[0, axis]
        width = points[1:, axis]
        gap = anchor - width[0]
        net = width[-1] - width[0]
        if abs(gap) < .002 or abs(net) < .002 or gap * net <= 0:
            continue
        travel = np.abs(np.diff(width, prepend=width[0])).cumsum()
        # Extra travel is twice the reversed distance. Preserve deliberate turns.
        if travel[-1] - abs(net) <= .002:
            width[:] = anchor + (width[-1] - anchor) * travel / travel[-1]


def join_joint_predictions(points):
    """Join absolute predictions to the last command, keeping the new endpoint."""
    joints = points[:, JOINT_AXES]
    anchor, predicted = joints[0], joints[1:]
    gap = anchor - predicted[0]
    travel = np.abs(np.diff(predicted, axis=0, prepend=predicted[:1]))
    # Distribute a stale prefix's offset over the predicted travel. If travel
    # cannot close the gap, spread the remainder over the whole block.
    travel += np.maximum(0., np.abs(gap) - travel.sum(axis=0)) / len(predicted)
    progress = travel.cumsum(axis=0)
    np.divide(progress, progress[-1], out=progress, where=progress[-1] > 0)
    # A prediction already ahead must not wait for a later motion to catch up.
    stale = gap * (predicted[-1] - predicted[0]) > 0
    t = np.minimum(1., np.arange(1, len(predicted) + 1)[:, None] / min(len(predicted), 12))
    progress = np.where(stale, progress, t * t * (3 - 2 * t))
    lower, upper = joints.min(axis=0), joints.max(axis=0)
    predicted[:] = np.clip(predicted + gap * (1 - progress), lower, upper)
    # Preserve holds so withdrawal cannot leak into a preceding grasp.
    for _ in range(2):
        left, mid, right = joints[:-2], joints[1:-1], joints[2:]
        mid[:] = np.where((mid == left) | (mid == right), mid, (left + 2 * mid + right) / 4)
    points[:, JOINT_AXES] = joints


@dataclass(frozen=True)
class TrajectorySample:
    target: np.ndarray
    generation: int
    source_row: int
    completed_steps: int
    activated: bool


class CoherentTrajectory:
    def __init__(self, *, execution_rows=25, fps=30., joint_speed_deg_s=10., gripper_speed_m_s=.1):
        # ACT opts in with None. Explicit row counts and VLA keep fixed prefixes.
        self.adaptive = execution_rows is None
        if self.adaptive:
            execution_rows = 25
        if (not 1 <= execution_rows <= 50 or not np.isfinite(joint_speed_deg_s)
                or joint_speed_deg_s < 0 or gripper_speed_m_s <= 0):
            raise ValueError('Invalid trajectory timing configuration')
        self.execution_rows=execution_rows
        self.fps=fps
        self.joint_speed = np.deg2rad(joint_speed_deg_s) if joint_speed_deg_s else np.inf
        self.gripper_speed=gripper_speed_m_s
        self.reset()

    def reset(self):
        self.pending=None
        self.curve=None
        self.target=None
        self.generation=0
        self.completed_steps=0
        self.time=0.
        self.block_completed=0
        self.start_row=0
        self.rows=0
        self.last_activation=None

    def offer(self, actions, *, generation, observed_step):
        values=np.asarray(actions,dtype=np.float64)
        if values.shape!=(50,14) or not np.isfinite(values).all():
            raise ValueError('Expected finite (50,14) actions')
        self.pending=(values.copy(),generation,int(observed_step))

    def _plan(self, anchor, values):
        points = np.vstack((anchor, values))
        if np.isinf(self.joint_speed):
            join_joint_predictions(points)
        if self.adaptive and self.target is not None:
            join_gripper_predictions(points)
        limits = np.full(14, self.joint_speed)
        limits[list(GRIPPER_AXES)] = self.gripper_speed
        durations = np.maximum(1 / self.fps, (np.abs(np.diff(points, axis=0)) / limits).max(axis=1))
        # Stretch only overloaded intervals. Changing a knot time also changes its
        # neighbours' slopes, so recheck the final curve against all speed limits.
        retries = 3 if self.adaptive else 0
        for attempt in range(retries + 1):
            times = np.r_[0., np.cumsum(durations)]
            curve = PchipInterpolator(times, points, axis=0, extrapolate=False)
            ratios = (interval_peaks(curve) / limits).max(axis=1)
            stretch = ratios.max()
            if stretch <= 1:
                return curve
            if attempt == retries or stretch <= 1.000001:
                break
            durations *= np.maximum(1., ratios)
        return PchipInterpolator(times * stretch, points, axis=0, extrapolate=False)

    def _activate(self, anchor):
        if self.pending is None:return False
        actions,generation,observed_step=self.pending
        self.pending=None
        start=max(0,self.completed_steps-observed_step)
        if start>=len(actions):return False
        remaining = actions[start:]
        rows = grasp_rows(remaining, self.execution_rows) if self.adaptive else self.execution_rows
        values = remaining[:rows]
        curve = self._plan(anchor, values)
        if rows > self.execution_rows and curve.x[-1] > 1.5:
            values = remaining[:self.execution_rows]
            curve = self._plan(anchor, values)
        self.curve=curve
        self.target=np.asarray(anchor,dtype=np.float64).copy()
        self.generation=generation
        self.time=0.
        self.block_completed=0
        self.start_row=start
        self.rows=len(values)
        self.last_activation=dict(generation=generation,start_row=start,rows=self.rows,
                                  raw_left_grip_max_mm=float(1000 * values[:, 6].max()),
                                  raw_right_grip_max_mm=float(1000 * values[:, 13].max()),
                                  extended_rows=max(0, self.rows-self.execution_rows),
                                  raw_left_grip_min_mm=float(1000 * values[:, 6].min()),
                                  raw_right_grip_min_mm=float(1000 * values[:, 13].min()),
                                  duration_s=float(curve.x[-1]),peak_joint_speed_deg_s=float(
                                      np.rad2deg(np.max(peak_derivatives(curve)[list(JOINT_AXES)]))))
        return True

    def advance(self, dt, anchor):
        activated=False
        if self.curve is None:
            if not self._activate(np.asarray(anchor,dtype=np.float64)):return None
            activated=True
        elif self.time>=self.curve.x[-1]:
            if self._activate(self.target):activated=True
        if not activated:
            self.time=min(self.time+max(0.,dt),float(self.curve.x[-1]))
        self.target=np.asarray(self.curve(self.time),dtype=np.float64)
        completed=int(np.searchsorted(self.curve.x[1:],self.time+1e-10,side='right'))
        self.completed_steps+=completed-self.block_completed
        self.block_completed=completed
        row=self.start_row+min(max(completed-1,0),self.rows-1)
        return TrajectorySample(self.target.copy(),self.generation,row,self.completed_steps,activated)

    def snapshot(self):
        return dict(active_generation=self.generation,pending_generation=self.pending[1] if self.pending else None,
                    completed_steps=self.completed_steps,block_completed=self.block_completed,block_rows=self.rows,
                    phase_seconds=self.time,duration_seconds=float(self.curve.x[-1]) if self.curve is not None else 0.,
                    target=self.target.tolist() if self.target is not None else None,
                    activation=self.last_activation)
