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


def peak_derivatives(curve):
    """Exact absolute derivative maximum of each cubic polynomial channel."""
    a,b,c,_ = curve.c
    h = np.diff(curve.x)[:,None]
    left = np.abs(c)
    right = np.abs(3*a*h*h+2*b*h+c)
    vertex = np.divide(-b,3*a,out=np.zeros_like(b),where=np.abs(a)>1e-15)
    interior = np.where((vertex>0)&(vertex<h),np.abs(3*a*vertex**2+2*b*vertex+c),0.)
    return np.max(np.maximum(np.maximum(left,right),interior),axis=0)


@dataclass(frozen=True)
class TrajectorySample:
    target: np.ndarray
    generation: int
    source_row: int
    completed_steps: int
    activated: bool


class CoherentTrajectory:
    def __init__(self, *, execution_rows=25, fps=30., joint_speed_deg_s=10., gripper_speed_m_s=.1):
        if not 1<=execution_rows<=50 or joint_speed_deg_s<=0 or gripper_speed_m_s<=0:
            raise ValueError('Invalid trajectory timing configuration')
        self.execution_rows=execution_rows
        self.fps=fps
        self.joint_speed=float(np.deg2rad(joint_speed_deg_s))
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

    def _activate(self, anchor):
        if self.pending is None:return False
        actions,generation,observed_step=self.pending
        self.pending=None
        start=max(0,self.completed_steps-observed_step)
        if start>=len(actions):return False
        values=actions[start:start+self.execution_rows]
        points=np.vstack((anchor,values))
        delta=np.abs(np.diff(points,axis=0))
        durations=np.maximum(1/self.fps,np.maximum(
            np.max(delta[:,JOINT_AXES],axis=1)/self.joint_speed,
            np.max(delta[:,GRIPPER_AXES],axis=1)/self.gripper_speed))
        times=np.r_[0,np.cumsum(durations)]
        curve=PchipInterpolator(times,points,axis=0,extrapolate=False)
        peaks=peak_derivatives(curve)
        stretch=max(1.,float(np.max(peaks[list(JOINT_AXES)])/self.joint_speed),
                    float(np.max(peaks[list(GRIPPER_AXES)])/self.gripper_speed))
        if stretch>1:
            times=times*stretch
            curve=PchipInterpolator(times,points,axis=0,extrapolate=False)
        self.curve=curve
        self.target=np.asarray(anchor,dtype=np.float64).copy()
        self.generation=generation
        self.time=0.
        self.block_completed=0
        self.start_row=start
        self.rows=len(values)
        self.last_activation=dict(generation=generation,start_row=start,rows=self.rows,
                                  duration_s=float(times[-1]),peak_joint_speed_deg_s=float(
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
