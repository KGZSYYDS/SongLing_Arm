from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'data-collecting'),str(ROOT/'.work/live-inference-deps')]
from piperx_toolkit.deploy.coherent_trajectory import CoherentTrajectory,peak_derivatives


class CoherentTrajectoryTests(unittest.TestCase):
    def make_grasp(self):
        actions=np.zeros((50,14));actions[:,6]=.07;actions[:,13]=.07
        actions[2:6,6]=np.linspace(.07,0,4);actions[6:,6]=0
        actions[6:16,0]=np.deg2rad(np.linspace(0,10,10));actions[16:,0]=np.deg2rad(10)
        actions[:,7]=actions[:,0]*2
        return actions

    def test_closure_finishes_before_withdrawal_on_the_shared_trajectory(self):
        actions=self.make_grasp();anchor=actions[0].copy()
        runner=CoherentTrajectory(execution_rows=25)
        runner.offer(actions,generation=1,observed_step=0)
        for _ in range(2000):
            sample=runner.advance(.02,anchor)
            if sample.target[0]>1e-6:self.assertLess(abs(sample.target[6]),1e-9)
            self.assertGreaterEqual(sample.target[6],-1e-12)
            self.assertLessEqual(sample.target[6],.07+1e-12)
            self.assertAlmostEqual(sample.target[7],2*sample.target[0],places=9)
            if sample.completed_steps>=25:break
        self.assertEqual(sample.completed_steps,25)

    def test_pending_replan_cannot_interrupt_the_grasp_prefix(self):
        actions=self.make_grasp();runner=CoherentTrajectory(execution_rows=25)
        runner.offer(actions,generation=1,observed_step=0)
        sample=runner.advance(.02,actions[0]);new=actions.copy();new[:,0]=1
        runner.offer(new,generation=2,observed_step=0)
        while sample.completed_steps<25:
            sample=runner.advance(.02,actions[0])
            self.assertEqual(sample.generation,1)
        sample=runner.advance(.02,actions[0])
        self.assertEqual(sample.generation,2)
        self.assertEqual(runner.start_row,25)

    def test_first_inference_with_no_executed_frames_starts_at_row_zero(self):
        runner=CoherentTrajectory();actions=self.make_grasp()
        runner.offer(actions,generation=1,observed_step=0)
        sample=runner.advance(0,actions[0])
        self.assertEqual(sample.source_row,0)
        self.assertEqual(runner.start_row,0)

    def test_pchip_timing_bounds_joint_and_gripper_speed_without_changing_knots(self):
        actions=self.make_grasp();actions[0,0]=2.;actions[1,0]=-1.
        anchor=np.zeros(14);anchor[6]=.07;anchor[13]=.07
        runner=CoherentTrajectory(joint_speed_deg_s=10)
        runner.offer(actions,generation=1,observed_step=0);runner.advance(0,anchor)
        peaks=peak_derivatives(runner.curve)
        self.assertLessEqual(np.rad2deg(max(peaks[[*range(6),*range(7,13)]])),10+1e-8)
        self.assertLessEqual(max(peaks[[6,13]]),.1+1e-8)
        np.testing.assert_allclose(runner.curve(runner.curve.x[1:]),actions[:25],atol=1e-12)

    def test_latest_pending_prediction_replaces_only_pending_work(self):
        runner=CoherentTrajectory(execution_rows=1);actions=np.zeros((50,14))
        runner.offer(actions,generation=1,observed_step=0);runner.advance(0,np.zeros(14))
        runner.offer(actions,generation=2,observed_step=0)
        runner.offer(actions,generation=3,observed_step=0)
        runner.advance(1,np.zeros(14));sample=runner.advance(.02,np.zeros(14))
        self.assertEqual(sample.generation,3)

    def test_finished_block_holds_endpoint_without_repeating_the_old_sequence(self):
        runner=CoherentTrajectory(execution_rows=2);actions=np.zeros((50,14));actions[:,0]=.1
        runner.offer(actions,generation=1,observed_step=0);runner.advance(0,np.zeros(14))
        runner.advance(100,np.zeros(14));last=runner.advance(100,np.zeros(14))
        self.assertEqual(last.completed_steps,2)
        np.testing.assert_allclose(last.target,actions[1])


if __name__=='__main__':unittest.main()
