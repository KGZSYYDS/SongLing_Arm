from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'data-collecting'),str(ROOT/'local/live-inference-deps')]
from piperx_toolkit.deploy.coherent_trajectory import CoherentTrajectory,peak_derivatives


class CoherentTrajectoryTests(unittest.TestCase):
    def test_act_finishes_a_close_without_separating_arms_or_reopening(self):
        for axis in (6, 13):
            actions = np.zeros((50, 14))
            actions[:, 0] = np.arange(50) * .001
            actions[:, 7] = -actions[:, 0]
            actions[:40, axis] = np.linspace(.044, .005, 40)
            actions[40:, axis] = .035
            runner = CoherentTrajectory(execution_rows=None, joint_speed_deg_s=0)
            runner.completed_steps = 6
            runner.offer(actions, generation=1, observed_step=0)
            runner.advance(0, actions[5])
            self.assertEqual((runner.start_row, runner.rows), (6, 34))
            np.testing.assert_allclose(runner.curve(runner.curve.x[1:])[:, axis], actions[6:40, axis])
            runner.offer(np.zeros_like(actions), generation=2, observed_step=6)
            last = runner.advance(2, actions[5])
            self.assertEqual((last.generation, last.source_row, last.completed_steps), (1, 39, 40))
            np.testing.assert_allclose(last.target, actions[39], atol=1e-12)
            self.assertEqual(runner.advance(.02, last.target).generation, 2)
            self.assertEqual(runner.start_row, 34)

    def test_act_extension_is_bounded_and_requires_sustained_closing(self):
        for condition, expected in (("closing", 37), ("opening", 25), ("flat", 25),
                                    ("other_release", 25), ("slow", 25), ("fixed", 25)):
            with self.subTest(condition=condition):
                actions = np.zeros((50, 14))
                actions[:, 13] = np.linspace(.055, .006, 50)
                if condition == "opening":
                    actions = actions[::-1]
                if condition == "flat":
                    actions[24:, 13] = .031
                if condition == "other_release":
                    actions[30:, 6] = .016
                runner = CoherentTrajectory(execution_rows=25 if condition == "fixed" else None,
                                            joint_speed_deg_s=0, gripper_speed_m_s=.02 if condition=="slow" else .1)
                runner.offer(actions, generation=1, observed_step=0)
                runner.advance(0, actions[0])
                self.assertEqual(runner.rows, expected)
                self.assertAlmostEqual(runner.curve(runner.curve.x[-1])[13], actions[expected-1, 13])

    def test_act_retimes_only_the_gripper_jump_and_preserves_targets(self):
        actions = np.zeros((50, 14))
        actions[:, 13] = np.linspace(.018, .030, 50)
        runner = CoherentTrajectory(execution_rows=None, joint_speed_deg_s=0)
        runner.offer(actions, generation=1, observed_step=0)
        runner.advance(0, np.zeros(14))
        self.assertLessEqual(peak_derivatives(runner.curve)[13], .1 + 1e-9)
        self.assertAlmostEqual(np.diff(runner.curve.x)[-1], 1/30, places=5)
        np.testing.assert_allclose(runner.curve(runner.curve.x[1:])[:, 13], actions[:25, 13])

    def test_act_stale_gripper_prefix_does_not_undo_previous_closure(self):
        runner = CoherentTrajectory(execution_rows=None, joint_speed_deg_s=0)
        previous = np.zeros((50,14))
        previous[:, 13] = .020
        runner.offer(previous, generation=1, observed_step=0)
        runner.advance(0, previous[0])
        runner.advance(2, previous[0])
        current = previous.copy()
        current[:, 13] = np.linspace(.026, .0015, 50)
        runner.offer(current, generation=2, observed_step=23)
        runner.advance(0, previous[0])
        self.assertTrue((np.diff(runner.curve(runner.curve.x)[:, 13]) <= 1e-10).all())
        self.assertAlmostEqual(runner.curve(runner.curve.x[-1])[13], current[runner.start_row+runner.rows-1, 13])

    def test_act_preserves_a_real_open_then_close_and_short_remaining_horizon(self):
        runner = CoherentTrajectory(execution_rows=None, joint_speed_deg_s=0)
        actions = np.zeros((50, 14))
        actions[:, 6] = .015
        runner.offer(actions, generation=1, observed_step=0)
        runner.advance(0, actions[0])
        runner.advance(2, actions[0])
        actions[25:, 6] = np.r_[np.linspace(.022, .04, 12), np.linspace(.04, .008, 13)]
        runner.offer(actions, generation=2, observed_step=0)
        runner.advance(0, actions[0])
        self.assertEqual((runner.start_row, runner.rows), (25, 25))
        np.testing.assert_allclose(runner.curve(runner.curve.x[1:])[:, 6], actions[25:, 6])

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

    def test_model_timing_blends_joint_boundaries_without_stretching_the_block(self):
        runner = CoherentTrajectory(joint_speed_deg_s=0)
        actions = np.zeros((50, 14))
        actions[:, 3] = np.deg2rad(17)
        actions[:, 10] = np.deg2rad(-12)
        anchor = np.zeros(14)
        for generation in (1, 2):
            runner.offer(actions, generation=generation, observed_step=runner.completed_steps)
            sample = runner.advance(.02, anchor)
            np.testing.assert_allclose(sample.target, anchor)
            self.assertAlmostEqual(runner.curve.x[-1], 25 / 30)
            self.assertLess(np.max(np.abs(np.rad2deg(runner.curve(.02) - anchor))), 1.)
            anchor = runner.advance(1, anchor).target.copy()
            np.testing.assert_allclose(anchor, actions[24])
            actions *= -1

    def test_stale_prefix_does_not_reverse_a_moving_joint(self):
        runner = CoherentTrajectory(joint_speed_deg_s=0)
        anchor = np.zeros(14)
        previous = np.zeros((50, 14))
        previous[:, 0] = np.deg2rad(-10.78)
        runner.offer(previous, generation=1, observed_step=0)
        runner.advance(0, anchor)
        runner.advance(1, anchor)
        actions = np.zeros_like(previous)
        actions[4:29, 0] = np.deg2rad(np.linspace(7.3, -29, 25))
        actions[:, 7] = -actions[:, 0]
        runner.offer(actions, generation=2, observed_step=21)
        runner.advance(.02, anchor)
        self.assertEqual(runner.start_row, 4)
        path = runner.curve(np.linspace(0, runner.curve.x[-1], 101))
        self.assertTrue((np.diff(path[:, 0]) <= 1e-12).all())
        self.assertTrue((np.diff(path[:, 7]) >= -1e-12).all())
        np.testing.assert_allclose(path[0], previous[24], atol=1e-12)
        np.testing.assert_allclose(path[-1], actions[28], atol=1e-12)

    def test_model_timing_preserves_a_deliberate_turn_and_stationary_axes(self):
        runner = CoherentTrajectory(joint_speed_deg_s=0)
        actions = np.zeros((50, 14))
        actions[:25, 0] = np.deg2rad(np.r_[np.linspace(0, 20, 11), [20] * 3, np.linspace(20, 0, 11)])
        runner.offer(actions, generation=1, observed_step=0)
        anchor = np.zeros(14)
        anchor[0] = np.deg2rad(-10)
        runner.advance(0, anchor)
        path = runner.curve(runner.curve.x)
        np.testing.assert_allclose(path[:, 1:], 0.)
        self.assertAlmostEqual(np.rad2deg(path[:, 0].max()), 20.)
        self.assertAlmostEqual(path[-1, 0], 0.)

    def test_model_timing_reaches_an_early_hold_before_continuing(self):
        runner = CoherentTrajectory(joint_speed_deg_s=0)
        actions = np.zeros((50, 14))
        actions[:12, 0] = np.deg2rad(12.)
        actions[12:25, 0] = np.deg2rad(np.linspace(12., 24., 13))
        runner.offer(actions, generation=1, observed_step=0)
        runner.advance(0, np.zeros(14))
        self.assertAlmostEqual(np.rad2deg(runner.curve(runner.curve.x[12])[0]), 12.)

    def test_model_timing_keeps_gripper_knots_and_speed_limit(self):
        runner = CoherentTrajectory(joint_speed_deg_s=0)
        actions = self.make_grasp()
        runner.offer(actions, generation=1, observed_step=0)
        runner.advance(0, actions[0])
        self.assertLessEqual(max(peak_derivatives(runner.curve)[[6, 13]]), .1 + 1e-8)
        np.testing.assert_allclose(runner.curve(runner.curve.x[1:])[:, [6, 13]],
                                   actions[:25, [6, 13]], atol=1e-12)
        until_closed = np.linspace(0., runner.curve.x[6], 100)
        np.testing.assert_allclose(runner.curve(until_closed)[:, [0, 7]], 0., atol=1e-12)

    def test_invalid_joint_speed_does_not_enable_model_timing(self):
        for value in (-1., np.inf, np.nan):
            with self.subTest(speed=value), self.assertRaises(ValueError):
                CoherentTrajectory(joint_speed_deg_s=value)

    def test_finished_block_holds_endpoint_without_repeating_the_old_sequence(self):
        runner=CoherentTrajectory(execution_rows=2);actions=np.zeros((50,14));actions[:,0]=.1
        runner.offer(actions,generation=1,observed_step=0);runner.advance(0,np.zeros(14))
        runner.advance(100,np.zeros(14));last=runner.advance(100,np.zeros(14))
        self.assertEqual(last.completed_steps,2)
        np.testing.assert_allclose(last.target,actions[1])


if __name__=='__main__':unittest.main()
