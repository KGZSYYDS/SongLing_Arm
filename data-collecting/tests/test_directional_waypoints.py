from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'data-collecting'),str(ROOT/'local/live-inference-deps')]
from piperx_toolkit.deploy.directional_waypoints import DirectionalWaypointSelector
from piperx_toolkit.deploy._vendor.pace import select_horizon


class DirectionalWaypointTests(unittest.TestCase):
    def setUp(self):
        self.selector=DirectionalWaypointSelector(threshold=1e6)
        self.actions=np.zeros((50,14))

    def test_each_joint_uses_its_own_first_turn_before_reversal(self):
        self.actions[:,0]=np.deg2rad(np.r_[np.arange(11),np.linspace(9,0,39)])
        self.actions[:,1]=np.deg2rad(np.r_[-np.arange(6),np.linspace(-4,0,44)])
        self.actions[:,2]=np.deg2rad(np.arange(50))
        plan=self.selector.select(self.actions,0)
        self.assertEqual(plan.indices[:3],(10,5,49))
        np.testing.assert_allclose(np.rad2deg(plan.target[:3]),[10,-5,49])

    def test_expired_turn_is_never_selected_and_gripper_is_not_advanced(self):
        self.actions[:,0]=np.deg2rad(np.r_[np.arange(6),np.linspace(4,-10,44)])
        self.actions[:,6]=np.linspace(.07,0,50)
        plan=self.selector.select(self.actions,8)
        self.assertTrue(all(i>=8 for i in plan.indices))
        self.assertEqual(plan.indices[0],49)
        self.assertEqual(plan.indices[6],8)
        self.assertEqual(plan.target[6],self.actions[8,6])

    def test_subprominence_noise_does_not_truncate_the_motion_segment(self):
        signal=np.r_[np.linspace(0,10,25),np.linspace(9.8,0,25)]
        signal[4:6]=[1.5,1.4]
        self.actions[:,0]=np.deg2rad(signal)
        self.assertEqual(self.selector.select(self.actions,0).indices[0],24)

    def test_real_pace_selects_low_speed_phase_boundary(self):
        x=np.arange(49)
        speed=.03*np.exp(-((x-8)/3)**2)+.03*np.exp(-((x-35)/4)**2)
        self.actions[:,0]=np.r_[0,np.cumsum(speed)]
        selector=DirectionalWaypointSelector(threshold=.05)
        plan=selector.select(self.actions,0)
        self.assertGreater(plan.phase_horizon,10)
        self.assertLess(plan.phase_horizon,30)
        self.assertTrue(all(i<plan.phase_horizon for i in plan.indices))
        self.assertEqual(plan.phase_horizon,select_horizon(self.actions,.05,config=selector.pace_config))

    def test_static_joint_and_last_future_row_remain_well_defined(self):
        self.actions[:,7]=.2
        plan=self.selector.select(self.actions,49)
        self.assertEqual(plan.phase_horizon,1)
        np.testing.assert_array_equal(plan.target,self.actions[49])
        self.assertEqual(plan.indices,(49,)*14)

    def test_nonfinite_predictions_and_empty_future_are_rejected(self):
        with self.assertRaises(ValueError):self.selector.select(self.actions,50)
        self.actions[1,1]=np.nan
        with self.assertRaises(ValueError):self.selector.select(self.actions,0)


if __name__=='__main__':unittest.main()
