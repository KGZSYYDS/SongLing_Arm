from pathlib import Path
import sys
import threading
import time
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'piper_sdk'),str(ROOT/'data-collecting'),str(ROOT/'local/live-inference-deps')]
import numpy as np
from piperx_toolkit.deploy.windows_policy_control import (OutputGate, WindowsPolicyControl, policy_target,
                                                        target_frames, validate_controller_status)
from deploy_policy import deployment_args
from deploy_policy import deployment_lock


class WindowsPolicyControlTests(unittest.TestCase):
    def setUp(self):
        self.measured=np.r_[np.deg2rad([-10,30,-45,20,-10,0]),.04]
        self.limits=[(-150,150),(0,180),(-170,0),(-89,89),(-89,89),(-170,170)]

    def prime_sample(self,control,now=None):
        now=time.perf_counter() if now is None else now
        for side in ('left','right'):
            info=control.telemetry.setdefault(side,dict(state='waiting',error=None,sent_targets=0))
            info.update(measured=self.measured.tolist(),measured_at=now,motor_enabled=[True]*6)
        point=control.policy_sample('left',now)
        self.assertIsNotNone(point)
        return point[0]

    def test_standby_and_can_modes_match_verified_debugger(self):
        for mode in (0, 1):
            validate_controller_status(bytes([mode, 0, 0, 0, 0, 0, 0, 0]), 'left')
        for status in (bytes([2, 0, 0, 0, 0, 0, 0, 0]),
                       bytes([0, 1, 0, 0, 0, 0, 0, 0]),
                       bytes([1, 0, 0, 0, 0, 0, 1, 0])):
            with self.assertRaises(RuntimeError):
                validate_controller_status(status, 'left')

    def test_external_controller_only_warns_and_absence_is_not_required(self):
        control=WindowsPolicyControl()
        control.telemetry['left']=dict(state='waiting',error=None)
        control.submit_prediction(np.zeros((50,14)),time.time())
        token=self.prime_sample(control)
        sent=[]
        for latest,now,present in (({}, 1., False), ({0x155:(1.,bytes(8))}, 1.01, True),
                                   ({0x155:(1.,bytes(8))}, 2., False)):
            control.observe_external_control('left',latest,now)
            info=control.snapshot()['arms']['left']
            self.assertEqual(info['external_control_present'],present)
            self.assertEqual(bool(info['warning']),present)
            self.assertIsNone(info['error'])
            self.assertTrue(control.write_prediction(lambda a,p:sent.append(a),[(0x155,b'')],token))
        self.assertEqual(sent,[0x155]*3)

    def test_can_worker_sends_from_standby_with_or_without_external_controller(self):
        from itertools import cycle
        from struct import pack
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        import piperx_toolkit.deploy.windows_policy_control as module
        for external,initially_enabled in ((False,True),(True,True),(False,False),(True,False)):
            with self.subTest(external_controller=external,initially_enabled=initially_enabled):
                stop=threading.Event();clock=[0.];sent=[];enabled=[initially_enabled]*6
                frames=[(0x2A1,bytes(8))]
                # Actual failing startup feedback: J2 below zero, J3 above zero.
                # SDK target handling must still initialize and transmit.
                q=[round(x*1000) for x in [-10,-2.636,2.455,20,-10,0]]
                frames += [(a,pack('>ii',*q[i*2:i*2+2])) for i,a in enumerate((0x2A5,0x2A6,0x2A7))]
                frames += [(0x2A8,pack('>iHBB',40000,0,0,0))]
                frames += [(a,bytes([0,0,0,0,0,64,0,0])) for a in range(0x261,0x267)]
                frames += [(0x473,pack('>Bhh',i,round(hi*10),round(lo*10))+bytes(3))
                           for i,(lo,hi) in enumerate(self.limits,1)]
                if external:frames.append((0x155,bytes(8)))
                stream=cycle(frames)
                class Bus:
                    def read(self):
                        clock[0]+=.002
                        control.telemetry['right']['measured_at']=clock[0]
                        if clock[0]>3:stop.set()
                        address,payload=next(stream)
                        if 0x261<=address<=0x266:
                            payload=bytes([0,0,0,0,0,64 if enabled[address-0x261] else 0,0,0])
                        return 'rx',address,payload,0,0,False,False
                    def send(self,address,payload):
                        sent.append((address,payload))
                        if address==0x471:enabled[payload[0]-1]=True
                        if address==0x155:stop.set()
                    def set_listening(self,value):pass
                    def close(self):pass
                class DirectReceiver:
                    def __init__(self,bus,stop):self.bus=bus
                    def __enter__(self):return self
                    def __exit__(self,*_):pass
                    def read(self):return self.bus.read(),clock[0],time.time()
                control=WindowsPolicyControl()
                control.telemetry['right']=dict(measured=self.measured.tolist(),measured_at=0.,motor_enabled=[True]*6)
                control.submit_prediction(np.tile(np.r_[self.measured,self.measured],(50,1)),time.time())
                with patch.object(module,'adapter_on_port',return_value=(0,object())), \
                     patch.object(module,'CandleBus',return_value=Bus()) as bus_factory, \
                     patch.object(module,'CANReceiver',DirectReceiver), \
                     patch.object(module,'control_time',side_effect=lambda:clock[0]):
                    control.can_worker('test',{'left':(0,0)},None,
                                       SimpleNamespace(max_joint_span_ms=35),Mock(),stop)
                self.assertFalse(bus_factory.call_args.kwargs['listening'])
                self.assertIn(0x155,[a for a,p in sent])
                self.assertEqual(control.telemetry['left']['sent_targets'],1)
                self.assertIsNone(control.telemetry['left']['error'])
                self.assertTrue(control.gate.enabled)
                enables=[p for a,p in sent if a==0x471]
                self.assertEqual(len(enables),0 if initially_enabled else 6)
                for axis,payload in enumerate(enables,1):
                    self.assertEqual(payload[:2],bytes([axis,2]))

    def run_right_startup(self, *, feedback=True, recover=False, interrupt_after_home=False):
        from contextlib import nullcontext
        from itertools import cycle
        from struct import pack
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import piperx_toolkit.deploy.windows_policy_control as module

        control = WindowsPolicyControl(auto_home=True)
        if interrupt_after_home:
            control.telemetry['left'] = {}
            control.mark_homed('left', control.home_generation)
        stop = threading.Event()
        now = 0.
        frames = [(a, bytes(8)) for a in (0x2B1, 0x2B5, 0x2B6, 0x2B7, 0x2B8)]
        frames += [(a, bytes([0]*5 + [64, 0, 0])) for a in range(0x261, 0x267)]
        stream = cycle(frames)
        replies, queries, axis4_times = [], [], []

        def send(address, payload):
            if address != 0x472:
                return
            axis = payload[0]
            queries.append(axis)
            if axis == 4:
                axis4_times.append(now)
                if not recover or len(axis4_times) == 1:
                    return
            replies.append((0x473, pack('>Bhh3x', axis, 900, -900)))

        def read():
            nonlocal now
            now += .005
            homed = control.telemetry['right'].get('homed')
            if now > 9 or (homed and not interrupt_after_home):
                stop.set()
            if not feedback:
                return None, now, now
            address, payload = replies.pop(0) if replies else next(stream)
            # One motor stays silent while the gripper drops out intermittently.
            if homed and interrupt_after_home and (address == 0x261 or (address == 0x2B8 and int(now) % 2)):
                return None, now, now
            return ('rx', address, payload, 0, 0, False, False), now, now

        bus = Mock()
        bus.send.side_effect = send
        with patch.object(module, 'adapter_on_port', return_value=(0, object())), \
             patch.object(module, 'CandleBus', return_value=bus), \
             patch.object(module, 'CANReceiver', return_value=nullcontext(SimpleNamespace(read=read))), \
             patch.object(module, 'control_time', lambda: now):
            args = SimpleNamespace(max_joint_span_ms=35)
            control.can_worker('test', {'right': (16, 16)}, None, args, Mock(), stop)
        for first, second in zip(axis4_times, axis4_times[1:]):
            self.assertAlmostEqual(second - first, 1., delta=.01)
        if not recover:
            self.assertGreaterEqual(now, 5.)
            self.assertFalse(control.gate.enabled)
            self.assertEqual(bus.send.call_count, len(queries))
        return control.telemetry['right'], queries

    def test_left_usb_disconnect_identifies_arm_and_stops_output(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import piperx_toolkit.deploy.windows_policy_control as module

        control = WindowsPolicyControl(auto_home=True)
        with patch.object(module, 'adapter_on_port', side_effect=RuntimeError('USB-CAN · 2:1 已断开')), \
             patch.object(module, 'CandleBus') as bus, self.assertLogs('piper.deployment', level='ERROR'):
            control.can_worker('2:1', {'left': (0, 0)}, None, SimpleNamespace(max_joint_span_ms=35),
                               Mock(), threading.Event())
        bus.assert_not_called()
        self.assertFalse(control.gate.enabled)
        for text in ('左臂', '2:1', '0x2A5', '已断开'):
            self.assertIn(text, control.telemetry['left']['error'])

    def test_right_startup_without_can_feedback_stops_before_transmitting(self):
        with self.assertLogs('piper.deployment', level='ERROR'):
            info, queries = self.run_right_startup(feedback=False)
        self.assertEqual(queries, [])
        self.assertIn('右臂', info['error'])
        self.assertIn('CAN', info['error'])

    def test_missing_limit_retries_only_the_missing_axis_then_stops(self):
        with self.assertLogs('piper.deployment', level='ERROR'):
            info, queries = self.run_right_startup()
        self.assertEqual(queries, [1, 2, 3, 4, 5, 6, 4, 4])
        for text in ('右臂', '限位', '5/6', '4'):
            self.assertIn(text, info['error'])

    def test_missing_limit_recovered_on_retry_allows_homing(self):
        info, queries = self.run_right_startup(recover=True)
        self.assertEqual(queries, [1, 2, 3, 4, 5, 6, 4])
        self.assertIsNone(info['error'])
        self.assertTrue(info['homed'])

    def test_feedback_timeout_while_waiting_for_first_prediction(self):
        with self.assertLogs('piper.deployment', level='ERROR'):
            info, _ = self.run_right_startup(recover=True, interrupt_after_home=True)
        self.assertTrue(info['homed'])
        self.assertIn('反馈', info['error'])
        self.assertIn('超时', info['error'])
        self.assertEqual(info['sent_targets'], 0)

    def test_usb_receiver_keeps_draining_while_output_gate_is_held(self):
        from piperx_toolkit.deploy.windows_policy_control import CANReceiver
        stop=threading.Event();input_ready=threading.Event();drained=threading.Event()
        class Bus:
            def read(self):
                if not input_ready.wait(.01):return None
                input_ready.clear();drained.set()
                return ('rx',0x2A1,bytes(8),0,0,False,False)
        gate=OutputGate()
        with CANReceiver(Bus(),stop) as receiver:
            with gate.lock:
                input_ready.set()
                self.assertTrue(drained.wait(1),'USB feedback was blocked by output gate')
            frame,received_at,received_wall=receiver.read()
            self.assertEqual(frame[1],0x2A1)
            self.assertLessEqual(received_at,time.perf_counter())
            self.assertLessEqual(received_wall,time.time())

    def test_dual_usb_initialization_is_serialized(self):
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        import piperx_toolkit.deploy.windows_policy_control as module
        first_entered=threading.Event();release=threading.Event();second_entered=threading.Event()
        stops=[threading.Event(),threading.Event()]
        class Receiver:
            def __init__(self,bus,stop):self.stop=stop
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def read(self):
                self.stop.set()
                return None,time.perf_counter(),time.time()
        def open_bus(index,**kwargs):
            if index==0:
                first_entered.set();release.wait(2)
            else:second_entered.set()
            return SimpleNamespace(close=Mock())
        control=WindowsPolicyControl()
        args=SimpleNamespace(max_joint_span_ms=35)
        workers=[threading.Thread(target=control.can_worker,
                                  args=(str(i),{side:(0,0)},None,args,Mock(),stops[i]))
                 for i,side in enumerate(('left','right'))]
        with patch.object(module,'adapter_on_port',side_effect=lambda port:(int(port),object())), \
             patch.object(module,'CandleBus',side_effect=open_bus), \
             patch.object(module,'CANReceiver',Receiver):
            workers[0].start();self.assertTrue(first_entered.wait(1))
            workers[1].start();self.assertFalse(second_entered.wait(.03))
            release.set()
            for worker in workers:worker.join(2)
        self.assertTrue(second_entered.is_set())
        self.assertTrue(all(not worker.is_alive() for worker in workers))

    def test_valid_absolute_model_action_is_preserved_without_relative_limits(self):
        desired=np.r_[np.deg2rad([80,100,-120,-50,60,90]),.065]
        command=policy_target(desired,self.measured,self.limits)
        np.testing.assert_allclose(command,desired,atol=1e-14)

    def test_only_hardware_ranges_clip_model_actions(self):
        desired=np.r_[np.deg2rad([200,-10,10,-120,120,-200]),.09]
        command=policy_target(desired,self.measured,self.limits)
        np.testing.assert_allclose(np.rad2deg(command[:6]),[150,0,0,-89,89,-170])
        self.assertEqual(command[6],.070)
        desired[6]=-.003
        self.assertEqual(policy_target(desired,self.measured,self.limits)[6],0)

    def test_out_of_range_initial_feedback_does_not_reject_valid_targets(self):
        measured=self.measured.copy()
        measured[1:3]=np.deg2rad([-2.636,2.455])
        np.testing.assert_allclose(policy_target(self.measured,measured,self.limits),self.measured)

    def test_requested_joint_bounds_match_sdk_target_limit_calculation(self):
        from types import SimpleNamespace
        from piper_sdk.interface.piper_interface_v2 import C_PiperInterface_V2
        sdk=SimpleNamespace(_start_sdk_joint_limit=True,
                            GetSDKJointLimitParam=lambda name:np.deg2rad(self.limits[int(name[1:])-1]))
        desired=np.r_[np.deg2rad([200,-10,10,-120,120,-200]),.04]
        result=policy_target(desired,self.measured,self.limits)
        expected=[C_PiperInterface_V2._CalJointSDKLimit(sdk,round(np.rad2deg(a)*1000),f'j{i}')
                  for i,a in enumerate(desired[:6],1)]
        np.testing.assert_array_equal(np.rint(np.rad2deg(result[:6])*1000).astype(int),expected)

    def test_large_valid_feedback_motion_is_not_a_debug_fault(self):
        moved=self.measured.copy();moved[0]+=np.deg2rad(60)
        np.testing.assert_allclose(policy_target(moved,moved,self.limits),moved)

    def test_sdk_units_offsets_and_gripper_output(self):
        from struct import unpack
        frames=target_frames(self.measured,16)
        self.assertEqual([a for a,_ in frames],[0x161,0x165,0x166,0x167,0x169])
        self.assertEqual(frames[0][1],bytes([1,1,5,0,0,0,0,0]))
        self.assertEqual(unpack('>ii',frames[1][1]),(-10000,30000))
        self.assertEqual(frames[-1][0],0x169)
        self.assertEqual(unpack('>iHBB',frames[-1][1]),(40000,1000,1,0))

    def test_closed_page_rejects_delayed_prediction_and_resume(self):
        control=WindowsPolicyControl()
        control.stop_output(close=True)
        self.assertFalse(control.submit_prediction(np.zeros((50,14)),time.time()))
        with self.assertRaises(RuntimeError):control.start_output()
        self.assertFalse(control.gate.write(lambda *_:self.fail('sent after close'),[(0x155,b'')]))

    def test_stop_flushes_predictions_and_does_not_send_any_shutdown_frame(self):
        control=WindowsPolicyControl()
        self.assertTrue(control.submit_prediction(np.zeros((50,14)),time.time()))
        sent=[]
        control.gate.write(lambda a,p:sent.append((a,p)),[(0x155,b'1')])
        control.stop_output(close=True)
        self.assertIsNone(control.packet)
        self.assertEqual(sent,[(0x155,b'1')])
        self.assertLessEqual(control.snapshot()['last_write_at'],control.snapshot()['stopped_at'])

    def test_stop_is_a_barrier_for_an_inflight_writer(self):
        gate=OutputGate();entered=threading.Event();release=threading.Event();stopped=threading.Event();sent=[]
        def writer(a,p):
            entered.set();release.wait(2);sent.append(a)
        worker=threading.Thread(target=lambda:gate.write(writer,[(1,b'a'),(2,b'b')]))
        worker.start();self.assertTrue(entered.wait(1))
        closer=threading.Thread(target=lambda:(gate.stop(close=True),stopped.set()))
        closer.start();self.assertFalse(stopped.wait(.03))
        release.set();worker.join(2);closer.join(2)
        self.assertTrue(stopped.is_set());self.assertEqual(sent,[1,2])
        self.assertFalse(gate.write(writer,[(3,b'c')]))
        self.assertEqual(sent,[1,2])

    def test_stale_predictions_are_rejected_and_debug_timers_are_absent(self):
        control=WindowsPolicyControl()
        control.observation_not_before=time.time()-.1
        self.assertFalse(control.submit_prediction(np.zeros((50,14)),time.time()-1))
        self.assertNotIn('max_seconds',control.snapshot())
        self.assertNotIn('max_total_excursion_deg',control.snapshot())
        self.assertTrue(control.snapshot()['gripper_output'])

    def test_resume_waits_for_a_new_prediction(self):
        control=WindowsPolicyControl()
        control.submit_prediction(np.zeros((50,14)),time.time())
        control.stop_output();control.start_output()
        self.assertIsNone(control.packet)
        self.assertTrue(control.snapshot()['enabled'])

    def test_inflight_old_packet_cannot_reappear_after_stop_resume(self):
        control=WindowsPolicyControl()
        control.submit_prediction(np.zeros((50,14)),time.time())
        generation=self.prime_sample(control)
        sent=[]
        control.stop_output();control.start_output()
        self.assertFalse(control.write_prediction(lambda a,p:sent.append(a),[(0x155,b'')],generation))
        control.submit_prediction(np.zeros((50,14)),time.time())
        new_token=self.prime_sample(control)
        self.assertFalse(control.write_prediction(lambda a,p:sent.append(a),[(0x155,b'')],generation))
        self.assertEqual(sent,[])
        self.assertTrue(control.write_prediction(lambda a,p:sent.append(a),[(0x155,b'')],new_token))
        self.assertEqual(sent,[0x155])

    def test_nonfinite_feedback_blocks_output(self):
        measured=self.measured.copy();measured[0]=np.nan
        with self.assertRaises(ValueError):policy_target(self.measured,measured,self.limits)

    def test_fatal_hardware_error_cannot_be_resumed(self):
        control=WindowsPolicyControl()
        control.telemetry['left']=dict(state='error',error='USB disconnected',sent_targets=0)
        control.stop_output()
        with self.assertRaises(RuntimeError):control.start_output()

    def test_both_arms_must_consume_one_shared_sample_before_time_advances(self):
        control=WindowsPolicyControl()
        control.submit_prediction(np.zeros((50,14)),time.time())
        now=time.perf_counter();token=self.prime_sample(control,now)
        self.assertTrue(control.write_prediction(lambda *_:None,[(1,b'')],token,side='left'))
        self.assertIsNone(control.policy_sample('left',now+.1))
        self.assertEqual(control.policy_sample('right',now+.1)[0],token)
        self.assertTrue(control.write_prediction(lambda *_:None,[(1,b'')],token,side='right'))
        self.assertGreater(control.policy_sample('left',now+.1)[0],token)

    def test_act_feedback_gap_cancels_a_half_sent_sample_and_queued_actions(self):
        control = WindowsPolicyControl(execution_rows=None, trajectory_speed_deg_s=0)
        actions = np.tile(np.r_[self.measured, self.measured], (50, 1))
        control.submit_prediction(actions, time.time())
        now = time.perf_counter()
        token = self.prime_sample(control, now)
        self.assertTrue(control.write_prediction(lambda *_: None, [(1, b'')], token, side='left'))
        stale = time.time() - .01
        control.submit_prediction(actions, stale)
        self.assertIsNone(control.policy_sample('right', now+.36))
        self.assertIsNone(control.trajectory.pending)
        self.assertIsNone(control.cached_sample)
        self.assertFalse(control.write_prediction(lambda *_: self.fail('late write'), [(1, b'')], token))
        self.assertFalse(control.submit_prediction(actions, stale))
        self.assertTrue(control.submit_prediction(actions, time.time()))
        self.assertGreater(self.prime_sample(control), token)

    def test_new_prediction_does_not_preempt_committed_arm_and_gripper_motion(self):
        control=WindowsPolicyControl()
        actions=np.tile(np.r_[self.measured,self.measured],(50,1))
        control.submit_prediction(actions,time.time())
        token=self.prime_sample(control)
        active=control.cached_sample[1].generation
        sent=[]
        actions[:,0]+=.5;actions[:,6]=0
        control.submit_prediction(actions,time.time())
        self.assertGreater(control.generation,active)
        self.assertEqual(control.cached_sample[1].generation,active)
        self.assertTrue(control.write_prediction(lambda a,p:sent.append(a),[(0x155,b'')],token))
        self.assertEqual(control.snapshot()['trajectory_speed_deg_s'],10)
        self.assertTrue(control.snapshot()['high_follow'])

    def test_first_delayed_inference_does_not_skip_unexecuted_gripper_actions(self):
        from unittest.mock import patch
        import piperx_toolkit.deploy.windows_policy_control as module
        control=WindowsPolicyControl()
        actions=np.repeat(np.arange(50)[:,None],14,axis=1)
        with patch.object(module.time,'time',return_value=100.3), \
             patch.object(module,'control_time',return_value=10.):
            self.assertTrue(control.submit_prediction(actions,100.))
        self.prime_sample(control,now=10.)
        self.assertEqual(control.trajectory.start_row,0)
        np.testing.assert_allclose(control.trajectory.curve(control.trajectory.curve.x[1]),actions[0])

    def test_auto_home_blocks_inference_and_late_predictions_until_both_arms_finish(self):
        control=WindowsPolicyControl(auto_home=True)
        self.assertFalse(control.inference_allowed())
        self.assertFalse(control.submit_prediction(np.zeros((50,14)),time.time()))
        control.telemetry={'left':{},'right':{}}
        generation=control.home_generation
        control.mark_homed('left',generation)
        self.assertFalse(control.inference_allowed())
        old_observation=time.time()-.01
        control.mark_homed('right',generation)
        self.assertTrue(control.inference_allowed())
        self.assertEqual(control.homing['state'],'completed')
        self.assertFalse(control.submit_prediction(np.zeros((50,14)),old_observation))
        self.assertTrue(control.submit_prediction(np.zeros((50,14)),time.time()))

    def test_manual_home_discards_model_chunk_and_stays_stopped_after_completion(self):
        control=WindowsPolicyControl()
        control.submit_prediction(np.zeros((50,14)),time.time())
        previous_generation=control.generation
        control.request_home()
        self.assertIsNone(control.packet)
        self.assertFalse(control.write_prediction(lambda *_:self.fail('model during homing'),[(1,b'')],previous_generation))
        with self.assertRaises(RuntimeError):control.start_output()
        control.telemetry={'left':{},'right':{}}
        generation=control.home_generation
        control.mark_homed('left',generation);control.mark_homed('right',generation)
        self.assertFalse(control.gate.enabled)
        self.assertFalse(control.inference_allowed())
        control.start_output()
        self.assertTrue(control.inference_allowed())

    def test_stop_cancels_homing_and_invalidates_all_pending_home_writes(self):
        control=WindowsPolicyControl(auto_home=True)
        generation=control.home_generation
        sent=[]
        self.assertTrue(control.write_homing(lambda a,p:sent.append(a),[(1,b'')],generation))
        control.stop_output(close=True)
        self.assertEqual(control.homing['state'],'cancelled')
        self.assertFalse(control.write_homing(lambda a,p:sent.append(a),[(2,b'')],generation))
        control.telemetry={'left':{},'right':{}}
        control.mark_homed('left',generation);control.mark_homed('right',generation)
        self.assertFalse(control.inference_allowed())
        self.assertEqual(sent,[1])

    def test_resume_rejects_inflight_prediction_from_before_resume(self):
        control=WindowsPolicyControl()
        captured=time.time()-.01
        control.stop_output();control.start_output()
        self.assertFalse(control.submit_prediction(np.zeros((50,14)),captured))

    def test_cancelled_startup_home_is_completed_before_resumed_inference(self):
        control=WindowsPolicyControl(auto_home=True)
        generation=control.home_generation
        control.stop_output()
        control.start_output()
        self.assertEqual(control.mode,'homing')
        self.assertGreater(control.home_generation,generation)
        self.assertFalse(control.inference_allowed())

    def test_root_launcher_defaults_to_execution_and_keeps_explicit_preview(self):
        self.assertEqual(deployment_args([]),['--execute'])
        self.assertEqual(deployment_args(['--preview']),['--preview'])
        self.assertEqual(deployment_args(['--execute']),['--execute'])
        self.assertEqual(deployment_args(['--host','127.0.0.1']),['--execute','--host','127.0.0.1'])

    def test_vla_checks_model_before_opening_control_and_sends_no_dummy_input(self):
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        import deploy_policy

        with patch.object(sys, 'path', [str(ROOT/'data-collecting/scripts'), *sys.path]):
            import live_inference_windows as live
            def logs(finished):
                yield b'server listening on 127.0.0.1:8015'
                finished.wait(3)

            process = Mock()
            process.poll.return_value = None
            session = Mock()
            session.stopped = True
            connection = Mock()
            connection.recv.return_value = live.msgpack_numpy.packb({'device': 'cpu'})
            with (patch('piper_debug.SONGLING_PYTHON', Path(sys.prefix)/'python.exe'),
                  patch.object(deploy_policy, 'deployment_lock'),
                  patch.object(deploy_policy, 'iml_service', return_value=nullcontext(process)),
                  patch.object(live, 'connect', return_value=nullcontext(connection)),
                  patch.object(live, 'load_device_settings', return_value={}),
                  patch.object(live.CaptureApp, 'assignments', return_value=(
                      dict.fromkeys(live.CAMERAS), {'left': ('a', 0, 0), 'right': ('b', 16, 16)})),
                  patch.object(live, 'CaptureSession', return_value=session),
                  patch.object(live, 'EpisodeStore'),
                  patch.object(live, 'configure_logging'),
                  patch.object(live, 'LatestArtifactWriter'),
                  patch('piperx_toolkit.deploy.windows_policy_control.WindowsPolicyControl') as controller,
                  patch.object(live.LiveInference, 'retry_model', lambda runtime: runtime.stop.set()),
                  patch.object(live.LiveInference, 'close'),
                  patch.object(live, 'show_preview') as show):
                def inspect(runtime):
                    runtime.worker.join(2)
                    self.assertFalse(runtime.worker.is_alive())
                    self.assertIn('不匹配', runtime.error)
                    self.assertFalse(runtime.verified.is_set())

                show.side_effect = inspect
                for flag in (['--port', '8001'], ['--host', 'localhost']):
                    with (patch.object(sys, 'argv', ['deploy_policy.py', *flag]),
                          self.assertLogs('piper.deployment', level='ERROR'),
                          self.assertRaisesRegex(ValueError, '--host')):
                        deploy_policy.main()
                    controller.assert_not_called()
                for flags in ([], ['--preview']):
                    finished = threading.Event()
                    process.stdout = logs(finished)
                    with (patch.object(sys, 'argv', ['deploy_policy.py', *flags]),
                          self.assertLogs('piper.deployment', level='ERROR')):
                        deploy_policy.main()
                    finished.set()
                    controller.return_value.can_worker.assert_not_called()
                    connection.send.assert_not_called()
                    args = show.call_args.args[0].args
                    self.assertEqual(args.execute, not flags)
                    self.assertEqual((args.host, args.port), ('127.0.0.1', 18015))
                    self.assertEqual(args.prompt, '将盘子移动到中央')
                    self.assertEqual(args.trajectory_speed_deg_s, 0)
                    self.assertTrue(args.auto_home)
                    self.assertEqual(args.home_speed_ratio, 5)

    def test_prediction_plot_uses_input_baseline_for_both_arms(self):
        from unittest.mock import patch
        with patch.object(sys, 'path', [str(ROOT/'data-collecting/scripts'), *sys.path]):
            from live_inference_windows import prediction_deltas
        state = np.linspace(.01, .14, 14)
        actions = np.tile(state, (50, 1))
        actions[0, 1] += np.deg2rad(8)
        actions[-1, 13] -= .004
        delta = prediction_deltas(state, actions)
        expected = np.zeros((50, 2, 7))
        expected[0, 0, 1] = 8
        expected[-1, 1, 6] = -4
        np.testing.assert_allclose(delta, expected)

    def test_vla_rejects_wrong_checkpoint_device_or_units(self):
        from deploy_policy import check_model
        metadata = dict(config='pi05_piper_full', device='gpu', action_horizon=50,
                        checkpoint='/YK/songling_pi05_20261215/models/pi05_piper_full/songling_full_15000/14999',
                        joint_unit='radian', gripper_unit='meter')
        check_model(metadata)
        for key, value in [('checkpoint', '4999'), ('device', 'cpu'), ('config', 'other'),
                           ('action_horizon', 25), ('joint_unit', 'degree'), ('gripper_unit', 'mm')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_model({**metadata, key: value})

    def test_deployment_joint_bytes_match_the_verified_debugger_backend(self):
        from unittest.mock import Mock
        from ui.piper_debug_core import Session,Profile
        for offset in [0,16]:
            profile=Profile('follower',offset,offset,0)
            session=Session(0,{profile.joint_ids[0]:profile})
            session.control_id=profile.joint_ids[0]
            session.log=Mock();session.bus=Mock()
            session.send_joint_target(profile,np.rad2deg(self.measured[:6]))
            actual=[call.args for call in session.bus.send.call_args_list]
            self.assertEqual(target_frames(self.measured,offset,include_gripper=False),actual)

    def test_second_process_cannot_claim_devices_until_first_releases_lock(self):
        import subprocess
        from tempfile import TemporaryDirectory
        code='import sys\nfrom pathlib import Path\nfrom deploy_policy import deployment_lock,DeploymentAlreadyRunning\ntry:\n with deployment_lock(Path(sys.argv[1])): pass\nexcept DeploymentAlreadyRunning:\n sys.exit(23)\n'
        with TemporaryDirectory() as directory:
            path=Path(directory)/'control.lock'
            with deployment_lock(path):
                result=subprocess.run([sys.executable,'-c',code,str(path)],cwd=ROOT,timeout=5,capture_output=True)
                self.assertEqual(result.returncode,23)
            result=subprocess.run([sys.executable,'-c',code,str(path)],cwd=ROOT,timeout=5,capture_output=True)
            self.assertEqual(result.returncode,0)


if __name__=='__main__':unittest.main()
