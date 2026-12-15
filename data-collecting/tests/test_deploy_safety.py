"""部署推理全链路安全隐患（P0-1 ~ P0-8 及关键 P1）故障注入回归测试。"""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (
    REPO_ROOT / "vla" / "src",
    REPO_ROOT / "vla" / "packages" / "openpi-client" / "src",
    REPO_ROOT / "data-collecting",
    REPO_ROOT,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy
from piperx_toolkit.deploy.policy_runner import PolicyRunner
from piperx_toolkit.env.cameras import CameraConfig, RealSenseCamera
from piperx_toolkit.env.dual_piper_env import DualPiperXEnv, DualPiperXEnvConfig
from piperx_toolkit.env.piper_arm import PiperArm, PiperArmConfig
from piperx_toolkit.utils.config import load_env_config


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class DeploySafetyFaultInjectionTests(unittest.TestCase):
    # --- P0-1: serve_policy_apxinf 强校验 norm_stats 与加载后 metadata ---
    def test_p0_1_serve_policy_apxinf_rejects_missing_or_identity_norm_stats(self):
        srv = _load_module("serve_policy_apxinf_test_mod", REPO_ROOT / "vla/scripts/serve_policy_apxinf.py")
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "model.safetensors").write_bytes(b"weights")
            (d / "config.json").write_text(json.dumps({"source_config": "pi05_piper_full", "action_horizon": 50}))
            (d / "paligemma_tokenizer.model").write_bytes(b"tok")
            # 1. 缺 norm_stats.json 必须拒绝
            with self.assertRaises(FileNotFoundError):
                srv.validate_model_dir(d)

            # 2. q99 <= q01 非法区间必须拒绝
            bad_stats = {
                "norm_stats": {
                    "state": {"q01": [0.0] * 14, "q99": [0.0] * 14},
                    "actions": {"q01": [0.0] * 14, "q99": [1.0] * 14},
                }
            }
            (d / "norm_stats.json").write_text(json.dumps(bad_stats))
            with self.assertRaisesRegex(ValueError, "区间非法"):
                srv.validate_model_dir(d)

            # 3. 合法 14 维分位数统计通过
            good_stats = {
                "norm_stats": {
                    "state": {"q01": [-1.0] * 14, "q99": [1.0] * 14},
                    "actions": {"q01": [-1.0] * 14, "q99": [1.0] * 14},
                }
            }
            (d / "norm_stats.json").write_text(json.dumps(good_stats))
            cfg, norm_p, tok_p, digests = srv.validate_model_dir(d)
            self.assertEqual(cfg["source_config"], "pi05_piper_full")
            self.assertEqual(norm_p, d / "norm_stats.json")
            self.assertEqual(tok_p, d / "paligemma_tokenizer.model")
            self.assertIn("norm_stats_sha256", digests)

            # 4. 缺少 source_config 拒绝启动
            (d / "config.json").write_text(json.dumps({"action_horizon": 50}))
            with self.assertRaisesRegex(ValueError, "source_config"):
                srv.validate_model_dir(d)

        # 5. 加载后 metadata 若退化为 Identity 必须拒绝启动
        with self.assertRaisesRegex(RuntimeError, "state_normalized"):
            srv.validate_loaded_policy_metadata(
                {"state_normalized": False, "normalization": {"state": "absent", "action": "identity/identity_missing_stats"}}
            )
        with self.assertRaisesRegex(RuntimeError, "Identity"):
            srv.validate_loaded_policy_metadata(
                {"state_normalized": True, "normalization": {"state": "quantile/resolved", "action": "identity/identity_missing_stats"}}
            )
        srv.validate_loaded_policy_metadata(
            {"state_normalized": True, "normalization": {"state": "quantile/resolved", "action": "quantile/resolved"}}
        )

    # --- P0-2: 先连不使能 -> 查模式/错误/干跑 -> 最后使能并确认双臂成功 ---
    def test_p0_2_preflight_order_and_mode_and_enable_checks(self):
        deploy = _load_module("deploy_bimanual_p02_mod", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual.py")
        args = deploy.build_parser().parse_args(
            ["--backend", "mock", "--camera-backend", "mock", "--execute", "--prompt", "move plate"]
        )
        env_cfg = deploy.build_env_config(args)
        # 绝不能在 connect 阶段抢跑使能
        self.assertFalse(env_cfg.enable_on_connect)
        self.assertEqual(args.hz, 30.0)
        self.assertEqual(args.gripper_unit, "meter")

        # ctrl_mode=None / 示教 / 未知模式 / 非零错误码均须被 guard_can_accept_motion 拦截
        arm = PiperArm(PiperArmConfig(name="left", can_name="can0", backend="mock"))
        arm.connected = True
        for bad_status in (
            SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=None, err_code=0)),
            SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=0x02, err_code=0)),
            SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=0x05, err_code=0)),
            SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=0x01, err_code=0x07)),
        ):
            arm.arm = SimpleNamespace(GetArmStatus=lambda s=bad_status: s)
            with self.assertRaises(RuntimeError):
                arm.guard_can_accept_motion()

        # 右臂使能失败时必须对左臂执行 safe_stop 并抛错
        env = DualPiperXEnv(env_cfg, auto_connect=False)
        env.connect()
        try:
            env.right_arm.config.enable_timeout_s = 0.05
            env.right_arm.arm.EnablePiper = lambda: False
            called = []
            orig_stop = env.left_arm.safe_stop
            env.left_arm.safe_stop = lambda: (called.append("left_safe_stop"), orig_stop())
            with self.assertRaisesRegex(RuntimeError, "right arm.*failed to enable"):
                env.enable_arms()
            self.assertEqual(called, ["left_safe_stop"])
        finally:
            env.close()

        # preflight_and_enable: 实机禁止 --allow-teaching-mode；首步位姿偏差过大拒绝使能
        sdk_args = deploy.build_parser().parse_args(
            ["--backend", "sdk", "--camera-backend", "mock", "--execute", "--allow-teaching-mode"]
        )
        with self.assertRaisesRegex(RuntimeError, "禁止使用 --allow-teaching-mode"):
            deploy.preflight_and_enable(env, policy=None, args=sdk_args)

        env2 = DualPiperXEnv(env_cfg, auto_connect=False)
        env2.connect()
        try:
            events = []
            orig_guard = env2.guard_can_accept_motion
            orig_enable = env2.enable_arms
            env2.guard_can_accept_motion = lambda: (events.append("guard"), orig_guard())
            env2.enable_arms = lambda: (events.append("enable"), orig_enable())

            class _FarPolicy:
                def predict(self, images, state):
                    events.append("dry_run_far")
                    out = state.copy()
                    out[0] += 1.2  # 超过默认 0.5 rad
                    return out

            with self.assertRaisesRegex(RuntimeError, "偏差过大"):
                deploy.preflight_and_enable(env2, _FarPolicy(), args)
            self.assertEqual(events, ["guard", "dry_run_far"])  # 绝不能走到 enable

            events.clear()

            class _ClosePolicy:
                def __init__(self):
                    self.action_queue = [np.zeros(14, dtype=np.float32)]

                def predict(self, images, state):
                    events.append("dry_run_ok")
                    return state.copy()

            p_ok = _ClosePolicy()
            enabled = deploy.preflight_and_enable(env2, p_ok, args)
            self.assertTrue(enabled)
            self.assertEqual(events, ["guard", "dry_run_ok", "guard", "enable"])
            self.assertEqual(len(p_ok.action_queue), 0)
        finally:
            env2.close()

    # --- P0-3: RealSense 首帧异常不再死锁 ---
    def test_p0_3_realsense_startup_error_does_not_deadlock(self):
        cam = RealSenseCamera(
            CameraConfig(name="front", backend="realsense", device="999999", width=8, height=6),
            threaded=True,
        )

        class _FailingPipeline:
            def __init__(self):
                self.stopped = False

            def start(self, cfg):
                return None

            def wait_for_frames(self, timeout_ms=1000):
                raise RuntimeError("simulated USB timeout on first frame")

            def stop(self):
                self.stopped = True

        fake_pipe = _FailingPipeline()
        fake_rs = SimpleNamespace(
            pipeline=lambda: fake_pipe,
            config=lambda: SimpleNamespace(enable_device=lambda *a: None, enable_stream=lambda *a: None),
            stream=SimpleNamespace(color=1),
            format=SimpleNamespace(bgr8=2),
        )
        result: dict[str, object] = {}

        def _run_connect():
            try:
                with mock.patch("piperx_toolkit.env.cameras.load_realsense", return_value=fake_rs):
                    cam.connect()
            except Exception as exc:
                result["exc"] = exc

        t = threading.Thread(target=_run_connect, daemon=True)
        t.start()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive(), "RealSenseCamera.connect() deadlocked on startup error!")
        self.assertIsInstance(result.get("exc"), RuntimeError)
        self.assertTrue(fake_pipe.stopped)

    # --- P0-4: 分臂独立清理 & 中途连接失败自动回滚 ---
    def test_p0_4_env_close_and_connect_rollback_are_per_arm_isolated(self):
        cfg = DualPiperXEnvConfig(backend="mock", camera_backend="mock")
        env = DualPiperXEnv(cfg, auto_connect=False)
        env.connect()
        right_disconnected = []
        env.left_arm.disconnect = mock.Mock(side_effect=RuntimeError("left USB unplugged"))
        orig_right_disconnect = env.right_arm.disconnect
        env.right_arm.disconnect = lambda: (right_disconnected.append(True), orig_right_disconnect())
        env.close()
        self.assertEqual(right_disconnected, [True])
        self.assertFalse(env.is_connected)

        # connect 中途失败必须回滚已打开的左臂
        env2 = DualPiperXEnv(cfg, auto_connect=False)
        env2.right_arm.connect = mock.Mock(side_effect=RuntimeError("right CAN down"))
        with self.assertRaisesRegex(RuntimeError, "right CAN down"):
            env2.connect()
        self.assertFalse(env2.left_arm.connected)

    # --- P0-5: CAN 过期时间戳、缺字段、V3 角度模式必须拒绝 ---
    def test_p0_5_piper_arm_rejects_stale_missing_and_angle_mode_feedback(self):
        arm = PiperArm(PiperArmConfig(name="left", can_name="can0", backend="mock", max_feedback_age_s=0.3))
        arm.connected = True

        # 1. 过期 CAN 时间戳
        stale_ts = time.time() - 2.0
        arm.arm = SimpleNamespace(
            GetArmJointMsgs=lambda: SimpleNamespace(
                time_stamp=stale_ts,
                joint_state=SimpleNamespace(joint_1=0, joint_2=0, joint_3=0, joint_4=0, joint_5=0, joint_6=0),
            ),
            GetArmGripperMsgs=lambda: SimpleNamespace(
                time_stamp=time.time(),
                gripper_state=SimpleNamespace(grippers_angle=10000),
            ),
            GetArmEndPoseMsgs=lambda: SimpleNamespace(end_pose=SimpleNamespace()),
            GetArmStatus=lambda: SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=1)),
        )
        with self.assertRaisesRegex(RuntimeError, "stale"):
            arm.read_state()

        # 2. 缺失 joint_6 字段不再静默回退 0.0
        now = time.time()
        arm.arm = SimpleNamespace(
            GetArmJointMsgs=lambda: SimpleNamespace(
                time_stamp=now,
                joint_state=SimpleNamespace(joint_1=0, joint_2=0, joint_3=0, joint_4=0, joint_5=0),
            ),
            GetArmGripperMsgs=lambda: SimpleNamespace(
                time_stamp=now,
                gripper_state=SimpleNamespace(grippers_angle=10000),
            ),
            GetArmEndPoseMsgs=lambda: SimpleNamespace(end_pose=SimpleNamespace()),
            GetArmStatus=lambda: SimpleNamespace(time_stamp=now, arm_status=SimpleNamespace(ctrl_mode=1)),
        )
        with self.assertRaisesRegex(RuntimeError, "joint_6"):
            arm.read_state()

        # 3. V3 夹爪处于角度模式 (mode=1) 必须拒绝
        arm.arm = SimpleNamespace(
            GetArmJointMsgs=lambda: SimpleNamespace(
                time_stamp=now,
                joint_state=SimpleNamespace(joint_1=0, joint_2=0, joint_3=0, joint_4=0, joint_5=0, joint_6=0),
            ),
            GetArmGripperMsgs_V3=lambda: SimpleNamespace(
                time_stamp=now,
                gripper_state=SimpleNamespace(grippers_val=10000, mode=1),
            ),
            GetArmGripperMsgs=lambda: SimpleNamespace(
                time_stamp=now,
                gripper_state=SimpleNamespace(grippers_angle=10000),
            ),
            GetArmEndPoseMsgs=lambda: SimpleNamespace(end_pose=SimpleNamespace()),
            GetArmStatus=lambda: SimpleNamespace(time_stamp=now, arm_status=SimpleNamespace(ctrl_mode=1)),
        )
        with self.assertRaisesRegex(RuntimeError, "non-width mode"):
            arm.read_state()

    # --- P0-6: 相机陈旧帧拦截 & 实机禁止缺图补黑 ---
    def test_p0_6_camera_stale_frame_and_no_silent_black_fill(self):
        cam = RealSenseCamera(
            CameraConfig(name="front", backend="realsense", device="123456", width=8, height=6, max_frame_age_s=0.1),
            threaded=True,
        )
        cam.pipeline = SimpleNamespace(stop=lambda: None)
        cam._thread = threading.Thread(target=lambda: time.sleep(0.5), daemon=True)
        cam._thread.start()
        from piperx_toolkit.env.cameras import CameraFrameMeta

        with cam._lock:
            cam._latest_frame = np.zeros((6, 8, 3), dtype=np.uint8)
            cam._latest_meta = CameraFrameMeta(
                frame_number=1,
                capture_time=time.time() - 1.0,
                arrival_monotonic=time.monotonic() - 0.5,
            )
        with self.assertRaisesRegex(RuntimeError, "stale"):
            cam.read()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            cam.health_check()
        cam.close()

        # require_all_cameras=True 时缺右腕图必须拒绝，绝不补黑
        policy = OpenPIRemotePolicy.__new__(OpenPIRemotePolicy)
        policy.prompt = "move plate"
        policy.observation_format = "aloha"
        policy.resize = 224
        policy.require_all_cameras = True
        with self.assertRaisesRegex(ValueError, "right_wrist"):
            policy.make_observation(
                {
                    "front": np.zeros((16, 16, 3), dtype=np.uint8),
                    "left_wrist": np.zeros((16, 16, 3), dtype=np.uint8),
                },
                np.zeros(14, dtype=np.float32),
            )

    # --- P0-7: WebSocket 真实 recv 超时立即中止并关闭连接 ---
    def test_p0_7_websocket_hard_timeout_closes_transport(self):
        import websockets.asyncio.server as _ws_server
        from openpi_client import msgpack_numpy

        port = _free_port()
        loop = asyncio.new_event_loop()
        stop_event = asyncio.Event()

        async def _hanging_handler(ws):
            packer = msgpack_numpy.Packer()
            await ws.send(packer.pack({"gripper_unit": "meter"}))
            await ws.recv()
            # 故意卡住不回复，直到测试结束信号到来
            await stop_event.wait()

        async def _serve():
            async with _ws_server.serve(_hanging_handler, "127.0.0.1", port, compression=None, max_size=None):
                await stop_event.wait()

        thread = threading.Thread(target=loop.run_until_complete, args=(_serve(),), daemon=True)
        thread.start()
        time.sleep(0.15)
        client = None
        try:
            client = OpenPIRemotePolicy(
                host="127.0.0.1",
                port=port,
                prompt="test",
                action_dim=14,
                async_prefetch=True,
                infer_timeout_s=0.25,
                require_all_cameras=True,
            )
            imgs = {
                "front": np.zeros((16, 16, 3), dtype=np.uint8),
                "left_wrist": np.zeros((16, 16, 3), dtype=np.uint8),
                "right_wrist": np.zeros((16, 16, 3), dtype=np.uint8),
            }
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                client.predict(imgs, np.zeros(14, dtype=np.float32))
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.5)
            self.assertIsNone(client.client._ws)
        finally:
            if client is not None:
                client.close()
            loop.call_soon_threadsafe(stop_event.set)
            thread.join(timeout=2)
            loop.close()

    # --- P0-8: 14 维联合预检（右臂异常时左臂一条命令都不发，独立于平滑器） ---
    def test_p0_8_dual_arm_atomic_validation_blocks_partial_execution(self):
        cfg = DualPiperXEnvConfig(backend="mock", camera_backend="mock", gripper_unit="meter")
        env = DualPiperXEnv(cfg, auto_connect=False)
        env.connect()
        try:
            left_calls = []
            right_calls = []
            env.left_arm.arm.JointCtrl = lambda *a: left_calls.append(a)
            env.right_arm.arm.JointCtrl = lambda *a: right_calls.append(a)

            valid_left = np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.03], dtype=np.float32)
            nan_right = np.array([0.0, np.nan, -0.5, 0.0, 0.0, 0.0, 0.03], dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                env.step({"left": valid_left, "right": nan_right}, action_mode="absolute_joint", return_observation=False)
            self.assertEqual(left_calls, [])
            self.assertEqual(right_calls, [])

            oob_right = np.array([4.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.03], dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "joint_1.*out of safe limit"):
                env.step({"left": valid_left, "right": oob_right}, action_mode="absolute_joint", return_observation=False)
            self.assertEqual(left_calls, [])
            self.assertEqual(right_calls, [])
        finally:
            env.close()

    # --- P1-2 / P1-6: camera_backend CLI 覆盖 YAML、CAN 重复检查、服务端契约检查 ---
    def test_p1_config_mock_override_and_server_contract(self):
        yaml_path = str(REPO_ROOT / "data-collecting" / "configs" / "dual_piperx.yaml")
        cfg = load_env_config(yaml_path, backend="mock", camera_backend="mock")
        for name, cam_cfg in cfg.cameras.items():
            self.assertEqual(cam_cfg.backend, "mock", f"camera {name} leaked backend={cam_cfg.backend}")

        deploy = _load_module("deploy_bimanual_p1_mod", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual.py")
        args_empty_prompt = deploy.build_parser().parse_args(["--chunk-size", "50"])
        with self.assertRaisesRegex(ValueError, "prompt"):
            deploy.validate_server_contract(
                {"engine": "apxinf", "gripper_unit": "meter", "action_horizon": 50, "has_default_prompt": False},
                args_empty_prompt,
            )
        args_too_big_chunk = deploy.build_parser().parse_args(["--chunk-size", "60", "--prompt", "ok"])
        with self.assertRaisesRegex(ValueError, "action_horizon"):
            deploy.validate_server_contract(
                {"engine": "apxinf", "gripper_unit": "meter", "action_horizon": 50, "has_default_prompt": False},
                args_too_big_chunk,
            )

        # PolicyRunner 拒绝非正频率
        with self.assertRaises(ValueError):
            PolicyRunner(env=None, policy=lambda i, s: np.zeros(14), hz=0.0)

        # YAML 中的 max_frame_age_s 必须被加载，重复 CAN 必须被拒绝
        with tempfile.TemporaryDirectory() as tmp:
            yml = Path(tmp) / "custom.yaml"
            yml.write_text(
                "arms:\n  left_can: can0\n  right_can: can0\ncameras:\n  front:\n    backend: realsense\n    device: '111'\n    max_frame_age_s: 0.05\n",
                encoding="utf-8",
            )
            cfg_custom = load_env_config(str(yml), backend="sdk", camera_backend="realsense")
            self.assertAlmostEqual(cfg_custom.cameras["front"].max_frame_age_s, 0.05, places=6)
            args_dup = deploy.build_parser().parse_args(
                ["--config", str(yml), "--backend", "sdk", "--camera-backend", "realsense"]
            )
            with self.assertRaisesRegex(ValueError, "CAN 端口重复"):
                deploy.build_env_config(args_dup)

        # 实机执行模式下，空 metadata / 错误 joint_unit / 错误 action_dim 均须拦截
        args_exec = deploy.build_parser().parse_args(["--execute", "--prompt", "ok"])
        with self.assertRaisesRegex(ValueError, "空 metadata"):
            deploy.validate_server_contract({}, args_exec)
        with self.assertRaisesRegex(ValueError, "关节单位"):
            deploy.validate_server_contract({"gripper_unit": "meter", "joint_unit": "degree"}, args_exec)
        with self.assertRaisesRegex(ValueError, "动作维度"):
            deploy.validate_server_contract({"gripper_unit": "meter", "action_dim": 7}, args_exec)

    # --- 复审回归: 推理期间模式漂移、陈旧 safe_stop 缓存、已完成过期 Future、平滑器前越界拦截 ---
    def test_review_round2_deep_safety_regressions(self):
        # 1. 推理阻塞期间机械臂切示教/报故障，返回后绝不能下发 JointCtrl
        cfg = DualPiperXEnvConfig(backend="mock", camera_backend="mock", gripper_unit="meter")
        env = DualPiperXEnv(cfg, auto_connect=False)
        env.connect()
        try:
            left_sent = []
            right_sent = []
            env.left_arm.arm.JointCtrl = lambda *a: left_sent.append(a)
            env.right_arm.arm.JointCtrl = lambda *a: right_sent.append(a)

            class _MutatingPolicy:
                def predict(self, images, state):
                    # 模拟推理中途左臂被切入示教模式
                    env.left_arm.arm.ctrl_mode = 0x02
                    return state.copy()

            runner = PolicyRunner(env, policy=_MutatingPolicy(), hz=100.0, execute=True, smooth_actions=True)
            with self.assertRaisesRegex(RuntimeError, "teaching"):
                runner.run(max_steps=1)
            self.assertEqual(left_sent, [])
            self.assertEqual(right_sent, [])
        finally:
            env.close()

        # 2. 原始预测右臂 J1=4.5 rad，即使开了平滑器也必须在平滑前被拦截，双臂均不发指令
        env2 = DualPiperXEnv(cfg, auto_connect=False)
        env2.connect()
        try:
            left_sent2 = []
            right_sent2 = []
            env2.left_arm.arm.JointCtrl = lambda *a: left_sent2.append(a)
            env2.right_arm.arm.JointCtrl = lambda *a: right_sent2.append(a)

            def _oob_policy(images, state):
                out = state.copy()
                out[7] = 4.5  # 右臂 J1 严重越界
                return out

            runner2 = PolicyRunner(env2, policy=_oob_policy, hz=100.0, execute=True, smooth_actions=True)
            with self.assertRaisesRegex(ValueError, "joint_1.*out of safe limit"):
                runner2.run(max_steps=1)
            self.assertEqual(left_sent2, [])
            self.assertEqual(right_sent2, [])
        finally:
            env2.close()

        # 3. safe_stop() 面对过期 100 秒缓存且实时反馈失败时，绝不发陈旧目标
        arm = PiperArm(PiperArmConfig(name="left", can_name="can0", backend="mock", max_feedback_age_s=0.3))
        arm.connected = True
        sent_stop = []
        arm.arm = SimpleNamespace(
            GetArmStatus=lambda: SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=0x01, err_code=0)),
            GetArmJointMsgs=lambda: (_ for _ in ()).throw(RuntimeError("CAN read failed")),
            MotionCtrl_2=lambda *a: None,
            JointCtrl=lambda *a: sent_stop.append(a),
        )
        from piperx_toolkit.env.piper_arm import PiperArmState

        arm._last_state = PiperArmState(
            joint_pos=np.ones(7, dtype=np.float32),
            eef_pos=np.zeros(7, dtype=np.float32),
            joint_qvel=np.zeros(7, dtype=np.float32),
            joint_effort=np.zeros(7, dtype=np.float32),
            timestamp=time.time() - 100.0,
            ctrl_mode=0x01,
        )
        arm.safe_stop()
        self.assertEqual(sent_stop, [])

        # 4. 异步推理已完成但已超总墙钟超时预算的 Future 必须被丢弃抛 TimeoutError
        from collections import deque
        from concurrent.futures import Future

        p = OpenPIRemotePolicy.__new__(OpenPIRemotePolicy)
        p.infer_timeout_s = 0.1
        p.control_hz = 30.0
        p.chunk_size = 5
        p.exec_chunk_size = 5
        p.prefetch_lead_steps = 2
        p.blend_steps = 0
        p.gripper_indices = (6, 13)
        p.action_queue = deque()
        p._step_index = 2
        p._next_prefetch_step = 0
        p._executor = SimpleNamespace()
        p.client = SimpleNamespace(close=lambda: None)
        done_fut: Future = Future()
        done_fut.set_result([np.zeros(14, dtype=np.float32) for _ in range(5)])
        p._pending_future = done_fut
        p._pending_submit_step = 0
        p._pending_submit_monotonic = time.monotonic() - 2.0  # 2 秒前提交，远超 0.1s 预算
        with self.assertRaises(TimeoutError):
            p._predict_async({}, np.zeros(14, dtype=np.float32))

        # 5. 跨块 blend 前必须校验原始动作：4.5 rad 越界绝不能被 old_tail 稀释成 0.9 rad 过关
        from piperx_toolkit.deploy.policy_runner import split_bimanual_action

        env_val = DualPiperXEnv(DualPiperXEnvConfig(backend="mock", camera_backend="mock", gripper_unit="meter"), auto_connect=False)
        p2 = OpenPIRemotePolicy.__new__(OpenPIRemotePolicy)
        p2.chunk_size = 10
        p2.exec_chunk_size = 5
        p2.prefetch_lead_steps = 2
        p2.blend_steps = 4
        p2.gripper_indices = (6, 13)
        p2._step_index = 1
        p2._next_prefetch_step = 0
        p2.action_queue = deque([np.zeros(14, dtype=np.float32) for _ in range(4)])
        p2.action_validator = lambda vec: env_val.validate_action(split_bimanual_action(vec), action_mode="absolute_joint")
        bad_row = np.zeros(14, dtype=np.float32)
        bad_row[0] = 4.5
        with self.assertRaisesRegex(ValueError, "out of safe limit"):
            p2._install_async_chunk([bad_row for _ in range(5)], elapsed_steps=0)

        # 6. preflight 干跑推理期间切入示教模式，必须拦截使能
        deploy = _load_module("deploy_bimanual_r3_mod", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual.py")
        args_exec = deploy.build_parser().parse_args(["--backend", "mock", "--camera-backend", "mock", "--execute", "--prompt", "ok"])
        env3 = DualPiperXEnv(DualPiperXEnvConfig(backend="mock", camera_backend="mock", gripper_unit="meter"), auto_connect=False)
        env3.connect()
        try:
            enable_called = []
            env3.enable_arms = lambda: enable_called.append(True)

            def _flip_to_teach(images, state):
                env3.left_arm.arm.ctrl_mode = 0x02
                return state.copy()

            with self.assertRaisesRegex(RuntimeError, "teaching"):
                deploy.preflight_and_enable(env3, SimpleNamespace(predict=_flip_to_teach), args_exec)
            self.assertEqual(enable_called, [])
        finally:
            env3.close()

        # 7. CAN 关节快照持续撕裂必须直接抛错，不返回混合态
        arm_tear = PiperArm(PiperArmConfig(name="left", can_name="can0", backend="mock"))
        arm_tear.connected = True
        ts_counter = {"v": time.time()}

        class _TearingMsg:
            def __init__(self):
                self.joint_state = SimpleNamespace(joint_1=0, joint_2=0, joint_3=0, joint_4=0, joint_5=0, joint_6=0)

            @property
            def time_stamp(self):
                ts_counter["v"] += 0.0001
                return ts_counter["v"]

        arm_tear.arm = SimpleNamespace(
            GetArmJointMsgs=lambda: _TearingMsg(),
            GetArmGripperMsgs=lambda: SimpleNamespace(time_stamp=time.time(), gripper_state=SimpleNamespace(grippers_angle=0)),
            GetArmEndPoseMsgs=lambda: SimpleNamespace(end_pose=SimpleNamespace()),
            GetArmStatus=lambda: SimpleNamespace(time_stamp=time.time(), arm_status=SimpleNamespace(ctrl_mode=1)),
        )
        with self.assertRaisesRegex(RuntimeError, "consistent CAN joint snapshot"):
            arm_tear.read_state()

    def test_shared_preflight_module_and_atexit_cleanup(self):
        import atexit
        from piperx_toolkit.deploy.preflight import (
            apply_desktop_config,
            check_required_cameras_present,
            check_start_joint_diff,
            validate_execution_safety_flags,
            validate_server_contract,
        )

        with tempfile.TemporaryDirectory() as tmp:
            desktop = Path(tmp) / "desktop.json"
            desktop.write_text(
                json.dumps(
                    {
                        "front": "111111111111",
                        "left": "usb-left:0x001",
                        "right": "usb-right:0x002",
                    }
                ),
                encoding="utf-8",
            )
            cfg = DualPiperXEnvConfig(backend="sdk", camera_backend="realsense")
            cfg.cameras["front"].max_frame_age_s = 0.25
            cfg.cameras["left_wrist"].device = "keep-left-serial"
            cfg.cameras["right_wrist"].device = "keep-right-serial"

            # 1. 部分 desktop.json 相机配置只合并更新指定视角，不覆写其余相机且保留 max_frame_age_s
            apply_desktop_config(
                cfg,
                desktop,
                camera_backend="realsense",
                port_resolver=lambda: {"usb-left": "can0", "usb-right": "can1"},
            )
            self.assertEqual(cfg.left_can, "can0")
            self.assertEqual(cfg.right_can, "can1")
            self.assertEqual(cfg.cameras["front"].device, "111111111111")
            self.assertAlmostEqual(cfg.cameras["front"].max_frame_age_s, 0.25)
            self.assertEqual(cfg.cameras["left_wrist"].device, "keep-left-serial")
            self.assertEqual(cfg.cameras["right_wrist"].device, "keep-right-serial")

            # 2. sdk 模式下 usb-* 解析失败必须立刻抛错
            cfg_unresolved = DualPiperXEnvConfig(backend="sdk", camera_backend="realsense")
            with self.assertRaisesRegex(RuntimeError, "USB-CAN"):
                apply_desktop_config(
                    cfg_unresolved,
                    desktop,
                    camera_backend="realsense",
                    port_resolver=lambda: {},
                )

            # 3. sdk 模式下左右臂解析到同一个 CAN 必须拒收
            cfg_dup = DualPiperXEnvConfig(backend="sdk", camera_backend="realsense")
            with self.assertRaisesRegex(ValueError, "重复"):
                apply_desktop_config(
                    cfg_dup,
                    desktop,
                    camera_backend="realsense",
                    port_resolver=lambda: {"usb-left": "can0", "usb-right": "can0"},
                )

        # 4. 服务端契约严格校验
        with self.assertRaisesRegex(ValueError, "空 metadata"):
            validate_server_contract(
                {},
                execute=True,
                gripper_unit="meter",
                action_dim=14,
                action_mode="absolute_joint",
                observation_format="aloha",
                chunk_size=25,
                prompt="pick",
            )
        with self.assertRaisesRegex(ValueError, "joint_unit|关节单位"):
            validate_server_contract(
                {"gripper_unit": "meter", "joint_unit": "degree"},
                execute=True,
                gripper_unit="meter",
                action_dim=14,
                action_mode="absolute_joint",
                observation_format="aloha",
                chunk_size=25,
                prompt="pick",
            )
        with self.assertRaisesRegex(ValueError, "action_horizon"):
            validate_server_contract(
                {"gripper_unit": "meter", "action_horizon": 20},
                execute=True,
                gripper_unit="meter",
                action_dim=14,
                action_mode="absolute_joint",
                observation_format="aloha",
                chunk_size=25,
                prompt="pick",
            )

        # 5. 首步位姿偏差与实机标志检查
        obs = {
            "left_joint_pos": np.zeros(7, dtype=np.float32),
            "right_joint_pos": np.zeros(7, dtype=np.float32),
        }
        big_action = {
            "left": np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02], dtype=np.float32),
            "right": np.zeros(7, dtype=np.float32),
        }
        with self.assertRaisesRegex(RuntimeError, "偏差过大"):
            check_start_joint_diff(
                obs,
                big_action,
                execute=True,
                action_mode="absolute_joint",
                max_start_joint_diff_rad=0.5,
            )
        with self.assertRaisesRegex(RuntimeError, "mock"):
            validate_execution_safety_flags(
                execute=True,
                backend="sdk",
                camera_backend="mock",
                allow_teaching_mode=False,
            )
        check_required_cameras_present(
            SimpleNamespace(cameras=SimpleNamespace(cameras={"front": None, "left_wrist": None, "right_wrist": None}))
        )
        with self.assertRaisesRegex(RuntimeError, "缺少必需相机"):
            check_required_cameras_present(SimpleNamespace(cameras=SimpleNamespace(cameras={"front": None})))

        # 6. DualPiperXEnv.close() 必须调用 atexit.unregister 防止长生命周期进程泄漏
        with mock.patch.object(atexit, "unregister", wraps=atexit.unregister) as mock_unreg:
            env = DualPiperXEnv(DualPiperXEnvConfig(backend="mock", camera_backend="mock"), auto_connect=False)
            env.connect()
            env.close()
            self.assertTrue(any(call.args == (env.close,) for call in mock_unreg.call_args_list))

    def test_zero_phase_substep_interpolation_accuracy_and_cancel(self):
        from piperx_toolkit.deploy.policy_runner import execute_action_with_interpolation

        sent: list[dict[str, np.ndarray | None]] = []

        class _RecordEnv:
            def step(self, action, action_mode="absolute_joint", return_observation=False):
                sent.append(
                    {
                        "left": action["left"].copy() if action["left"] is not None else None,
                        "right": action["right"].copy() if action["right"] is not None else None,
                    }
                )

        env = _RecordEnv()
        obs = {
            "left_joint_pos": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01], dtype=np.float32),
            "right_joint_pos": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06], dtype=np.float32),
        }
        target = {
            "left": np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06], dtype=np.float32),
            "right": np.array([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01], dtype=np.float32),
        }

        # 1. 5 个微步必须等距线性递增且第 5 步精确到达原目标（含 6 轴和夹爪，零相位误差）
        t0 = time.monotonic()
        completed = execute_action_with_interpolation(
            env,
            target,
            obs=obs,
            previous_action=None,
            action_mode="absolute_joint",
            step_dt=0.025,
            interp_substeps=5,
            step_deadline=t0 + 0.025,
        )
        self.assertTrue(completed)
        self.assertEqual(len(sent), 5)
        for idx, frac in enumerate((0.2, 0.4, 0.6, 0.8, 1.0)):
            self.assertAlmostEqual(float(sent[idx]["left"][0]), 0.05 * frac, places=5)
            self.assertAlmostEqual(float(sent[idx]["left"][6]), 0.01 + 0.05 * frac, places=5)
            self.assertAlmostEqual(float(sent[idx]["right"][0]), -0.05 * frac, places=5)
            self.assertAlmostEqual(float(sent[idx]["right"][6]), 0.06 - 0.05 * frac, places=5)
        # 最后一步必须精确无误差命中 target
        np.testing.assert_array_equal(sent[-1]["left"], target["left"])
        np.testing.assert_array_equal(sent[-1]["right"], target["right"])

        # 2. 剩余时间不足（已临近 deadline）直接单发目标，不拖慢主循环
        sent.clear()
        completed_tight = execute_action_with_interpolation(
            env,
            target,
            obs=obs,
            previous_action=None,
            action_mode="absolute_joint",
            step_dt=0.033,
            interp_substeps=5,
            step_deadline=time.monotonic() + 0.001,
        )
        self.assertTrue(completed_tight)
        self.assertEqual(len(sent), 1)
        np.testing.assert_array_equal(sent[0]["left"], target["left"])

        # 3. 微步等待期间 cancel_wait_fn 返回 True 时必须立刻中止下发
        sent.clear()
        completed_cancel = execute_action_with_interpolation(
            env,
            target,
            obs=obs,
            previous_action=None,
            action_mode="absolute_joint",
            step_dt=0.05,
            interp_substeps=5,
            cancel_wait_fn=lambda _s: True,
            step_deadline=time.monotonic() + 0.05,
        )
        self.assertFalse(completed_cancel)
        self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main()
