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

from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy
from piperx_toolkit.deploy.policy_runner import BimanualActionSmoother
from piperx_toolkit.env.piper_arm import PiperArm, PiperArmConfig

DEPLOY_SCRIPT = REPO_ROOT / "data-collecting" / "scripts" / "deploy_openpi_bimanual.py"


def _load_deploy_module():
    spec = importlib.util.spec_from_file_location("deploy_openpi_bimanual_mod", DEPLOY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _FakeArmInterface:
    def __init__(self, gripper_raw: int = 0):
        self.gripper_raw = gripper_raw
        self.sent_joints = []
        self.sent_grippers = []

    def ConnectPort(self, start_thread: bool = True):
        return None

    def DisconnectPort(self):
        return None

    def MotionCtrl_2(self, *args):
        return None

    def JointCtrl(self, *args):
        self.sent_joints.append(args)

    def GripperCtrl(self, *args):
        self.sent_grippers.append(args)

    def GetArmJointMsgs(self):
        return SimpleNamespace(
            joint_state=SimpleNamespace(joint_1=0, joint_2=0, joint_3=0, joint_4=0, joint_5=0, joint_6=0)
        )

    def GetArmGripperMsgs(self):
        return SimpleNamespace(gripper_state=SimpleNamespace(grippers_angle=self.gripper_raw))

    def GetArmEndPoseMsgs(self):
        return SimpleNamespace(
            end_pose=SimpleNamespace(X_axis=0, Y_axis=0, Z_axis=0, RX_axis=0, RY_axis=0, RZ_axis=0)
        )

    def GetArmStatus(self):
        return SimpleNamespace(arm_status=SimpleNamespace(ctrl_mode=1))


class _FakePolicy:
    def __init__(self):
        self.seen_prompts = []

    def infer(self, obs: dict) -> dict:
        self.seen_prompts.append(obs.get("prompt"))
        assert obs["state"].shape == (14,)
        assert obs["images"]["cam_high"].shape == (3, 224, 224)
        actions = np.zeros((50, 14), dtype=np.float32)
        actions[:, 6] = 0.045
        actions[:, 13] = 0.0
        return {"actions": actions}


class DeployOpenPITests(unittest.TestCase):
    def test_piper_arm_meter_unit_matches_vla_training_and_preserves_norm_default(self):
        # meter 模式：读保留微小负零位，发裁剪到 [0, 70000] µm
        arm_m = PiperArm(PiperArmConfig(name="left", can_name="can1", backend="mock", gripper_unit="meter"))
        fake_m = _FakeArmInterface(gripper_raw=62_000)
        arm_m.arm = fake_m
        arm_m.connected = True

        st = arm_m.read_state()
        self.assertAlmostEqual(float(st.joint_pos[6]), 0.062, places=6)
        self.assertAlmostEqual(float(st.eef_pos[6]), 0.062, places=6)

        fake_m.gripper_raw = -1_500
        st_neg = arm_m.read_state()
        self.assertAlmostEqual(float(st_neg.joint_pos[6]), -0.0015, places=6)

        arm_m.send_joint_target(np.array([0, 0, 0, 0, 0, 0, 0.055], dtype=np.float32))
        arm_m.send_joint_target(np.array([0, 0, 0, 0, 0, 0, -0.003], dtype=np.float32))
        arm_m.send_joint_target(np.array([0, 0, 0, 0, 0, 0, 0.12], dtype=np.float32))
        self.assertEqual([g[0] for g in fake_m.sent_grippers], [55_000, 0, 70_000])

        # 默认 norm 模式保持 0=全开(70000), 1=全闭(0)
        arm_n = PiperArm(PiperArmConfig(name="right", can_name="can0", backend="mock"))
        fake_n = _FakeArmInterface(gripper_raw=70_000)
        arm_n.arm = fake_n
        arm_n.connected = True
        self.assertAlmostEqual(float(arm_n.read_state().joint_pos[6]), 0.0, places=6)
        arm_n.send_joint_target(np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32))
        self.assertEqual(fake_n.sent_grippers[0][0], 0)

    def test_smoother_and_desktop_config_binding_for_meter_mode(self):
        deploy = _load_deploy_module()
        with tempfile.TemporaryDirectory() as tmp:
            desktop_json = Path(tmp) / "desktop.json"
            desktop_json.write_text(
                json.dumps(
                    {
                        "front": "243322073498",
                        "left_wrist": "254522076192",
                        "right_wrist": "949122070379",
                        "left": "usb-LEFT123:2A5",
                        "right": "usb-RIGHT456:2A5",
                    }
                ),
                encoding="utf-8",
            )
            args = deploy.build_parser().parse_args(
                [
                    "--desktop-config",
                    str(desktop_json),
                    "--gripper-unit",
                    "meter",
                    "--backend",
                    "sdk",
                    "--camera-backend",
                    "realsense",
                ]
            )
            cfg = deploy.build_env_config(
                args,
                port_resolver=lambda: {"usb-LEFT123": "can1", "usb-RIGHT456": "can0"},
            )
            self.assertEqual(cfg.left_can, "can1")
            self.assertEqual(cfg.right_can, "can0")
            self.assertEqual(cfg.gripper_unit, "meter")
            self.assertEqual(cfg.cameras["front"].device, "243322073498")
            self.assertEqual(cfg.cameras["left_wrist"].device, "254522076192")
            self.assertEqual(cfg.cameras["right_wrist"].device, "949122070379")

            smoother = deploy.build_smoother(args)
            self.assertIsInstance(smoother, BimanualActionSmoother)
            self.assertAlmostEqual(smoother.gripper_max, 0.07)
            self.assertAlmostEqual(smoother.max_gripper_delta, 0.025)

            obs = {
                "left_joint_pos": np.array([0, 0, 0, 0, 0, 0, 0.01], dtype=np.float32),
                "right_joint_pos": np.zeros(7, dtype=np.float32),
            }
            filtered = smoother.filter(
                {"left": np.array([0, 0, 0, 0, 0, 0, 0.09], dtype=np.float32), "right": None},
                obs,
                None,
            )
            # 先裁剪到 0.07，再受 max_gripper_delta=0.025 限幅：0.01 + 0.025 = 0.035
            self.assertAlmostEqual(float(filtered["left"][6]), 0.035, places=6)

    def test_websocket_policy_server_and_remote_client_roundtrip(self):
        port = _free_port()
        fake_policy = _FakePolicy()
        metadata = {"config": "pi05_piper_lora", "gripper_unit": "meter", "action_horizon": 50}
        server = WebsocketPolicyServer(fake_policy, host="127.0.0.1", port=port, metadata=metadata)
        loop = asyncio.new_event_loop()
        stop_event = asyncio.Event()

        async def _serve():
            import websockets.asyncio.server as _ws_server

            async with _ws_server.serve(server._handler, "127.0.0.1", port, compression=None, max_size=None):
                await stop_event.wait()

        thread = threading.Thread(target=loop.run_until_complete, args=(_serve(),), daemon=True)
        thread.start()
        time.sleep(0.15)
        try:
            client = OpenPIRemotePolicy(
                host="127.0.0.1",
                port=port,
                prompt="Pick up the black tape and place it on the plate.",
                observation_format="aloha",
                action_dim=14,
                chunk_size=50,
                exec_chunk_size=2,
            )
            self.assertEqual(client.get_server_metadata()["gripper_unit"], "meter")
            imgs = {
                "front": np.zeros((480, 640, 3), dtype=np.uint8),
                "left_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
                "right_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
            }
            state = np.zeros(14, dtype=np.float32)
            a0 = client.predict(imgs, state)
            self.assertEqual(client.last_predict_source, "policy")
            self.assertAlmostEqual(float(a0[6]), 0.045, places=5)
            a1 = client.predict(imgs, state)
            self.assertEqual(client.last_predict_source, "queue")
            self.assertAlmostEqual(float(a1[6]), 0.045, places=5)
            self.assertEqual(fake_policy.seen_prompts, ["Pick up the black tape and place it on the plate."])
        finally:
            loop.call_soon_threadsafe(stop_event.set)
            thread.join(timeout=2)
            loop.close()


if __name__ == "__main__":
    unittest.main()
