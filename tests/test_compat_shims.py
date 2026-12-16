"""Regression tests for refactored layout, compatibility shims, ACT client, and policy template."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    REPO_ROOT / "policies" / "openpi" / "packages" / "openpi-client" / "src",
    REPO_ROOT / "piper_sdk",
    REPO_ROOT,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCompatShimsAndPolicies(unittest.TestCase):
    def test_legacy_data_collecting_pythonpath_resolves_canonical_toolkit(self) -> None:
        code = (
            "import piperx_toolkit, piperx_toolkit.deploy.preflight as pf; "
            "print(pf.__file__)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": str(REPO_ROOT / "data-collecting")},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(str(REPO_ROOT / "piperx_toolkit" / "deploy" / "preflight.py"), proc.stdout)

    def test_legacy_vla_openpi_client_shim_resolves(self) -> None:
        code = "from openpi_client import msgpack_numpy; print(msgpack_numpy.__file__)"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env={"PYTHONPATH": str(REPO_ROOT / "vla" / "packages" / "openpi-client" / "src")},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn(
            str(REPO_ROOT / "policies" / "openpi" / "packages" / "openpi-client" / "src"),
            proc.stdout,
        )

    def test_ui_device_mapping_is_true_module_alias(self) -> None:
        import piperx_toolkit.runtime.device_mapping as canonical
        import ui.device_mapping as legacy

        self.assertIs(legacy, canonical)

    def test_legacy_script_shims_expose_canonical_symbols(self) -> None:
        deploy_mod = _load("shim_deploy_bi", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual.py")
        self.assertTrue(callable(deploy_mod.build_parser))
        self.assertTrue(callable(deploy_mod.preflight_and_enable))

        step_mod = _load("shim_deploy_step", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual_step.py")
        self.assertTrue(callable(step_mod.build_parser))

        apx_mod = _load("shim_apxinf_srv", REPO_ROOT / "vla/scripts/serve_policy_apxinf.py")
        self.assertTrue(callable(apx_mod.validate_model_dir))

        act_live = _load("shim_act_live", REPO_ROOT / "act/live_inference_windows.py")
        self.assertTrue(hasattr(act_live, "ACTLiveInference"))

    def test_legacy_config_path_redirects_to_deploy_configs(self) -> None:
        from piperx_toolkit.utils.config import load_env_config

        cfg = load_env_config(
            str(REPO_ROOT / "data-collecting" / "configs" / "dual_piperx.yaml"),
            backend="mock",
            camera_backend="mock",
        )
        self.assertEqual(cfg.backend, "mock")
        self.assertIn("front", cfg.cameras)

    def test_shared_act_client_packs_canonical_keys_and_validates_contract(self) -> None:
        from policies.act.client import ActRemotePolicy, pack_act_observation, validate_act_server_metadata

        h, w = validate_act_server_metadata(
            {
                "model_type": "act",
                "action_horizon": 50,
                "joint_unit": "radian",
                "gripper_unit": "meter",
                "image_size": [240, 320],
            }
        )
        self.assertEqual((h, w), (240, 320))

        images = {
            "front": np.zeros((480, 640, 3), dtype=np.uint8),
            "left_wrist": np.ones((480, 640, 3), dtype=np.uint8),
            "right_wrist": np.full((480, 640, 3), 2, dtype=np.uint8),
        }
        state = np.arange(14, dtype=np.float32)
        packed = pack_act_observation(images, state, image_size=(240, 320))
        self.assertEqual(
            set(packed["images"].keys()),
            {"cam_high", "cam_left_wrist", "cam_right_wrist"},
        )
        for key in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
            self.assertEqual(packed["images"][key].shape, (3, 240, 320))
            self.assertEqual(packed["images"][key].dtype, np.uint8)
            self.assertTrue(packed["images"][key].flags.c_contiguous)

        class _FakeWs:
            def __init__(self) -> None:
                self.seen = []

            def get_server_metadata(self):
                return {
                    "model_type": "act",
                    "action_horizon": 50,
                    "joint_unit": "radian",
                    "gripper_unit": "meter",
                    "image_size": [240, 320],
                }

            def infer(self, obs):
                self.seen.append(obs)
                return {"actions": np.zeros((50, 14), dtype=np.float32)}

        fake_ws = _FakeWs()
        policy = ActRemotePolicy(client=fake_ws, exec_chunk_size=5)
        act = policy.predict(images, state)
        self.assertEqual(act.shape, (14,))
        self.assertEqual(len(fake_ws.seen), 1)
        self.assertEqual(
            set(fake_ws.seen[0]["images"].keys()),
            {"cam_high", "cam_left_wrist", "cam_right_wrist"},
        )

    def test_new_policy_template_satisfies_strict_preflight_contract(self) -> None:
        from piperx_toolkit.deploy.preflight import validate_server_contract

        srv = _load("template_srv", REPO_ROOT / "policies/_template/serving/serve_policy.py")
        meta = srv.build_metadata(model_type="rua", action_horizon=50)
        validate_server_contract(
            meta,
            execute=True,
            gripper_unit="meter",
            action_dim=14,
            action_mode="absolute_joint",
            observation_format="aloha",
            chunk_size=50,
            strict_contract=True,
        )

        tpl_client_mod = _load("template_client", REPO_ROOT / "policies/_template/client.py")

        class _StubWs:
            def get_server_metadata(self):
                return meta

            def infer(self, obs):
                return {"actions": srv.infer_actions(obs, action_horizon=50)}

        client = tpl_client_mod.TemplateRemotePolicy(client=_StubWs(), exec_chunk_size=4)
        out = client.predict(
            {
                "front": np.zeros((64, 64, 3), dtype=np.uint8),
                "left_wrist": np.zeros((64, 64, 3), dtype=np.uint8),
                "right_wrist": np.zeros((64, 64, 3), dtype=np.uint8),
            },
            np.arange(14, dtype=np.float32),
        )
        self.assertEqual(out.shape, (14,))


if __name__ == "__main__":
    unittest.main()
