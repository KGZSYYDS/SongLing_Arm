from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

SKILL_ROOT = Path(__file__).resolve().parents[1]
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from piper_vla.runner import VlaRunManager, VlaSkillConfig


class _FakeEnv:
    def __init__(self) -> None:
        self.connected = False
        self.closed = False
        self.guard_called = False
        self.step_calls = 0

    def connect(self) -> None:
        self.connected = True

    def guard_can_accept_motion(self) -> None:
        self.guard_called = True

    def get_observation(self, include_arm: bool = True, include_camera: bool = True) -> dict[str, np.ndarray]:
        obs: dict[str, np.ndarray] = {
            "left_joint_pos": np.zeros((7,), dtype=np.float32),
            "right_joint_pos": np.zeros((7,), dtype=np.float32),
        }
        if include_camera:
            img = np.zeros((32, 32, 3), dtype=np.uint8)
            obs["front_color"] = img
            obs["left_wrist_color"] = img
            obs["right_wrist_color"] = img
        return obs

    def step(self, action, action_mode: str = "absolute_joint", return_observation: bool = False) -> None:
        self.step_calls += 1

    def close(self) -> None:
        self.closed = True


class _SlowPolicy:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.closed = False
        self.calls = 0

    def needs_images(self) -> bool:
        return True

    def predict(self, images: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return np.zeros((14,), dtype=np.float32)

    def close(self) -> None:
        self.closed = True


def _wait_terminal(mgr: VlaRunManager, run_id: str, timeout_s: float = 5.0) -> tuple[bool, str, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        known, state, detail = mgr.get_status(run_id)
        if state in ("SUCCEEDED", "FAILED", "CANCELED", "TIMEOUT"):
            return known, state, detail
        time.sleep(0.02)
    return mgr.get_status(run_id)


def test_config_from_dict_handles_empty_env_placeholders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PIPER_VLA_POLICY_MODE", raising=False)
    monkeypatch.delenv("PIPER_VLA_ALLOW_EXECUTE", raising=False)
    cfg = VlaSkillConfig.from_dict(
        {
            "policy_mode": "",
            "policy_host": "",
            "policy_port": "",
            "allow_execute": "",
            "gripper_unit": "meter",
        }
    )
    assert cfg.policy_mode == "mock"
    assert cfg.policy_host == "127.0.0.1"
    assert cfg.policy_port == 8000
    assert cfg.allow_execute is False
    assert cfg.max_gripper_delta == pytest.approx(0.025)


def test_run_dry_run_succeeds_without_stepping_hardware() -> None:
    env = _FakeEnv()
    policy = _SlowPolicy()
    cfg = VlaSkillConfig(policy_mode="mock", backend="mock", hz=100.0, allow_execute=False)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=lambda _c, _p: policy,
    )

    ok, run_id, _ = mgr.start_run("pick up the black tape", max_steps=5, timeout_s=5.0, execute=False)
    assert ok is True
    assert run_id.startswith("vla-")

    known, state, detail = _wait_terminal(mgr, run_id)
    assert known is True
    assert state == "SUCCEEDED", detail
    assert env.connected is True
    assert env.closed is True
    assert env.step_calls == 0
    assert policy.calls == 5
    assert policy.closed is True


def test_execute_blocked_when_allow_execute_is_false() -> None:
    cfg = VlaSkillConfig(allow_execute=False)
    mgr = VlaRunManager(cfg)
    ok, run_id, detail = mgr.start_run("pick tape", max_steps=3, execute=True)
    assert ok is False
    assert run_id == ""
    assert "allow_execute" in detail


def test_execute_runs_guard_and_steps_when_permitted() -> None:
    env = _FakeEnv()
    policy = _SlowPolicy()
    cfg = VlaSkillConfig(hz=100.0, allow_execute=True)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=lambda _c, _p: policy,
    )
    ok, run_id, _ = mgr.start_run("pick tape", max_steps=4, execute=True)
    assert ok is True
    _, state, detail = _wait_terminal(mgr, run_id)
    assert state == "SUCCEEDED", detail
    assert env.guard_called is True
    assert env.step_calls == 4


def test_concurrent_run_rejected_and_cancel_stops_cleanly() -> None:
    env = _FakeEnv()
    policy = _SlowPolicy(delay_s=0.02)
    cfg = VlaSkillConfig(hz=20.0, allow_execute=False)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=lambda _c, _p: policy,
    )
    ok1, run_id, _ = mgr.start_run("long task", max_steps=200, timeout_s=10.0)
    assert ok1 is True

    # 并发启动必须被拒绝
    ok2, run_id2, detail2 = mgr.start_run("second task", max_steps=5)
    assert ok2 is False
    assert run_id2 == ""
    assert run_id in detail2

    # 取消应平滑收敛到 CANCELED 并释放环境
    accepted, _ = mgr.cancel(run_id, reason="unit test")
    assert accepted is True
    _, state, detail = _wait_terminal(mgr, run_id)
    assert state == "CANCELED", detail
    assert env.closed is True
    assert policy.closed is True


def test_timeout_transitions_to_timeout_state() -> None:
    env = _FakeEnv()
    policy = _SlowPolicy(delay_s=0.03)
    cfg = VlaSkillConfig(hz=50.0, allow_execute=False)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=lambda _c, _p: policy,
    )
    ok, run_id, _ = mgr.start_run("slow task", max_steps=100, timeout_s=0.05)
    assert ok is True
    _, state, detail = _wait_terminal(mgr, run_id)
    assert state == "TIMEOUT", detail
    assert env.closed is True


def test_openpi_policy_builder_matches_remote_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    import inspect
    from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy
    from piper_vla import runner

    sig = inspect.signature(OpenPIRemotePolicy.__init__)
    captured: dict = {}

    def _fake_ctor(**kwargs):
        # 用真实签名绑定，确保任何未知参数都会立刻暴露
        sig.bind(None, **kwargs)
        captured.update(kwargs)
        return _SlowPolicy()

    monkeypatch.setattr(runner, "OpenPIRemotePolicy", _fake_ctor)
    cfg = VlaSkillConfig(
        policy_mode="openpi",
        policy_host="127.0.0.1",
        policy_port=8000,
        image_resize=224,
        chunk_size=50,
        exec_chunk_size=15,
        async_prefetch=True,
        prefetch_lead_steps=6,
        chunk_blend_steps=4,
    )
    runner._build_policy(cfg, "pick tape")
    assert captured["resize"] == 224
    assert captured["blend_steps"] == 4


def test_explicit_execute_false_overrides_default_execute_true() -> None:
    env = _FakeEnv()
    policy = _SlowPolicy(delay_s=0.0)
    cfg = VlaSkillConfig(hz=200.0, allow_execute=True, default_execute=True)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=lambda _c, _p: policy,
    )
    ok, run_id, detail = mgr.start_run("dry run only", max_steps=3, timeout_s=2.0, execute=False)
    assert ok is True, detail
    _, state, detail = _wait_terminal(mgr, run_id)
    assert state == "SUCCEEDED", detail
    # 显式 execute=False 绝不能因为 default_execute=True 而调用 env.step
    assert env.step_calls == 0
    assert env.guard_called is False
    assert env.closed is True


def test_new_run_blocked_until_previous_env_close_finishes() -> None:
    import threading

    closing_started = threading.Event()
    allow_close_finish = threading.Event()

    class _SlowCloseEnv(_FakeEnv):
        def close(self) -> None:
            closing_started.set()
            allow_close_finish.wait(timeout=2.0)
            super().close()

    env1 = _SlowCloseEnv()
    env2 = _FakeEnv()
    envs = iter([env1, env2])
    cfg = VlaSkillConfig(hz=200.0, allow_execute=False)
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: next(envs),
        policy_factory=lambda _c, _p: _SlowPolicy(delay_s=0.0),
    )
    ok1, run1, _ = mgr.start_run("first", max_steps=1, timeout_s=2.0)
    assert ok1 is True
    assert closing_started.wait(timeout=2.0)
    # 此时 run1 已 SUCCEEDED，但 env1.close() 尚未结束：必须拒绝第二个任务防止硬件抢占
    ok2, _, detail2 = mgr.start_run("second", max_steps=1, timeout_s=2.0)
    assert ok2 is False, f"Expected rejection while closing, got: {detail2}"

    allow_close_finish.set()
    mgr.wait_idle(timeout_s=2.0)
    ok3, run3, detail3 = mgr.start_run("third", max_steps=1, timeout_s=2.0)
    assert ok3 is True, detail3
    _, state3, _ = _wait_terminal(mgr, run3)
    assert state3 == "SUCCEEDED"


def test_cancel_during_policy_connect_never_enables_arms() -> None:
    import threading

    policy_connecting = threading.Event()
    allow_policy_return = threading.Event()
    events: list[str] = []

    class _TrackEnableEnv(_FakeEnv):
        def enable_arms(self) -> None:
            events.append("enable_arms")

        def safe_stop(self) -> None:
            events.append("safe_stop")

    env = _TrackEnableEnv()

    def _slow_policy_factory(_cfg, _prompt):
        policy_connecting.set()
        allow_policy_return.wait(timeout=2.0)
        return _SlowPolicy(delay_s=0.0)

    cfg = VlaSkillConfig(hz=100.0, allow_execute=True, backend="mock", camera_backend="mock")
    mgr = VlaRunManager(
        cfg,
        env_factory=lambda _c, _e: env,
        policy_factory=_slow_policy_factory,
    )
    ok, run_id, detail = mgr.start_run("cancel before enable", max_steps=3, timeout_s=3.0, execute=True)
    assert ok is True, detail
    assert policy_connecting.wait(timeout=2.0)
    c_ok, _ = mgr.cancel(run_id, reason="operator abort")
    assert c_ok is True
    allow_policy_return.set()

    _, state, detail = _wait_terminal(mgr, run_id)
    assert state == "CANCELED", detail
    # 取消发生在 enable_arms 之前，绝不能再调用 enable_arms
    assert "enable_arms" not in events
    assert env.step_calls == 0
    assert env.closed is True



