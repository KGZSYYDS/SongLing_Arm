"""覆盖代码隐患审计中复现的全部高危问题回归测试。"""
from __future__ import annotations

from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from piperx_toolkit.deploy.openpi_remote import OpenPIRemotePolicy
from piperx_toolkit.deploy.policy_runner import BimanualActionSmoother
from piperx_toolkit.sync_episode import EpisodeStore
from piperx_toolkit.sync_monitor import (
    CAMERA_NAMES,
    CameraMatcher,
    Frame,
    GripperSample,
    JointAssembler,
    JointSample,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_episode(
    db_path: Path,
    *,
    fps: float = 30.0,
    n_frames: int = 45,
    include_targets: bool = True,
) -> None:
    """生成带真实 JPEG、双臂反馈与可选主臂 targets 的测试 SQLite。"""
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    jpg = buf.tobytes()

    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(
            """
            CREATE TABLE metadata (value TEXT NOT NULL);
            CREATE TABLE samples (idx INTEGER PRIMARY KEY, timestamp REAL NOT NULL, value TEXT NOT NULL);
            CREATE TABLE images (camera TEXT NOT NULL, seq INTEGER NOT NULL, jpeg BLOB NOT NULL,
                                 PRIMARY KEY (camera, seq)) WITHOUT ROWID;
            """
        )
        t0 = 1_700_000_000.0
        dt = 1.0 / fps
        for i in range(n_frames):
            ts = t0 + i * dt
            cameras = {}
            for cam in CAMERA_NAMES:
                seq = i + 1
                db.execute("INSERT INTO images VALUES (?, ?, ?)", (cam, seq, jpg))
                cameras[cam] = {
                    "time": ts,
                    "number": seq,
                    "device_number": seq,
                    "clock": "global_time",
                    "delta_ms": 0.0,
                }
            left_fb = [float(i) * 0.1] * 6 + [20.0 + (i % 5)]
            right_fb = [float(i) * 0.2] * 6 + [30.0 + (i % 5)]
            left_tg = [float(i) * 0.1 + 1.0] * 6 + [0.0 if i > n_frames // 2 else 50.0]
            right_tg = [float(i) * 0.2 + 1.0] * 6 + [5.0 if i > n_frames // 2 else 45.0]
            arms = {
                "left": {"axes": left_fb, "gripper_unit": "mm", "joint_time": ts, "gripper_time": ts},
                "right": {"axes": right_fb, "gripper_unit": "mm", "joint_time": ts, "gripper_time": ts},
            }
            if include_targets:
                targets = {
                    "left": {"axes": left_tg, "gripper_unit": "mm", "joint_time": ts, "gripper_time": ts},
                    "right": {"axes": right_tg, "gripper_unit": "mm", "joint_time": ts, "gripper_time": ts},
                }
            else:
                targets = {
                    "left": {"axes": [None] * 7, "gripper_unit": None, "joint_time": None, "gripper_time": None},
                    "right": {"axes": [None] * 7, "gripper_unit": None, "joint_time": None, "gripper_time": None},
                }
            payload = {
                "time": ts,
                "front_number": i + 1,
                "paired": True,
                "missing": [],
                "cameras": cameras,
                "arms": arms,
                "targets": targets,
            }
            db.execute("INSERT INTO samples VALUES (?, ?, ?)", (i, ts, json.dumps(payload)))
        meta = {
            "id": db_path.stem,
            "cameras": list(CAMERA_NAMES),
            "arms": ["left", "right"],
            "mock": False,
            "width": 64,
            "height": 64,
            "fps": 30,
            "max_skew_ms": 35.0,
            "max_gripper_skew_ms": 35.0,
            "frames": n_frames,
            "matched": n_frames,
            "duration": (n_frames - 1) * dt,
        }
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
        db.commit()


class AuditRegressionTests(unittest.TestCase):
    def test_required_targets_rejects_missing_and_waits_for_leader(self):
        matcher = CameraMatcher(
            ("front",),
            ("left", "right"),
            max_skew=0.035,
            required_targets=("left", "right"),
        )
        for arm in ("left", "right"):
            matcher.push_joint(arm, JointSample(10.000, (1.0,) * 6, 0.001))
            matcher.push_gripper(arm, GripperSample(10.000, 30.0))
        matcher.push_frame("front", Frame(10.000, 1, b"jpg", "global_time"), 100.0)
        # 尚未到 deadline 且主臂目标未到达，必须等待
        self.assertEqual(matcher.resolve(100.01), [])
        # 超时后产出未配对帧，missing 明确列出 4 项主臂目标缺失
        [match] = matcher.resolve(100.5)
        self.assertFalse(match.paired)
        self.assertEqual(
            set(match.missing),
            {"left_target_joints", "left_target_gripper", "right_target_joints", "right_target_gripper"},
        )

        # 补齐双臂目标后必须配对成功
        matcher2 = CameraMatcher(
            ("front",),
            ("left", "right"),
            max_skew=0.035,
            required_targets=("left", "right"),
        )
        for arm in ("left", "right"):
            matcher2.push_joint(arm, JointSample(20.000, (1.0,) * 6, 0.001))
            matcher2.push_gripper(arm, GripperSample(20.000, 30.0))
            matcher2.push_joint(arm, JointSample(20.002, (2.0,) * 6, 0.001), leader=True)
            matcher2.push_gripper(arm, GripperSample(20.002, 10.0), leader=True)
        matcher2.push_frame("front", Frame(20.000, 1, b"jpg", "global_time"), 200.0)
        [ok_match] = matcher2.resolve(200.01)
        self.assertTrue(ok_match.paired)

    def test_hold_targets_zoh_preserves_last_leader_command_during_static_hold(self):
        from piperx_toolkit.sync_monitor import sample_view

        matcher = CameraMatcher(
            ("front",),
            ("left", "right"),
            max_skew=0.035,
            required_targets=("left", "right"),
            hold_targets=True,
        )
        # t=10s：左臂夹住 6mm 盘沿，主臂下发 0mm 夹紧目标；右臂尚未收到目标
        matcher.push_joint("left", JointSample(10.0, (1.0,) * 6, 0.001))
        matcher.push_gripper("left", GripperSample(10.0, 6.0))
        matcher.push_joint("left", JointSample(10.0, (1.2,) * 6, 0.001), leader=True)
        matcher.push_gripper("left", GripperSample(10.0, 0.0), leader=True)
        matcher.push_joint("right", JointSample(10.0, (2.0,) * 6, 0.001))
        matcher.push_gripper("right", GripperSample(10.0, 40.0))
        matcher.push_frame("front", Frame(10.0, 1, b"jpg", "global_time"), 100.0)
        # 右臂从未收到过主臂目标 -> 仍必须拒绝配对
        [m0] = matcher.resolve(100.001)
        self.assertFalse(m0.paired)
        self.assertEqual(set(m0.missing), {"right_target_joints", "right_target_gripper"})

        # t=10.1s：右臂轻晃激活一次目标
        matcher.push_joint("right", JointSample(10.1, (2.1,) * 6, 0.001), leader=True)
        matcher.push_gripper("right", GripperSample(10.1, 35.0), leader=True)

        # t=15.0s（端盘子静止 5 秒后）：左主臂完全停发 CAN，仅从臂与相机持续到达
        matcher.push_joint("left", JointSample(15.0, (1.0,) * 6, 0.001))
        matcher.push_gripper("left", GripperSample(15.0, 6.0))
        matcher.push_joint("right", JointSample(15.0, (2.5,) * 6, 0.001))
        matcher.push_gripper("right", GripperSample(15.0, 20.0))
        matcher.push_joint("right", JointSample(15.0, (2.6,) * 6, 0.001), leader=True)
        matcher.push_gripper("right", GripperSample(15.0, 10.0), leader=True)
        matcher.push_frame("front", Frame(15.0, 2, b"jpg", "global_time"), 105.0)

        # 不应白等 120ms，立刻配对成功，且左臂零阶保持主臂的 0.0mm 夹紧目标（绝不回退成从臂 6.0mm）
        [m1] = matcher.resolve(105.001)
        self.assertTrue(m1.paired)
        view = sample_view(m1)
        self.assertEqual(view["arms"]["left"]["axes"][6], 6.0)
        self.assertEqual(view["targets"]["left"]["axes"][6], 0.0)
        self.assertTrue(view["targets"]["left"].get("joint_held"))
        self.assertTrue(view["targets"]["left"].get("gripper_held"))
        self.assertFalse(view["targets"]["right"].get("joint_held", False))

        # 验证 check_episodes 与 prepare_data 均正确接收零阶保持帧并导出 0.0m 动作标签
        check_mod = _load_module("check_episodes_zoh_mod", REPO_ROOT / "data-collecting/scripts/check_episodes.py")
        sys.path.insert(0, str(REPO_ROOT / "vla/src"))
        prep_mod = _load_module("prepare_data_zoh_mod", REPO_ROOT / "vla/scripts/prepare_data.py")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "episode-20261213-000010-eeeeeeee.sqlite3"
            _make_synthetic_episode(ep, fps=30.0, n_frames=40, include_targets=True)
            with closing(sqlite3.connect(ep)) as db, db:
                rows = db.execute("SELECT idx, timestamp, value FROM samples ORDER BY idx").fetchall()
                t0 = rows[0][1]
                for idx, ts, val in rows:
                    if idx >= 10:
                        s = json.loads(val)
                        s["arms"]["left"]["axes"][6] = 6.0
                        s["targets"]["left"]["axes"][6] = 0.0
                        s["targets"]["left"]["joint_time"] = t0
                        s["targets"]["left"]["gripper_time"] = t0
                        s["targets"]["left"]["joint_held"] = True
                        s["targets"]["left"]["gripper_held"] = True
                        db.execute("UPDATE samples SET value=? WHERE idx=?", (json.dumps(s), idx))
                db.commit()
            res = check_mod.check_episode(ep, require_targets=True)
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["held_target_frames"], 30)

            src = root / "src"
            src.mkdir()
            ep.rename(src / ep.name)
            out = root / "out"
            prep_mod.prepare(src, out, {"_default": "hold plate"}, report_path=root / "r.json", action_source="targets")
            with np.load(out / f"{ep.stem}.npz") as f:
                self.assertAlmostEqual(float(f["state"][20, 6]), 0.006, places=5)
                self.assertAlmostEqual(float(f["action"][20, 6]), 0.0, places=5)

    def test_joint_assembler_blocks_cross_cycle_packet_mixing(self):
        arm = JointAssembler(max_span=0.015)
        p9 = struct.pack(">ii", 9000, 9000)
        p10 = struct.pack(">ii", 10000, 10000)
        # 第 9 周期丢了 J1/J2(0x2A5)，先收到 J3/J4 与 J5/J6
        self.assertIsNone(arm.feed(0x2A6, p9, 10.001))
        self.assertIsNone(arm.feed(0x2A7, p9, 10.002))
        # 第 10 周期起始包 J1/J2(0x2A5) 到来：必须清空第 9 周期残包，绝不拼出 (10,10,9,9,9,9)
        self.assertIsNone(arm.feed(0x2A5, p10, 10.005))
        self.assertEqual(arm.skipped, 1)
        self.assertIsNone(arm.feed(0x2A6, p10, 10.006))
        sample = arm.feed(0x2A7, p10, 10.007)
        self.assertIsNotNone(sample)
        self.assertEqual(sample.axes, (10.0, 10.0, 10.0, 10.0, 10.0, 10.0))

        # 对称场景：第 9 周期仅收到 J1/J2(t=20.000)，第 10 周期丢了 J1/J2 只收到 J3/J4(20.005) 和 J5/J6(20.006)
        # 相邻子包间隔 5ms > max_pair_gap(3.5ms)，必须清空旧包，绝不拼出 (9,9,10,10,10,10)
        arm2 = JointAssembler(max_span=0.015)
        self.assertIsNone(arm2.feed(0x2A5, p9, 20.000))
        self.assertIsNone(arm2.feed(0x2A6, p10, 20.005))
        self.assertIsNone(arm2.feed(0x2A7, p10, 20.006))
        self.assertGreaterEqual(arm2.skipped, 1)

    def test_check_episodes_catches_wrist_local_1s_drop_to_15fps(self):
        check_mod = _load_module("check_episodes_wrist_mod", REPO_ROOT / "data-collecting/scripts/check_episodes.py")
        with TemporaryDirectory() as tmp:
            ep = Path(tmp) / "episode-20261213-000009-dddddddd.sqlite3"
            _make_synthetic_episode(ep, fps=30.0, n_frames=120, include_targets=True)
            # 将右腕第 30..59 帧（1 秒）改为偶数帧复用，模拟局部 1s 掉到 15fps，整体仍 >26fps
            with closing(sqlite3.connect(ep)) as db, db:
                rows = db.execute("SELECT idx, value FROM samples ORDER BY idx").fetchall()
                for idx, val in rows:
                    if 30 <= idx < 60 and idx % 2 == 1:
                        sample = json.loads(val)
                        prev = json.loads(rows[idx - 1][1])
                        sample["cameras"]["right_wrist"] = prev["cameras"]["right_wrist"]
                        db.execute("UPDATE samples SET value=? WHERE idx=?", (json.dumps(sample), idx))
                db.commit()
            res = check_mod.check_episode(ep, require_targets=True, min_unique_fps=25.0)
            self.assertFalse(res["ok"])
            self.assertTrue(any("right_wrist" in e and "1s 窗口" in e for e in res["errors"]), res["errors"])

    def test_episode_store_checks_mount_and_free_space(self):
        store_bad_mount = EpisodeStore(Path("/media/test/__unmounted_test_vol__/raw"))
        with patch.object(type(store_bad_mount.root), "is_mount", return_value=False), self.assertRaisesRegex(RuntimeError, "未挂载"):
            store_bad_mount.check_storage_ready()

        with TemporaryDirectory() as tmp:
            store_low = EpisodeStore(Path(tmp), min_free_bytes=10**18, check_mount=False)
            with self.assertRaisesRegex(RuntimeError, "剩余空间不足"):
                store_low.check_storage_ready()

    def test_episode_writer_refuses_to_publish_empty_episode(self):
        with TemporaryDirectory() as tmp:
            store = EpisodeStore(Path(tmp), min_free_bytes=0, check_mount=False)
            writer = store.start({"cameras": ["front"], "arms": [], "mock": True})
            writer.stop()
            writer.done.wait(3.0)
            self.assertFalse(writer.path.exists())
            self.assertIsNotNone(writer.error)

    def test_check_episodes_and_prepare_data_reject_15fps_and_support_targets_shift0(self):
        check_mod = _load_module("check_episodes_mod", REPO_ROOT / "data-collecting/scripts/check_episodes.py")
        sys.path.insert(0, str(REPO_ROOT / "vla/src"))
        prep_mod = _load_module("prepare_data_mod", REPO_ROOT / "vla/scripts/prepare_data.py")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep15 = root / "episode-20261213-000001-aaaaaaaa.sqlite3"
            ep30 = root / "episode-20261213-000002-bbbbbbbb.sqlite3"
            _make_synthetic_episode(ep15, fps=15.0, n_frames=30, include_targets=True)
            _make_synthetic_episode(ep30, fps=30.0, n_frames=45, include_targets=True)

            # 15fps 必须被 check_episodes 拦截
            res15 = check_mod.check_episode(ep15, require_targets=True)
            self.assertFalse(res15["ok"])
            self.assertTrue(any("帧率" in e for e in res15["errors"]), res15["errors"])

            # 30fps 带双臂 targets 必须通过 check_episodes
            res30 = check_mod.check_episode(ep30, require_targets=True)
            self.assertTrue(res30["ok"], res30["errors"])
            self.assertEqual(res30["complete_targets"], 45)

            # 15fps 必须被 prepare_data 拦截
            src15 = root / "src15"
            src15.mkdir()
            ep15.rename(src15 / ep15.name)
            with self.assertRaisesRegex(ValueError, "unique FPS"):
                prep_mod.prepare(
                    src15,
                    root / "out15",
                    {"_default": "test task"},
                    report_path=root / "r15.json",
                    action_source="targets",
                )

            # 30fps targets shift=0 精确对齐
            src30 = root / "src30"
            src30.mkdir()
            ep30.rename(src30 / ep30.name)
            out30 = root / "out30"
            prep_mod.prepare(
                src30,
                out30,
                {"_default": "test task"},
                report_path=root / "r30.json",
                action_source="targets",
                task_id="plate_candy_v1",
            )
            manifest = json.loads((out30 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["action_source"], "targets")
            self.assertEqual(manifest["action_shift_frames"], 0)
            self.assertEqual(manifest["task_id"], "plate_candy_v1")
            with np.load(out30 / f"{ep30.stem}.npz") as f:
                self.assertEqual(f["state"].shape, (45, 14))
                self.assertEqual(f["action"].shape, (45, 14))
                # 第 0 帧左夹爪目标 50mm -> 0.05m，反馈 20mm -> 0.02m
                self.assertAlmostEqual(float(f["state"][0, 6]), 0.02, places=5)
                self.assertAlmostEqual(float(f["action"][0, 6]), 0.05, places=5)

            # 默认禁止用不同 action_source 覆盖已有 manifest
            with self.assertRaises(FileExistsError):
                prep_mod.prepare(
                    src30,
                    out30,
                    {"_default": "test task"},
                    report_path=root / "r30_dup.json",
                    action_source="future_feedback",
                    task_id="plate_candy_v1",
                )

    def test_openpi_remote_async_truncates_and_keeps_grippers_unblended(self):
        policy = OpenPIRemotePolicy.__new__(OpenPIRemotePolicy)
        policy.prompt = "   "
        policy.observation_format = "aloha"
        policy.resize = 224
        policy.chunk_size = 50
        policy.exec_chunk_size = 10
        policy.prefetch_lead_steps = 4
        policy.blend_steps = 4
        policy.gripper_indices = (6, 13)
        policy._step_index = 5
        policy._next_prefetch_step = 0
        from collections import deque

        # 旧队列全 0（夹爪 0.0）
        policy.action_queue = deque([np.zeros(14, dtype=np.float32) for _ in range(10)])
        # 新预测 30 步：关节 1.0，夹爪 0.05
        new_chunk = []
        for k in range(30):
            a = np.full(14, 1.0 + 0.01 * k, dtype=np.float32)
            a[6] = 0.05
            a[13] = 0.06
            new_chunk.append(a)

        first = policy._install_async_chunk(new_chunk, elapsed_steps=3)
        # 1. exec_chunk_size=10 => 返回首步后队列仅剩 9 步（而非 26 步）
        self.assertEqual(len(policy.action_queue), 9)
        # 2. 夹爪绝不被 blend 稀释，关节被平滑过渡
        self.assertAlmostEqual(float(first[6]), 0.05, places=6)
        self.assertAlmostEqual(float(first[13]), 0.06, places=6)
        self.assertLess(float(first[0]), 0.5)
        # 3. 整块过期直接抛异常
        with self.assertRaisesRegex(RuntimeError, "expired"):
            policy._install_async_chunk(new_chunk, elapsed_steps=30)
        # 4. 空 prompt 不发空字符串键
        obs = policy.make_observation(
            {"front": np.zeros((16, 16, 3), dtype=np.uint8)},
            np.zeros(14, dtype=np.float32),
        )
        self.assertNotIn("prompt", obs)

    def test_smoother_ema_never_exceeds_joint_limit_and_keeps_gripper_unfiltered(self):
        smoother = BimanualActionSmoother(
            action_mode="absolute_joint",
            max_joint_delta_rad=0.08,
            max_gripper_delta=0.05,
            gripper_min=0.0,
            gripper_max=0.07,
            lowpass_alpha=0.5,
        )
        obs = {"left_joint_pos": np.zeros(7, dtype=np.float32)}
        # 模拟 previous 远离 current，旧顺序(先限幅后EMA)会突破 0.08 rad 且拖慢夹爪
        prev = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        target = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05], dtype=np.float32)
        out = smoother.filter({"left": target, "right": None}, obs, {"left": prev, "right": None})["left"]
        assert out is not None
        self.assertLessEqual(float(abs(out[0] - obs["left_joint_pos"][0])), 0.08 + 1e-6)
        self.assertAlmostEqual(float(out[6]), 0.05, places=6)

    def test_deploy_step_parser_and_sqlite_replay_loader(self):
        step_mod = _load_module("deploy_step_mod", REPO_ROOT / "data-collecting/scripts/deploy_openpi_bimanual_step.py")
        args = step_mod.build_parser().parse_args(["--backend", "mock", "--camera-backend", "mock"])
        self.assertIsNone(args.desktop_config)
        self.assertEqual(args.gripper_unit, "meter")
        self.assertEqual(args.observation_format, "aloha")

        replay_mod = _load_module("replay_bi_mod", REPO_ROOT / "data-collecting/scripts/replay_bimanual.py")
        with TemporaryDirectory() as tmp:
            ep_path = Path(tmp) / "episode-20261213-000003-cccccccc.sqlite3"
            _make_synthetic_episode(ep_path, fps=30.0, n_frames=20, include_targets=True)
            ep = replay_mod.load_sqlite_episode(str(ep_path), source="targets")
            self.assertEqual(ep.gripper_unit, "meter")
            self.assertEqual(ep.left_actions.shape, (20, 7))
            self.assertAlmostEqual(float(ep.left_actions[0, 6]), 0.05, places=5)
            self.assertAlmostEqual(float(ep.right_actions[0, 6]), 0.045, places=5)
            self.assertIsNotNone(ep.timestamps)


if __name__ == "__main__":
    unittest.main()
