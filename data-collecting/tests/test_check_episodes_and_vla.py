from contextlib import closing, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_SCRIPT = REPO_ROOT / "data-collecting" / "scripts" / "check_episodes.py"
PREPARE_SCRIPT = REPO_ROOT / "vla" / "scripts" / "prepare_data.py"
VLA_SRC = REPO_ROOT / "vla" / "src"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_jpeg(width: int = 64, height: int = 48, fill: int = 120) -> bytes:
    img = np.full((height, width, 3), fill, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _create_episode_db(
    path: Path,
    *,
    num_frames: int = 4,
    dt: float = 1.0 / 30.0,
    width: int = 64,
    height: int = 48,
    mock: bool = False,
    unpaired_idx: int | None = None,
    missing_image: bool = False,
    base_time: float = 1700000000.0,
) -> Path:
    jpeg = _make_jpeg(width, height)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            """
            CREATE TABLE metadata (value TEXT NOT NULL);
            CREATE TABLE samples (idx INTEGER PRIMARY KEY, timestamp REAL NOT NULL, value TEXT NOT NULL);
            CREATE TABLE images (camera TEXT NOT NULL, seq INTEGER NOT NULL, jpeg BLOB NOT NULL,
                                 PRIMARY KEY (camera, seq)) WITHOUT ROWID;
            """
        )
        meta = {
            "id": path.stem,
            "cameras": ["front", "left_wrist", "right_wrist"],
            "arms": ["left", "right"],
            "mock": mock,
            "width": width,
            "height": height,
            "fps": 30,
            "max_skew_ms": 35.0,
            "max_gripper_skew_ms": 35.0,
            "frames": num_frames,
            "matched": num_frames if unpaired_idx is None else num_frames - 1,
        }
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(meta),))
        for i in range(num_frames):
            t = base_time + i * dt
            seq = i + 1
            for cam in ("front", "left_wrist", "right_wrist"):
                if missing_image and cam == "right_wrist" and i == 0:
                    continue
                db.execute("INSERT OR IGNORE INTO images VALUES (?, ?, ?)", (cam, seq, jpeg))
            paired = i != unpaired_idx
            sample = {
                "time": t,
                "front_number": seq,
                "paired": paired,
                "missing": [] if paired else ["right_wrist"],
                "cameras": {
                    cam: {"time": t + 0.002, "number": seq, "device_number": seq, "clock": "global_time"}
                    for cam in ("front", "left_wrist", "right_wrist")
                },
                "arms": {
                    side: {
                        "axes": [1.0 * i, -2.0, 3.0, 0.5, -0.5, 4.0, 20.0 + i],
                        "gripper_unit": "mm",
                        "joint_time": t + 0.001,
                        "gripper_time": t + 0.001,
                    }
                    for side in ("left", "right")
                },
                "targets": {},
            }
            db.execute("INSERT INTO samples VALUES (?, ?, ?)", (i, t, json.dumps(sample)))
        db.commit()
    return path


class CheckEpisodesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = _load_module("check_episodes_mod", CHECK_SCRIPT)

    def test_valid_episode_passes_check_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_episode_db(root / "episode-20261206-000001-aaaaaaaa.sqlite3", num_frames=5)
            report = self.checker.check_source(root)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["passed"], 1)
            ep = report["episodes"][0]
            self.assertEqual(ep["frames"], 5)
            self.assertEqual(ep["decoded_unique_images"], 15)
            self.assertEqual(ep["left_gripper_mm"], [20.0, 24.0])

    def test_detects_gap_mock_unpaired_and_missing_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_gap = _create_episode_db(root / "episode-20261206-000001-11111111.sqlite3", dt=0.15)
            p_mock = _create_episode_db(root / "episode-20261206-000002-22222222.sqlite3", mock=True)
            p_unp = _create_episode_db(root / "episode-20261206-000003-33333333.sqlite3", unpaired_idx=1)
            p_img = _create_episode_db(root / "episode-20261206-000004-44444444.sqlite3", missing_image=True)

            self.assertFalse(self.checker.check_episode(p_gap)["ok"])
            self.assertFalse(self.checker.check_episode(p_mock)["ok"])
            self.assertTrue(self.checker.check_episode(p_mock, allow_mock=True)["ok"])
            self.assertFalse(self.checker.check_episode(p_unp)["ok"])
            self.assertFalse(self.checker.check_episode(p_img)["ok"])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(self.checker.main(["--source", str(p_gap), "--json"]), 1)


class PrepareAndPiperDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if str(VLA_SRC) not in sys.path:
            sys.path.insert(0, str(VLA_SRC))
        from openpi.training import piper_sqlite

        cls.piper_sqlite = piper_sqlite
        cls.prepare_mod = _load_module("prepare_data_mod", PREPARE_SCRIPT)

    def test_task_switch_preserves_feedback_pairs_and_limits_action_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _create_episode_db(root / "episode-test.sqlite3", num_frames=6)
            out = root / "prepared"
            tasks = {path.stem: [{"start_frame": 0, "task": "打开收纳盒"},
                                 {"start_frame": 2, "task": "将积木放进收纳盒"}]}
            with redirect_stdout(io.StringIO()):
                self.prepare_mod.prepare(root, out, tasks, report_path=root / "report.json")
            ds = self.piper_sqlite.PiperDataset(out, horizon=3)
            try:
                self.assertEqual(ds.ends, [2, 5])
                self.assertEqual(ds[1]["prompt"], "打开收纳盒")
                self.assertEqual(ds[2]["prompt"], "将积木放进收纳盒")
                np.testing.assert_allclose(ds[1]["actions"][:, 0], np.deg2rad([2, 2, 2]))
                np.testing.assert_allclose(ds[2]["actions"][:, 0], np.deg2rad([3, 4, 5]))
                np.testing.assert_array_equal(ds[1]["actions"][0], ds[2]["state"])
                np.testing.assert_array_equal(ds.episodes[1]["image_seq"][0], [3, 3, 3])
            finally:
                ds.close()

    def test_segment_does_not_overwrite_another_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _create_episode_db(root / "episode-a.sqlite3", num_frames=6)
            _create_episode_db(root / "episode-a.part01.sqlite3", num_frames=6)
            tasks = {"_default": "Pick up the block", path.stem: [
                {"start_frame": 0, "task": "Open the box"},
                {"start_frame": 2, "task": "Move the block"},
            ]}
            with self.assertRaisesRegex(ValueError, "Duplicate episode output"):
                self.prepare_mod.prepare(root, root / "prepared", tasks, report_path=root / "report.json")
            self.assertFalse((root / "prepared/manifest.json").exists())

    def test_invalid_task_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _create_episode_db(root / "episode-test.sqlite3", num_frames=6)
            for bounds in ([], [1], [0, 0], [0, 3, 2], [0, 5], [0, 1.5]):
                tasks = {path.stem: [{"start_frame": i, "task": "Place plate"} for i in bounds]}
                with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                    self.prepare_mod.prepare(root, root / "prepared", tasks, report_path=root / "report.json")

    def test_prepare_supports_default_task_and_dataset_caches_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw"
            out = root / "prepared"
            report_file = root / "data_validation.json"
            src.mkdir()
            _create_episode_db(src / "episode-20261206-000001-aaaaaaaa.sqlite3", num_frames=4)
            _create_episode_db(src / "episode-20261206-000002-bbbbbbbb.sqlite3", num_frames=4)

            with self.assertRaises(ValueError):
                self.prepare_mod.prepare(src, out, {}, allow_placeholder=False, report_path=report_file)

            # 测试 tasks.json 中的 _default 兜底及单条覆盖
            with redirect_stdout(io.StringIO()):
                self.prepare_mod.prepare(
                    src,
                    out,
                    {
                        "_default": "Pick up the red cube.",
                        "episode-20261206-000002-bbbbbbbb": "Place the blue cup.",
                    },
                    report_path=report_file,
                )
            self.assertTrue(report_file.is_file())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["episodes"][0]["task"], "Pick up the red cube.")
            self.assertEqual(manifest["episodes"][1]["task"], "Place the blue cup.")
            self.assertFalse(any(ep["placeholder_task"] for ep in manifest["episodes"]))

            # 测试 --default-task 优先覆盖 _default，但低于单条显式配置
            out2 = root / "prepared2"
            with redirect_stdout(io.StringIO()):
                self.prepare_mod.prepare(
                    src,
                    out2,
                    {
                        "_default": "Fallback task",
                        "episode-20261206-000002-bbbbbbbb": "Place the blue cup.",
                    },
                    default_task="CLI default task",
                    report_path=report_file,
                )
            manifest2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest2["episodes"][0]["task"], "CLI default task")
            self.assertEqual(manifest2["episodes"][1]["task"], "Place the blue cup.")

            # 验证 PiperDataset 连接缓存、LRU 上限、PID 变化隔离和 pickle 安全
            real_connect = self.piper_sqlite.connect
            open_calls = []

            def counting_connect(path):
                open_calls.append(Path(path).resolve())
                return real_connect(path)

            with patch.object(self.piper_sqlite, "connect", side_effect=counting_connect):
                ds = self.piper_sqlite.PiperDataset(out, horizon=5, max_open_dbs=1)
                try:
                    self.assertEqual(len(ds), 6)
                    s0 = ds[0]
                    s1 = ds[1]
                    self.assertEqual(s0["state"].shape, (14,))
                    self.assertEqual(s0["actions"].shape, (5, 14))
                    self.assertEqual(s1["images"]["cam_high"].shape, (3, 48, 64))
                    # 同一 episode 连续读取两次只打开一次连接
                    self.assertEqual(len(open_calls), 1)

                    # 读取第二个 episode 触发 LRU 淘汰，连接数仍受 max_open_dbs=1 限制
                    _ = ds[3]
                    self.assertEqual(len(open_calls), 2)
                    self.assertEqual(len(ds._db_cache), 1)

                    # The simulated parent still owns the old connection in this process.
                    with closing(next(iter(ds._db_cache.values()))):
                        ds._db_pid = os.getpid() + 99999
                        _ = ds[4]
                    self.assertEqual(len(open_calls), 3)
                    self.assertEqual(ds._db_pid, os.getpid())

                    # 模拟 spawn worker pickle 往返
                    restored = pickle.loads(pickle.dumps(ds))
                    try:
                        self.assertEqual(len(restored._db_cache), 0)
                        s_restored = restored[0]
                        self.assertEqual(s_restored["prompt"], "Pick up the red cube.")
                    finally:
                        restored.close()
                finally:
                    ds.close()
                    self.assertEqual(len(ds._db_cache), 0)


if __name__ == "__main__":
    unittest.main()
