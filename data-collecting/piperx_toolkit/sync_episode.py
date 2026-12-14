"""Record front-clocked diagnostic episodes and retrieve their original samples."""
from __future__ import annotations

import base64
from contextlib import closing
import json
from pathlib import Path
from queue import Empty, Full, Queue
import re
import shutil
import sqlite3
import threading
import time
from uuid import uuid4

from .sync_monitor import Match, chart_row, sample_view


EPISODE_ID = re.compile(r"episode-\d{8}-\d{6}-[a-f0-9]{8}")


class EpisodeWriter:
    """A bounded writer queue keeps disk writes out of the sensor threads."""

    def __init__(self, root: Path, info: dict):
        self.id = time.strftime("episode-%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        self.path = root / f"{self.id}.sqlite3"
        self.pending_path = root / f"{self.id}.sqlite3.partial"
        self.info = {**info, "id": self.id, "created_at": time.time(), "version": 1}
        self.queue: Queue[Match] = Queue(maxsize=120)
        self.finalize = threading.Event()
        self.done = threading.Event()
        self.discard_requested = threading.Event()
        self.discarded = False
        self.completion_lock = threading.Lock()
        self.error: str | None = None
        self.count = 0
        self.matched = 0
        # 使用非 daemon 线程确保正常退出时不会截断正在落盘的 SQLite 事务
        threading.Thread(target=self.write, daemon=False, name="episode-writer").start()

    def submit(self, match: Match) -> bool:
        with self.completion_lock:
            if self.finalize.is_set() or self.done.is_set():
                return False
            try:
                self.queue.put_nowait(match)
            except Full:
                self.error = "磁盘写入跟不上采样，已停止录制，部分数据保留为 .partial"
                self.finalize.set()
                return False
            return True

    def stop(self) -> None:
        with self.completion_lock:
            self.finalize.set()

    def discard(self) -> None:
        """Discard only this writer, including a save that just finished racing us."""
        with self.completion_lock:
            if self.discarded:
                return
            self.discard_requested.set()
            self.finalize.set()
            if self.done.is_set():
                # The DB is already closed. Keep cleanup asynchronous for the UI.
                self.done.clear()
                threading.Thread(target=self.finish, daemon=True, name="episode-discard").start()

    def status(self) -> dict:
        with self.completion_lock:
            done = self.done.is_set()
            deleting = self.discard_requested.is_set()
            return {
                "id": self.id,
                "active": not self.finalize.is_set() and not done,
                "finishing": self.finalize.is_set() and not done,
                "saved": done and not deleting and self.error is None,
                "discarding": deleting and not done,
                "discarded": self.discarded,
                "frames": self.count,
                "matched": self.matched,
                "error": self.error,
            }

    def finish(self, *, complete: bool = True) -> None:
        """Called only after SQLite is closed; serialize rename and deletion."""
        with self.completion_lock:
            try:
                if self.discard_requested.is_set():
                    # Exact paths owned by this writer: never enumerate/delete episodes.
                    self.pending_path.unlink(missing_ok=True)
                    self.path.unlink(missing_ok=True)
                    self.discarded = True
                    self.error = None
                    while True:
                        try:
                            self.queue.get_nowait()
                        except Empty:
                            break
                elif complete and self.error is None and self.count > 0:
                    self.pending_path.replace(self.path)
                elif self.error is None:
                    self.error = "未录到有效帧或写盘未正常完成，保留 .partial 供排查"
            except OSError as exc:
                self.error = f"删除本次录制失败：{exc}" if self.discard_requested.is_set() else str(exc)
            finally:
                self.finalize.set()
                self.done.set()

    def write(self) -> None:
        first_time = None
        last_time = None
        complete = False
        try:
            with closing(sqlite3.connect(self.pending_path)) as db:
                db.execute("PRAGMA journal_mode=DELETE")
                db.execute("PRAGMA synchronous=FULL")
                db.executescript("""
                    CREATE TABLE metadata (value TEXT NOT NULL);
                    CREATE TABLE samples (idx INTEGER PRIMARY KEY, timestamp REAL NOT NULL, value TEXT NOT NULL);
                    CREATE TABLE images (camera TEXT NOT NULL, seq INTEGER NOT NULL, jpeg BLOB NOT NULL,
                                         PRIMARY KEY (camera, seq)) WITHOUT ROWID;
                """)
                while not (self.finalize.is_set() and self.queue.empty()):
                    if self.discard_requested.is_set():
                        break
                    try:
                        match = self.queue.get(timeout=0.1)
                    except Empty:
                        db.commit()
                        continue
                    payload = sample_view(match)
                    for name, frame in match.cameras.items():
                        if frame is not None:
                            db.execute("INSERT OR IGNORE INTO images VALUES (?, ?, ?)",
                                       (name, frame.number, frame.jpeg))
                    stamp = match.anchor.timestamp
                    db.execute("INSERT INTO samples VALUES (?, ?, ?)",
                               (self.count, stamp, json.dumps(payload, allow_nan=False)))
                    if first_time is None:
                        first_time = stamp
                    last_time = stamp
                    self.count += 1
                    self.matched += int(match.paired)
                    if self.count % 16 == 0:
                        db.commit()
                if not self.discard_requested.is_set():
                    duration = max(0.0, last_time - first_time) if first_time is not None else 0.0
                    info = {**self.info, "frames": self.count, "matched": self.matched, "duration": duration}
                    db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(info, allow_nan=False),))
                    db.commit()
                    complete = True
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.finish(complete=complete)


def _expected_mount_point(path: Path) -> Path | None:
    """当目标路径位于 /media/<user>/<vol> 或 /mnt/<vol> 下时返回预期挂载点。"""
    parts = path.resolve(strict=False).parts
    if len(parts) >= 4 and parts[1] == "media":
        return Path("/", parts[1], parts[2], parts[3])
    if len(parts) >= 3 and parts[1] == "mnt":
        return Path("/", parts[1], parts[2])
    return None


class EpisodeStore:
    def __init__(self, root: Path, *, min_free_bytes: int = 2 * 1024**3, check_mount: bool = True):
        self.root = root.resolve(strict=False)
        self.diagnostics = self.root / "diagnostics"
        self.min_free_bytes = max(0, int(min_free_bytes))
        self.check_mount = bool(check_mount)

    def check_storage_ready(self) -> None:
        if self.check_mount:
            mount = _expected_mount_point(self.root)
            if mount is not None and not mount.is_mount():
                raise RuntimeError(f"数据盘未挂载：{mount}，已阻止落盘以避免写满根分区")
        probe = self.root
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        free_bytes = shutil.disk_usage(probe).free
        if free_bytes < self.min_free_bytes:
            free_gb = free_bytes / (1024**3)
            need_gb = self.min_free_bytes / (1024**3)
            raise RuntimeError(f"目标磁盘剩余空间不足（当前 {free_gb:.2f} GiB < 最低要求 {need_gb:.2f} GiB）：{self.root}")

    def start(self, info: dict) -> EpisodeWriter:
        self.check_storage_ready()
        self.root.mkdir(parents=True, exist_ok=True)
        return EpisodeWriter(self.root, info)

    def list(self) -> list[dict]:
        episodes = []
        ids = {path.stem for directory in (self.root, self.diagnostics)
               for path in directory.glob("episode-*.sqlite3")}
        for episode_id in sorted(ids, reverse=True):
            if not EPISODE_ID.fullmatch(episode_id):
                continue
            try:
                with closing(self.open_read(episode_id)) as db:
                    episodes.append(self.metadata(db))
            except (OSError, sqlite3.Error, ValueError):
                continue
        return episodes

    def open_read(self, episode_id: str) -> sqlite3.Connection:
        if not EPISODE_ID.fullmatch(episode_id):
            raise FileNotFoundError("找不到该 episode")
        path = self.root / f"{episode_id}.sqlite3"
        if not path.is_file():
            path = self.diagnostics / path.name
        if not path.is_file():
            raise FileNotFoundError("找不到该 episode")
        return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)

    @staticmethod
    def metadata(db: sqlite3.Connection) -> dict:
        row = db.execute("SELECT value FROM metadata").fetchone()
        if row is None:
            raise ValueError("Episode 缺少元数据")
        return json.loads(row[0])

    def read_frame(self, episode_id: str, index: int, *, desktop: bool = False) -> dict:
        with closing(self.open_read(episode_id)) as db:
            info = self.metadata(db)
            row = db.execute("SELECT timestamp, value FROM samples WHERE idx = ?", (index,)).fetchone()
            if row is None:
                raise IndexError("帧序号超出范围")
            timestamp, value = row
            sample = json.loads(value)
            for name, frame in sample["cameras"].items():
                if frame is not None:
                    image = db.execute("SELECT jpeg FROM images WHERE camera=? AND seq=?",
                                       (name, frame["number"])).fetchone()
                    if image is None:
                        raise ValueError(f"Episode 缺少 {name} 图像")
                    frame["jpeg"] = image[0] if desktop else base64.b64encode(image[0]).decode("ascii")
            history = [
                chart_row(json.loads(history_row[0]))
                for history_row in db.execute(
                    "SELECT value FROM samples WHERE idx BETWEEN ? AND ? AND timestamp >= ? ORDER BY idx",
                    (max(0, index - 1000), index, timestamp - 6),
                )
            ]
            next_row = db.execute("SELECT timestamp FROM samples WHERE idx = ?", (index + 1,)).fetchone()
            return {
                "episode": info,
                "index": index,
                "sample": sample,
                "history": history,
                "next_delay_ms": max(0.0, (next_row[0] - timestamp) * 1000) if next_row else None,
            }
