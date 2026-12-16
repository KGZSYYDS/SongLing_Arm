"""Read-only adapter for the desktop collector's synchronized SQLite episodes."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np

CAMERAS = ('front', 'left_wrist', 'right_wrist')

def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)

def vector(arms):
    result = []
    for name in ('left', 'right'):
        arm = arms[name]
        axes = np.asarray(arm['axes'], dtype=np.float32)
        if axes.shape != (7,) or not np.isfinite(axes).all():
            raise ValueError(f'Invalid axes for {name}')
        if arm['gripper_unit'] != 'mm':
            raise ValueError('Expected width in mm; angle grippers need a separate adapter')
        result.extend([*np.deg2rad(axes[:6]), axes[6] / 1000])
    return np.asarray(result, dtype=np.float32)

class PiperDataset:
    def __init__(self, root, horizon=50, max_open_dbs=32):
        self.root = Path(root).resolve()
        self.manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        self.horizon = horizon
        self._max_open_dbs = max(1, int(max_open_dbs))
        self._db_pid = os.getpid()
        self._db_cache: OrderedDict[Path, sqlite3.Connection] = OrderedDict()
        self.episodes = []
        self.ends = []
        for info in self.manifest['episodes']:
            with np.load(self.root / info['arrays']) as f:
                ep = {k: f[k] for k in f.files}
            ep['info'] = info
            self.episodes.append(ep)
            self.ends.append((self.ends[-1] if self.ends else 0) + len(ep['state']))
        if not self.ends or not self.ends[-1]:
            raise ValueError('Empty training dataset')

    def _get_connection(self, path: Path) -> sqlite3.Connection:
        pid = os.getpid()
        if self._db_pid != pid:
            # fork 后的子进程不碰父进程连接，重新建立本进程独立的只读连接缓存。
            self._db_cache = OrderedDict()
            self._db_pid = pid
        resolved = path.resolve()
        conn = self._db_cache.get(resolved)
        if conn is not None:
            self._db_cache.move_to_end(resolved)
            return conn
        if len(self._db_cache) >= self._max_open_dbs:
            _, oldest = self._db_cache.popitem(last=False)
            oldest.close()
        conn = connect(resolved)
        self._db_cache[resolved] = conn
        return conn

    def close(self):
        if getattr(self, '_db_pid', None) == os.getpid():
            for conn in self._db_cache.values():
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
        self._db_cache.clear()

    def __del__(self):
        if hasattr(self, '_db_cache'):
            self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_db_cache'] = OrderedDict()
        state['_db_pid'] = -1
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._db_cache = OrderedDict()
        self._db_pid = os.getpid()

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        index = int(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        e = int(np.searchsorted(self.ends, index, side='right'))
        return self.episodes[e], index - (self.ends[e-1] if e else 0)

    def __getitem__(self, index):
        ep, i = self.locate(index)
        ids = np.minimum(np.arange(i, i + self.horizon), len(ep['action']) - 1)
        images = {}
        db = self._get_connection(self.root / ep['info']['source'])
        for c, name in enumerate(CAMERAS):
            row = db.execute('SELECT jpeg FROM images WHERE camera=? AND seq=?',
                             (name, int(ep['image_seq'][i, c]))).fetchone()
            if row is None:
                raise ValueError(f'Missing {name} frame')
            image = cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Undecodable JPEG')
            images[('cam_high', 'cam_left_wrist', 'cam_right_wrist')[c]] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2,0,1)
        return {'state': ep['state'][i].copy(), 'actions': ep['action'][ids].copy(),
                'images': images, 'prompt': ep['info']['task']}
