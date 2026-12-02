"""Streaming statistics over all training frames, including episode-tail padding."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]

def compute(ds,destination):
    import numpy as np
    from openpi.shared import normalize
    states,actions=normalize.RunningStats(),normalize.RunningStats()
    for ep in ds.episodes:
        states.update(ep['state'])
        a=ep['action']
        for start in range(0,len(a),256):
            ids=np.minimum(np.arange(start,min(start+256,len(a)))[:,None]+np.arange(ds.horizon),len(a)-1)
            actions.update(a[ids])
    normalize.save(destination,{'state':states.get_statistics(),'actions':actions.get_statistics()})

if __name__=='__main__':
    from openpi.training import config
    from openpi.training.piper_sqlite import PiperDataset
    cfg=config.get_config('pi05_piper_full')
    compute(PiperDataset(cfg.data.repo_id.removeprefix('piper_sqlite:'),50),cfg.assets_dirs/'piper')
