"""Guarded entry point for full-parameter JAX PI05 fine-tuning."""
import json
import hashlib
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'.cache/openpi'))
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',str(ROOT/'.cache/jax'))

def _sha256(path: Path) -> str:
    with path.open('rb') as f:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(f, 'sha256').hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


if __name__=='__main__':
    from openpi.training import config
    from openpi.training.piper_config import PIPER_CONFIG_NAMES
    cfg=config.cli()
    if cfg.name not in PIPER_CONFIG_NAMES:
        raise ValueError(f'Use one of {", ".join(PIPER_CONFIG_NAMES)} for this robot')
    from openpi.training.piper_sqlite import PiperDataset
    ds=PiperDataset(cfg.data.repo_id.removeprefix('piper_sqlite:'),cfg.model.action_horizon)
    manifest = ds.manifest
    if any(ep['placeholder_task'] for ep in manifest['episodes']):
        raise ValueError('Fill tasks.json with real instructions and rerun prepare_data.py')
    expected_task = os.environ.get('PIPER_TASK_ID', '').strip()
    if expected_task and manifest.get('task_id') != expected_task:
        raise ValueError(f"Task mismatch: manifest task_id={manifest.get('task_id')!r} != PIPER_TASK_ID={expected_task!r}")
    if os.environ.get('PIPER_REQUIRE_TARGETS', '').strip().lower() in {'1', 'true', 'yes'}:
        if manifest.get('action_source') != 'targets':
            raise ValueError(f"Expected action_source='targets', got {manifest.get('action_source')!r}")
    if int(manifest.get('action_horizon', cfg.model.action_horizon)) != int(cfg.model.action_horizon):
        raise ValueError(f"Action horizon mismatch: manifest={manifest.get('action_horizon')} != model={cfg.model.action_horizon}")
    import numpy as np
    for ep in ds.episodes:
        s, a, seq = ep['state'], ep['action'], ep['image_seq']
        if s.ndim != 2 or s.shape[1] != 14 or a.shape != s.shape or seq.shape != (len(s), 3):
            raise ValueError(f"Invalid array shapes in {ep['info']['id']}: state={s.shape}, action={a.shape}, seq={seq.shape}")
        if not (np.isfinite(s).all() and np.isfinite(a).all()):
            raise ValueError(f"Non-finite values in {ep['info']['id']}")
    for ep in manifest['episodes']:
        for name, key in [('source','sha256'),('arrays','arrays_sha256')]:
            if _sha256(ds.root/ep[name])!=ep[key]:
                raise ValueError('Data changed after preparation: '+ep[name])
    # Prevent silently training random initialization or stale statistics.
    from fetch_pretrained import valid
    base=ROOT/'pretrained/pi05_base'
    for item in json.loads((base/'download_manifest.json').read_text()):
        if not valid(item,base/item['name'].removeprefix('checkpoints/pi05_base/')):
            raise ValueError('Missing or corrupt pretrained file: '+item['name'])
    from compute_piper_stats import compute
    compute(ds,cfg.assets_dirs/'piper')
    import jax
    if all(d.platform=='cpu' for d in jax.devices()):
        raise RuntimeError('Full training requires a GPU; run validate_pipeline.py --tiny-step on CPU')
    from train import main
    main(cfg)
