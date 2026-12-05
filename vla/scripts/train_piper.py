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
    if any(ep['placeholder_task'] for ep in ds.manifest['episodes']):
        raise ValueError('Fill configs/tasks.json with real instructions and rerun prepare_data.py')
    for ep in ds.manifest['episodes']:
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
