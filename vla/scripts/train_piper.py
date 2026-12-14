"""Guarded entry point for JAX PI05 full or LoRA fine-tuning."""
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

if __name__=='__main__':
    from openpi.training import config
    cfg=config.cli()
    if cfg.name not in ('pi05_piper_full', 'pi05_piper_lora_30k'):
        raise ValueError('Use a registered Piper configuration')
    if cfg.name == 'pi05_piper_lora_30k':
        if cfg.num_train_steps != 30000:
            raise ValueError('This LoRA run requires exactly 30000 total training steps')
        if (cfg.model.paligemma_variant, cfg.model.action_expert_variant) != ('gemma_2b_lora', 'gemma_300m_lora'):
            raise ValueError('Both model components must use LoRA variants')
        print('CONFIRMED: LoRA adapters only; 30000 total steps', flush=True)
    from openpi.training.piper_sqlite import PiperDataset
    ds=PiperDataset(cfg.data.repo_id.removeprefix('piper_sqlite:'),cfg.model.action_horizon)
    if any(ep['placeholder_task'] for ep in ds.manifest['episodes']):
        raise ValueError('Fill configs/tasks.json with real instructions and rerun prepare_data.py')
    for ep in ds.manifest['episodes']:
        for name, key in [('source','sha256'),('arrays','arrays_sha256')]:
            with (ds.root/ep[name]).open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest!=ep[key]:
                raise ValueError('Data changed after preparation: '+ep[name])
    # Prevent silently training random initialization or stale statistics.
    from fetch_pretrained import valid
    from openpi.shared.model_paths import pretrained_root
    base=pretrained_root()/'pi05_base'
    for item in json.loads((base/'download_manifest.json').read_text()):
        if not valid(item,base/item['name'].removeprefix('checkpoints/pi05_base/')):
            raise ValueError('Missing or corrupt pretrained file: '+item['name'])
    from compute_piper_stats import compute
    compute(ds,cfg.assets_dirs/'piper')
    import jax
    if all(d.platform=='cpu' for d in jax.devices()):
        raise RuntimeError('Training requires a GPU; run validate_pipeline.py --tiny-step on CPU')
    from train import main
    main(cfg)
