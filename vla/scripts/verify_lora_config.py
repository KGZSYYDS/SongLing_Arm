"""Verify LoRA trainable paths and base checkpoint compatibility without allocating weights."""
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'packages/openpi-client/src')]
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

if __name__ == '__main__':
    import flax.nnx as nnx
    from flax.traverse_util import flatten_dict
    import jax
    from openpi.training.config import get_config

    cfg = get_config('pi05_piper_lora_30k')
    assert cfg.num_train_steps == 30000 and cfg.ema_decay is None

    def init(key):
        params = nnx.state(cfg.model.create(key))
        return params.to_pure_dict(), params.filter(cfg.trainable_filter).to_pure_dict()

    all_params, trainable = jax.eval_shape(init, jax.random.key(0))
    all_params, trainable = flatten_dict(all_params), flatten_dict(trainable)
    assert trainable and len(trainable) < len(all_params)
    assert all('lora' in '/'.join(k) for k in trainable)
    assert set(trainable) == {k for k in all_params if 'lora' in '/'.join(k)}
    from openpi.shared.model_paths import pretrained_root
    meta = json.loads((pretrained_root()/'pi05_base/params/_METADATA').read_text())
    checkpoint = {tuple(x['key'] for x in v['key_metadata'])[1:]: tuple(v['value_metadata']['write_shape'])
                  for v in meta['tree_metadata'].values()}
    base = {k: tuple(v.shape) for k, v in all_params.items() if k not in trainable}
    assert base == checkpoint, 'Base checkpoint parameter paths/shapes differ'
    report = dict(status='passed', config=cfg.name, num_train_steps=cfg.num_train_steps,
                  paligemma_variant=cfg.model.paligemma_variant,
                  action_expert_variant=cfg.model.action_expert_variant,
                  only_lora_trainable=True, ema_enabled=False,
                  trainable_parameters=sum(math.prod(v.shape) for v in trainable.values()),
                  total_parameters=sum(math.prod(v.shape) for v in all_params.values()),
                  base_checkpoint_shapes_match=True, gpu_training_tested=False)
    (ROOT/'reports/lora_config_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
