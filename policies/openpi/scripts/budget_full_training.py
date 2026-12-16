"""Measure abstract full-parameter training state, without allocating model/Adam tensors."""
import json
import os
from pathlib import Path
import sys
import math

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]
os.environ['JAX_PLATFORMS']='cpu'

if __name__=='__main__':
    import flax.nnx as nnx
    import jax
    from openpi.training.config import get_config
    from openpi.training.optimizer import create_optimizer
    cfg=get_config('pi05_piper_full')
    def init(key):
        model=cfg.model.create(key)
        params=nnx.state(model)
        trainable=params.filter(cfg.trainable_filter)
        tx=create_optimizer(cfg.optimizer,cfg.lr_schedule)
        return params,trainable,tx.init(trainable)
    params,trainable,opt_state=jax.eval_shape(init,jax.random.key(0))
    def size(tree):
        leaves=jax.tree.leaves(tree)
        return {'elements':sum(math.prod(x.shape) for x in leaves),
                'bytes':sum(math.prod(x.shape)*x.dtype.itemsize for x in leaves),
                'dtypes':sorted(set(str(x.dtype) for x in leaves))}
    p,t,o=size(params),size(trainable),size(opt_state)
    assert p['elements']==t['elements']
    ema=p['bytes'] if cfg.ema_decay is not None else 0
    report={'status':'passed','config':cfg.name,'all_parameters_trainable':True,
            'executable':sys.executable,'environment_prefix':sys.prefix,
            'parameter_count':t['elements'],'parameters':p,'gradients_expected':t,'optimizer_state':o,
            'ema_enabled':cfg.ema_decay is not None,'ema_bytes':ema,
            'persistent_state_bytes_without_ema':p['bytes']+o['bytes'],
            'persistent_state_bytes_with_ema':p['bytes']+o['bytes']+ema,
            'state_plus_gradient_reference_bytes':p['bytes']+o['bytes']+ema+t['bytes'],
            'activation_bytes':'not included; depends on batch/images/tokens/rematerialization',
            'actual_gpu_training_tested':False,
            'note':'Abstract shapes from actual initializer and optimizer. Reference totals are not a measured XLA peak; buffer aliasing/donation may affect overlap.'}
    (ROOT/'reports/full_training_memory_budget.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
