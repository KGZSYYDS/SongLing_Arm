"""Compare full model abstract parameters with official checkpoint metadata without allocating weights."""
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]
os.environ.setdefault('JAX_PLATFORMS','cpu')

if __name__=='__main__':
    import flax.nnx as nnx
    from flax.traverse_util import flatten_dict
    import jax
    from openpi.training.config import get_config
    cfg=get_config('pi05_piper_full')
    def init(key):
        _,params=nnx.split(cfg.model.create(key))
        return params.to_pure_dict()
    abstract=jax.eval_shape(init,jax.random.key(0))
    expected={tuple(k):tuple(v.shape) for k,v in flatten_dict(abstract).items()}
    from openpi.shared.model_paths import pretrained_root
    meta=json.loads((pretrained_root()/'pi05_base/params/_METADATA').read_text())
    actual={tuple(x['key'] for x in v['key_metadata'])[1:]:tuple(v['value_metadata']['write_shape'])
            for v in meta['tree_metadata'].values()}
    if expected!=actual:
        raise ValueError({'missing':list(expected.keys()-actual.keys()),
                          'extra':list(actual.keys()-expected.keys()),
                          'shape_mismatch':{str(k):(v,actual.get(k)) for k,v in expected.items() if actual.get(k)!=v}})
    report={'status':'passed','full_model':True,'parameter_leaves':len(expected),
            'parameter_count':sum(math.prod(s) for s in expected.values()),
            'weights_allocated':False,'full_training_tested':False}
    (ROOT/'reports/model_shapes.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
