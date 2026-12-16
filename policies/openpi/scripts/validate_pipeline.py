"""Exercise real data through upstream transforms and a tiny PI05 optimizer step."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',str(ROOT/'.cache/jax'))
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'.cache/openpi'))

def main(tiny_step=False):
    import dataclasses
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from openpi.training import config, data_loader
    from openpi.training.piper_sqlite import PiperDataset
    from openpi.shared import normalize
    from openpi.models.model import Observation
    cfg=config.get_config('pi05_piper_full')
    ds=PiperDataset(cfg.data.repo_id.removeprefix('piper_sqlite:'),50)
    from compute_piper_stats import compute
    compute(ds,cfg.assets_dirs/'piper')
    dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    transformed=data_loader.transform_dataset(ds,dc)
    # Include both sides of every episode boundary.
    indices=sorted(set([0,len(ds)-1]+[i for end in ds.ends for i in (end-1,end) if i<len(ds)]))
    for i in indices:
        sample=transformed[i]
        assert sample['state'].shape==(32,)
        assert sample['actions'].shape==(50,32)
        assert sample['tokenized_prompt'].shape==(200,)
        assert sample['tokenized_prompt_mask'].any()
        for image in sample['image'].values():
            assert image.shape==(224,224,3) and image.dtype==np.uint8
        for value in (sample['state'],sample['actions']):
            assert np.isfinite(value).all()
        ep,j=ds.locate(i)
        raw=ds[i]
        np.testing.assert_array_equal(raw['actions'][-1],ep['action'][min(j+49,len(ep['action'])-1)])
    # Actual upstream data loader -> batched Observation object.
    loader=data_loader.create_data_loader(cfg,framework='jax',num_batches=1)
    observation,actions=next(iter(loader))
    assert observation.state.shape==(1,32) and actions.shape==(1,50,32)
    result={'status':'passed','training_frames':len(ds),'boundary_indices':indices,
            'smoke_only':ds.manifest.get('smoke_only',False),
            'task_instructions':[ep['task'] for ep in ds.manifest['episodes']],
            'batch_state':[1,32],'batch_actions':[1,50,32],'prompt_tokens':200,
            'cameras':list(observation.images),'devices':[str(d) for d in jax.devices()],
            'full_pretrained_training_tested':False}
    if tiny_step:
        # Same PI05 class and flow matching loss, reduced Gemma widths/depth and SigLIP.
        # No foundation weights: this proves graph/data compatibility only.
        from openpi.models import siglip
        original=siglip.decode_variant
        siglip.decode_variant=lambda variant: dict(width=32,depth=1,mlp_dim=64,num_heads=4,patch_size=(14,14))
        try:
            mc=dataclasses.replace(cfg.model,paligemma_variant='dummy',action_expert_variant='dummy',dtype='float32')
            model=mc.create(jax.random.key(42))
        finally:
            siglip.decode_variant=original
        graph,params=nnx.split(model)
        def loss_fn(params):
            m=nnx.merge(graph,params)
            return jnp.mean(m.compute_loss(jax.random.key(7),observation,actions,train=True))
        start=time.time()
        loss,grads=jax.jit(jax.value_and_grad(loss_fn))(params)
        tx=optax.adam(1e-5)
        updates,_=tx.update(grads,tx.init(params),params)
        new=optax.apply_updates(params,updates)
        loss_after=loss_fn(new)
        norm=optax.global_norm(grads)
        change=optax.global_norm(jax.tree.map(lambda a,b:a-b,new,params))
        assert np.isfinite(float(loss)) and np.isfinite(float(loss_after))
        assert np.isfinite(float(norm)) and float(norm)>0 and float(change)>0
        result['tiny_pi05']={'loss_before':float(loss),'loss_after':float(loss_after),
                            'gradient_norm':float(norm),'parameter_change':float(change),
                            'seconds':time.time()-start,'pretrained':False,'reduced_siglip':True}
    (ROOT/'reports/pipeline_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--tiny-step',action='store_true')
    main(p.parse_args().tiny_step)
