"""GPU smoke test; external checkpoint is read-only and never copied into the image.

Full pretrained inference and a head-only update fit smaller GPUs. This does not
claim full-parameter fine-tuning has passed. --random-tiny works without /share.
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'packages/openpi-client/src')]
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('JAX_PLATFORMS','cuda')
os.environ.setdefault('OPENPI_DATA_HOME',str(ROOT/'.cache/openpi'))
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',str(ROOT/'.cache/jax'))
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))

def main(checkpoint=None,steps=2):
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from openpi.models.pi0_config import Pi0Config
    from openpi.models import model as M
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.shared import nnx_utils
    cfg=Pi0Config(pi05=True)
    output=ROOT/'reports'/('cloud_pretrained_smoke.json' if checkpoint else 'cloud_random_smoke.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    report={'status':'running','checkpoint':str(checkpoint) if checkpoint else None,'pretrained':bool(checkpoint),
            'executable':sys.executable,'environment_prefix':sys.prefix,
            'full_parameter_training_tested':False,'data':'synthetic environment test; no /share dataset',
            'devices':[str(d) for d in jax.devices()],'stages':{}}
    def save(): output.write_text(json.dumps(report,indent=2))
    def stage(name,fn):
        print('START '+name,flush=True)
        t=time.time(); value=fn(); jax.block_until_ready(value)
        report['stages'][name]={'seconds':time.time()-t}; save()
        print('PASS '+name+' '+str(report['stages'][name]),flush=True)
        return value
    if not any(d.platform=='gpu' for d in jax.devices()): raise RuntimeError('GPU required')
    save()
    if checkpoint:
        params=stage('restore_full_pretrained',lambda:M.restore_params(checkpoint,dtype=jnp.bfloat16))
        report['parameter_count']=sum(x.size for x in jax.tree.leaves(params))
        report['parameter_bytes']=sum(x.size*x.dtype.itemsize for x in jax.tree.leaves(params))
        model=stage('construct_full_pi05',lambda:cfg.load(params))
        del params
    else:
        from openpi.models import siglip
        cfg=dataclasses.replace(cfg,paligemma_variant='dummy',action_expert_variant='dummy',dtype='float32')
        original=siglip.decode_variant
        siglip.decode_variant=lambda _:dict(width=32,depth=1,mlp_dim=64,num_heads=4,patch_size=(14,14))
        try: model=stage('construct_random_tiny_pi05',lambda:cfg.create(jax.random.key(42)))
        finally: siglip.decode_variant=original
    tokens,mask=PaligemmaTokenizer(cfg.max_token_len).tokenize('Perform the demonstrated motion.',np.zeros(14,np.float32))
    observation=cfg.fake_obs()
    observation=dataclasses.replace(observation,
        images={k:jnp.zeros_like(v) for k,v in observation.images.items()},state=jnp.zeros_like(observation.state),
        tokenized_prompt=jnp.asarray(tokens[None,:],jnp.int32),tokenized_prompt_mask=jnp.asarray(mask[None,:]))
    actions=jnp.zeros((1,50,32),jnp.float32)
    sample=nnx.jit(lambda m,rng,obs:m.sample_actions(rng,obs,num_steps=steps))
    predictions=stage('sample_actions',lambda:sample(model,jax.random.key(1),observation))
    assert predictions.shape==(1,50,32) and bool(jnp.isfinite(predictions).all())
    report['predicted_action_shape']=list(predictions.shape)
    report['prediction_abs_max']=float(jnp.max(jnp.abs(predictions)))
    del sample,predictions
    jax.clear_caches()
    def loss_fn(m): return jnp.mean(m.compute_loss(jax.random.key(2),observation,actions,train=True))
    loss=stage('flow_matching_forward',lambda:nnx.jit(loss_fn)(model))
    assert np.isfinite(float(loss)); report['loss']=float(loss)
    # On the full pretrained model, only differentiate the small final projection.
    train_filter=nnx_utils.PathRegex('.*action_out_proj.*') if checkpoint else nnx.Param
    vg=nnx.jit(nnx.value_and_grad(loss_fn,argnums=nnx.DiffState(0,train_filter)))
    value,grads=stage('backward',lambda:vg(model))
    params=nnx.state(model,train_filter)
    tx=optax.adam(1e-4)
    updates,_=tx.update(grads,tx.init(params),params)
    updated=optax.apply_updates(params,updates)
    gradient_norm=float(optax.global_norm(grads))
    delta=float(optax.global_norm(jax.tree.map(lambda a,b:a-b,updated,params)))
    assert np.isfinite(gradient_norm) and gradient_norm>0 and delta>0
    nnx.update(model,updated)
    after=stage('updated_forward',lambda:nnx.jit(loss_fn)(model))
    assert np.isfinite(float(after))
    report['update']={'scope':'action_out_proj only' if checkpoint else 'all parameters of reduced model',
                      'trainable_parameters':sum(x.size for x in jax.tree.leaves(params)),
                      'loss_before':float(value),'loss_after':float(after),
                      'gradient_norm':gradient_norm,'parameter_change':delta}
    report['device_memory_stats']=jax.devices()[0].memory_stats()
    report['status']='passed'; save(); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,help='External params directory; never modified')
    p.add_argument('--random-tiny',action='store_true')
    p.add_argument('--steps',type=int,default=2)
    a=p.parse_args()
    if not a.checkpoint and not a.random_tiny: p.error('Use --checkpoint or --random-tiny')
    main(a.checkpoint,a.steps)
