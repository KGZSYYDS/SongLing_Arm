import os
from pathlib import Path

import flax.nnx as nnx

from openpi import transforms as T
from openpi.models.pi0_config import Pi0Config
from openpi.policies.aloha_policy import AlohaInputs, AlohaOutputs
from openpi.training import config as C
from openpi.training import weight_loaders
from openpi.shared import nnx_utils
from openpi.shared.model_paths import pretrained_root

ROOT = Path(__file__).resolve().parents[3]

def robot_transforms(model_config):
    # Piper widths are meters, angles radians; do not apply Aloha gripper linkage or sign changes.
    return T.Group(inputs=[AlohaInputs(adapt_to_pi=False)], outputs=[AlohaOutputs(adapt_to_pi=False)])

def get_configs():
    dataset = os.environ.get('PIPER_DATASET', str(ROOT/'data/piper_smoke'))
    data = C.SimpleDataConfig(repo_id='piper_sqlite:' + dataset,
                              assets=C.AssetsConfig(asset_id='piper'),
                              data_transforms=robot_transforms)
    return [C.TrainConfig(
        name='pi05_piper_full', exp_name='piper_full',
        model=Pi0Config(pi05=True), data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(str(pretrained_root()/'pi05_base/params')),
        assets_base_dir=str(ROOT/'assets'), checkpoint_base_dir=str(ROOT/'checkpoints'),
        batch_size=1, num_workers=0, num_train_steps=30000, wandb_enabled=False,
        # Default freeze_filter=Nothing: full parameter fine tuning.
    ), C.TrainConfig(
        name='pi05_piper_lora_30k', exp_name='piper_20261202_lora_30k',
        model=Pi0Config(pi05=True, paligemma_variant='gemma_2b_lora',
                        action_expert_variant='gemma_300m_lora'),
        data=C.SimpleDataConfig(
            repo_id='piper_sqlite:' + os.environ.get('PIPER_DATASET', str(ROOT/'data/piper_20261202')),
            assets=C.AssetsConfig(asset_id='piper'), data_transforms=robot_transforms),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(pretrained_root()/'pi05_base/params')),
        assets_base_dir=str(ROOT/'assets'), checkpoint_base_dir=str(ROOT/'checkpoints'),
        batch_size=1, num_workers=0, num_train_steps=30000, wandb_enabled=False,
        # Only LoRA adapters receive gradients; freeze vision, backbone and projections.
        freeze_filter=nnx.Not(nnx_utils.PathRegex('.*lora.*')), ema_decay=None,
    )]
