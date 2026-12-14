import os
from pathlib import Path

from openpi import transforms as T
from openpi.models.pi0_config import Pi0Config
from openpi.policies.aloha_policy import AlohaInputs, AlohaOutputs
from openpi.training import config as C
from openpi.training import weight_loaders

ROOT = Path(__file__).resolve().parents[3]
PIPER_CONFIG_NAMES = ('pi05_piper_full', 'pi05_piper_lora')

def robot_transforms(model_config):
    # Piper widths are meters, angles radians; do not apply Aloha gripper linkage or sign changes.
    return T.Group(inputs=[AlohaInputs(adapt_to_pi=False)], outputs=[AlohaOutputs(adapt_to_pi=False)])

def get_configs():
    dataset = os.environ.get('PIPER_DATASET', str(ROOT/'data/piper_smoke'))
    task_id = os.environ.get('PIPER_TASK_ID', '').strip()
    # 按任务 ID 隔离归一化统计与 checkpoint 目录，杜绝不同任务互相覆盖 norm_stats.json
    assets_base = ROOT/'assets'/task_id if task_id else ROOT/'assets'
    checkpoint_base = ROOT/'checkpoints'/task_id if task_id else ROOT/'checkpoints'
    data = C.SimpleDataConfig(repo_id='piper_sqlite:' + dataset,
                              assets=C.AssetsConfig(asset_id='piper'),
                              data_transforms=robot_transforms)
    loader = weight_loaders.CheckpointWeightLoader(str(ROOT/'pretrained/pi05_base/params'))
    lora_model = Pi0Config(
        pi05=True,
        paligemma_variant='gemma_2b_lora',
        action_expert_variant='gemma_300m_lora',
    )
    return [
        C.TrainConfig(
            name='pi05_piper_full', exp_name='piper_full',
            model=Pi0Config(pi05=True), data=data,
            weight_loader=loader,
            assets_base_dir=str(assets_base), checkpoint_base_dir=str(checkpoint_base),
            batch_size=1, num_workers=0, num_train_steps=30000, wandb_enabled=False,
            # Default freeze_filter=Nothing: full parameter fine tuning.
        ),
        C.TrainConfig(
            name='pi05_piper_lora', exp_name='piper_lora',
            model=lora_model, data=data,
            weight_loader=loader,
            freeze_filter=lora_model.get_freeze_filter(),
            ema_decay=None,
            assets_base_dir=str(assets_base), checkpoint_base_dir=str(checkpoint_base),
            batch_size=1, num_workers=0, num_train_steps=30000, wandb_enabled=False,
        ),
    ]
