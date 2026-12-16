"""Shared observation contract and checkpoint loading for Piper inference."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'packages/openpi-client/src')]
from openpi.shared.model_paths import deployed_checkpoint, pretrained_root
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '0.80')
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(ROOT/'.cache/jax_inference'))
os.environ.setdefault('PI05_TOKENIZER', str(pretrained_root()/'paligemma_tokenizer.model'))

import numpy as np

CONFIG = 'pi05_piper_lora_30k'
CHECKPOINT = deployed_checkpoint()
CAMERAS = {'front': 'cam_high', 'left_wrist': 'cam_left_wrist', 'right_wrist': 'cam_right_wrist'}
ORDER = 'left_joint_1..6,left_gripper,right_joint_1..6,right_gripper'


def validate_observation(obs, default_prompt='把盘子放入栏中'):
    state = np.asarray(obs['state'], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('state must contain 14 finite values: joints in radians, grippers in meters')
    images = {}
    for name in CAMERAS.values():
        image = np.asarray(obs['images'][name])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f'{name} must be RGB uint8 CHW (3,H,W)')
        if min(image.shape[1:]) < 1 or max(image.shape[1:]) > 4096:
            raise ValueError(f'Invalid image dimensions for {name}')
        images[name] = image
    prompt = obs.get('prompt', default_prompt)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be a nonempty string')
    return {'state': state, 'images': images, 'prompt': prompt}


def load_observation(*, episode=None, frame=0, observation=None, prompt='把盘子放入栏中'):
    if observation:
        with np.load(observation, allow_pickle=False) as f:
            images = {}
            for camera, name in CAMERAS.items():
                image = f[camera]
                if image.ndim == 3 and image.shape[-1] == 3:
                    image = image.transpose(2, 0, 1)
                images[name] = image.copy()
            obs = {'state': f['state'].copy(), 'images': images, 'prompt': prompt}
    else:
        from openpi.training.piper_sqlite import connect, vector
        import cv2
        if episode is None:
            repo_root = ROOT.parents[1] if ROOT.parent.name == 'policies' else ROOT.parent
            episode = next(iter(sorted((repo_root/'songling-arm_datasets-20261202').glob('episode-*.sqlite3'))), None)
        if episode is None:
            raise FileNotFoundError('Provide --episode or --observation to select an input')
        with connect(episode) as db:
            row = db.execute('SELECT value FROM samples WHERE idx=?', (frame,)).fetchone()
            if row is None:
                raise ValueError(f'No frame {frame} in {episode}')
            sample = json.loads(row[0])
            if not sample['paired'] or sample['missing']:
                raise ValueError('Observation is not synchronized')
            images = {}
            for camera, name in CAMERAS.items():
                seq = sample['cameras'][camera]['number']
                row = db.execute('SELECT jpeg FROM images WHERE camera=? AND seq=?', (camera, seq)).fetchone()
                image = None if row is None else cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f'Missing or invalid {camera} RGB image')
                images[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            obs = {'state': vector(sample['arms']), 'images': images, 'prompt': prompt}
    return validate_observation(obs, prompt)


def load_policy(checkpoint=CHECKPOINT, num_steps=10):
    from openpi.training import config
    from openpi.policies.policy_config import create_trained_policy
    checkpoint = Path(checkpoint).expanduser().resolve()
    for item in ('params', 'assets/piper/norm_stats.json'):
        if not (checkpoint/item).exists():
            raise FileNotFoundError(f'Checkpoint is missing {checkpoint/item}')
    # Load the trained LoRA architecture and this checkpoint's own normalization.
    return create_trained_policy(config.get_config(CONFIG), checkpoint,
                                 sample_kwargs={'num_steps': num_steps})


def resize_observation(obs, size=224):
    # Use the identical PIL transform used by the training ModelTransformFactory.
    # Sending model-resolution images reduces LAN traffic from 2.76 MB to 0.45 MB.
    from openpi_client.image_tools import resize_with_pad
    return {**obs, 'images': {
        name: resize_with_pad(image.transpose(1, 2, 0), size, size).transpose(2, 0, 1)
        for name, image in obs['images'].items()}}


def add_input_args(parser):
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--episode', type=Path, help='Read-only SQLite episode for a real observation')
    source.add_argument('--observation', type=Path, help='NPZ: state[14], RGB front/left_wrist/right_wrist')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--prompt', default='把盘子放入栏中')


def save_result(path, actions, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix('.npz'), actions=actions)
    path.with_suffix('.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
