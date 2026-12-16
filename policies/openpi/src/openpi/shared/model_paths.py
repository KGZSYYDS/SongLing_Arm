"""Project model storage shared by training, tokenizer and inference entry points."""
import os
from pathlib import Path


def _find_project_root() -> Path:
    cur = Path(__file__).resolve()
    for candidate in cur.parents:
        if (candidate / "piperx_toolkit").is_dir() or (candidate / "piper_sdk").is_dir():
            return candidate
    return cur.parents[5]


PROJECT_ROOT = _find_project_root()
MODELS_ROOT = Path(os.environ.get('PIPER_MODELS_DIR', str(PROJECT_ROOT/'models'))).expanduser().resolve()
PRETRAINED_ROOT = MODELS_ROOT/'pretrained'
RUN_NAME = 'piper_20261202_lora_30k_run_20261207'
MODEL_CONFIG = 'pi05_piper_lora_30k'
DEPLOYED_CHECKPOINT = MODELS_ROOT/MODEL_CONFIG/RUN_NAME/'29999'


def pretrained_root():
    for candidate in (PRETRAINED_ROOT, PROJECT_ROOT/'policies/openpi/pretrained', PROJECT_ROOT/'vla/pretrained'):
        if candidate.exists():
            return candidate
    return PRETRAINED_ROOT


def deployed_checkpoint():
    for candidate in (
        DEPLOYED_CHECKPOINT,
        PROJECT_ROOT/'policies/openpi/checkpoints'/MODEL_CONFIG/RUN_NAME/'29999',
        PROJECT_ROOT/'vla/checkpoints'/MODEL_CONFIG/RUN_NAME/'29999',
    ):
        if candidate.exists():
            return candidate
    return DEPLOYED_CHECKPOINT
