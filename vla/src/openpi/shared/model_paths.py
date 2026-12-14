"""Project model storage shared by training, tokenizer and inference entry points."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
MODELS_ROOT = Path(os.environ.get('PIPER_MODELS_DIR', str(PROJECT_ROOT/'models'))).expanduser().resolve()
PRETRAINED_ROOT = MODELS_ROOT/'pretrained'
RUN_NAME = 'piper_20261202_lora_30k_run_20261207'
MODEL_CONFIG = 'pi05_piper_lora_30k'
DEPLOYED_CHECKPOINT = MODELS_ROOT/MODEL_CONFIG/RUN_NAME/'29999'


def pretrained_root():
    legacy = PROJECT_ROOT/'vla/pretrained'
    return PRETRAINED_ROOT if PRETRAINED_ROOT.exists() or not legacy.exists() else legacy


def deployed_checkpoint():
    legacy = PROJECT_ROOT/'vla/checkpoints'/MODEL_CONFIG/RUN_NAME/'29999'
    return DEPLOYED_CHECKPOINT if DEPLOYED_CHECKPOINT.exists() or not legacy.exists() else legacy
