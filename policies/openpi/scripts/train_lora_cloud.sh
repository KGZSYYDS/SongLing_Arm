#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_LFS_SKIP_SMUDGE=1
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax"
export PIPER_DATASET="$PWD/data/piper_20261202"
if [[ -n "${VLA_PYTHON:-}" ]]; then
    training_python="$VLA_PYTHON"
elif [[ -x /root/.conda/envs/vla/bin/python ]]; then
    training_python=/root/.conda/envs/vla/bin/python
else
    uv sync --frozen
    uv pip install -e .
    training_python="$PWD/.venv/bin/python"
fi
repo_root="$(cd "$PWD/../.." && pwd)"
"$training_python" scripts/prepare_data.py --source "$repo_root/songling-arm_datasets-20261202" --output "$PIPER_DATASET"
# The guarded entry validates every local base checkpoint file before training.
# Download only when the supplied base checkpoint is absent.
models_dir="${PIPER_MODELS_DIR:-$repo_root/models}"
if [[ ! -f "$models_dir/pretrained/pi05_base/download_manifest.json" || ! -f "$models_dir/pretrained/paligemma_tokenizer.model" ]]; then
    "$training_python" scripts/fetch_pretrained.py
fi
"$training_python" scripts/train_piper.py pi05_piper_lora_30k "$@"
