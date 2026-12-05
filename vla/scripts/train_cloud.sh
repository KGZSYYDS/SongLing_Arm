#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_LFS_SKIP_SMUDGE=1
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax"
train_config="${TRAIN_CONFIG:-pi05_piper_full}"
if [[ $# -gt 0 && ( "$1" == "pi05_piper_full" || "$1" == "pi05_piper_lora" ) ]]; then
    train_config="$1"
    shift
fi
if [[ -n "${VLA_PYTHON:-}" ]]; then
    training_python="$VLA_PYTHON"
elif [[ -x /root/.conda/envs/vla/bin/python ]]; then
    training_python=/root/.conda/envs/vla/bin/python
else
    uv sync --frozen
    uv pip install -e .
    training_python="$PWD/.venv/bin/python"
fi
"$training_python" scripts/prepare_data.py
"$training_python" scripts/fetch_pretrained.py
"$training_python" scripts/train_piper.py "$train_config" "$@"
