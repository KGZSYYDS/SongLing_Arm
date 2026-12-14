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
: "${PIPER_DATASET:?必须通过 PIPER_DATASET 指定已冻结准备好的训练数据集目录}"
if [[ "${RUN_PREPARE:-0}" == "1" ]]; then
    "$training_python" scripts/prepare_data.py
fi
if [[ ! -f "$PIPER_DATASET/manifest.json" ]]; then
    echo "错误: 未找到 $PIPER_DATASET/manifest.json，请先运行 scripts/prepare_data.py 准备新任务数据（禁止默认混入旧数据）" >&2
    exit 1
fi
"$training_python" scripts/fetch_pretrained.py
"$training_python" scripts/train_piper.py "$train_config" "$@"
