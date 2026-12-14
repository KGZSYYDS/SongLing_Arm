#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${VLA_PYTHON:-}" ]]; then
    inference_python="$VLA_PYTHON"
elif [[ -x "$PWD/.venv-infer/bin/python" ]]; then
    inference_python="$PWD/.venv-infer/bin/python"
elif [[ -x "$PWD/.venv/bin/python" ]]; then
    inference_python="$PWD/.venv/bin/python"
elif [[ -x /root/.conda/envs/vla/bin/python ]]; then
    inference_python=/root/.conda/envs/vla/bin/python
else
    inference_python=python
fi
exec "$inference_python" scripts/serve_piper.py "$@"
