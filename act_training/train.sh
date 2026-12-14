#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p logs models/act_piper_30k
exec .venv/bin/python -u train_act.py --config config.json --cache data_cache --output models/act_piper_30k "$@"
