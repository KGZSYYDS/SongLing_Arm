#!/usr/bin/env bash
set -euo pipefail

PKG_ROOT="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO_ROOT="$(cd "$PKG_ROOT/../../../.." && pwd)"

PYTHON_BIN="${PIPER_VLA_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "$REPO_ROOT/.venv-ctrl/bin/python" ]]; then
        PYTHON_BIN="$REPO_ROOT/.venv-ctrl/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

ROBONIX_API_PATH="${ROBONIX_API_PATH:-}"
if [[ -z "$ROBONIX_API_PATH" ]]; then
    if command -v rbnx >/dev/null 2>&1; then
        ROBONIX_API_PATH="$(rbnx path robonix-api)"
    else
        ROBONIX_API_PATH="$REPO_ROOT/third_party/robonix/pylib/robonix-api"
    fi
fi

cd "$PKG_ROOT"
export PYTHONPATH="$ROBONIX_API_PATH:$PKG_ROOT:$PKG_ROOT/rbnx-build/codegen/proto_gen:$PKG_ROOT/rbnx-build/codegen/robonix_mcp_types:$REPO_ROOT/data-collecting:$REPO_ROOT/vla/packages/openpi-client/src:$REPO_ROOT/piper_sdk:$REPO_ROOT:${PYTHONPATH:-}"

exec "$PYTHON_BIN" -m piper_vla.driver
