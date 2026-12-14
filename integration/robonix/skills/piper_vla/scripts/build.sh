#!/usr/bin/env bash
set -euo pipefail

PKG_ROOT="${RBNX_PACKAGE_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO_ROOT="$(cd "$PKG_ROOT/../../../.." && pwd)"

# 优先使用 Thor 机载控制虚拟环境（如已配置），确保 protoc/grpcio-tools 版本一致
if [[ -n "${PIPER_VLA_PYTHON:-}" ]]; then
    export PATH="$(dirname "$PIPER_VLA_PYTHON"):$PATH"
elif [[ -x "$REPO_ROOT/.venv-ctrl/bin/python" ]]; then
    export PATH="$REPO_ROOT/.venv-ctrl/bin:$PATH"
fi

FLAGS=(--mcp)
[[ "${RBNX_BUILD_CLEAN:-}" == "1" ]] && FLAGS+=(--clean)

rbnx codegen -p "$PKG_ROOT" "${FLAGS[@]}"
echo "[piper_vla/build] done."
