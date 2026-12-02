# Source this file: source /root/vla/scripts/activate_image.sh
# Named conda environment: training dependencies are outside base and /share.
if [[ -n "${VIRTUAL_ENV:-}" ]] && declare -F deactivate >/dev/null; then
    deactivate
fi
source /opt/conda/etc/profile.d/conda.sh
conda activate vla
export VLA_ROOT=/root/vla
export OPENPI_DATA_HOME=/root/vla/.cache/openpi
export HF_HOME=/root/vla/.cache/huggingface
export JAX_COMPILATION_CACHE_DIR=/root/vla/.cache/jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/root/vla/src:/root/vla/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}
