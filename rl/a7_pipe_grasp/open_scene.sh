#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_path="${A7_SIM_PYTHON:-/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python}"
if [[ ! -x "$python_path" ]]; then
    printf '%s\n' 'Set A7_SIM_PYTHON to a Python environment with mujoco and numpy.' >&2
    exit 1
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec "$python_path" view_scene.py "$@"
