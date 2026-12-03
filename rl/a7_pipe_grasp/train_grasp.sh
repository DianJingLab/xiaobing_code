#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_path="${A7_SIM_PYTHON:-/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec "$python_path" train_grasp.py "$@"
