#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == '--rviz' ]]; then
    shift
    exec bash open_rviz.sh --policy-task wave --policy policies/o6_left_wave/best_model.zip "$@"
fi
python_path="${A7_SIM_PYTHON:-/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python}"
exec "$python_path" -u play_wave.py --viewer --episodes 0 "$@"
