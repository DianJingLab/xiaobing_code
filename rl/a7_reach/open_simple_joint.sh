#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec bash open_rviz.sh --policy-task simple-joint \
    --policy policies/o6_left_simple_joint/best_model.zip "$@"
