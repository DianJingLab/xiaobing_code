#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
preview_python="${A7_PREVIEW_PYTHON:-/home/zentek/robot_stack/apps/yolo11_spark_deploy/.venv/bin/python}"
"$preview_python" -u preview_node.py --gui --detect --cloud "$@" \
  --ros-args -r /tf:=/a7_pipe_preview/tf -r /tf_static:=/a7_pipe_preview/tf_static &
preview_pid=$!
rviz_pid=''
cleanup() {
 trap - EXIT INT TERM
 kill -TERM "$preview_pid" 2>/dev/null || true
 if [[ -n "$rviz_pid" ]]; then kill -TERM "$rviz_pid" 2>/dev/null || true; fi
 for _ in {1..30}; do
  alive=false
  if kill -0 "$preview_pid" 2>/dev/null; then alive=true; fi
  if [[ -n "$rviz_pid" ]] && kill -0 "$rviz_pid" 2>/dev/null; then alive=true; fi
  if [[ "$alive" == false ]]; then break; fi
  sleep 0.1
 done
 if kill -0 "$preview_pid" 2>/dev/null; then kill -KILL "$preview_pid" 2>/dev/null || true; fi
 if [[ -n "$rviz_pid" ]] && kill -0 "$rviz_pid" 2>/dev/null; then kill -KILL "$rviz_pid" 2>/dev/null || true; fi
 wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
/opt/ros/jazzy/lib/rviz2/rviz2 -d "$PWD/pipe_preview.rviz" \
  --ros-args -r /tf:=/a7_pipe_preview/tf -r /tf_static:=/a7_pipe_preview/tf_static &
rviz_pid=$!
wait -n "$preview_pid" "$rviz_pid"
