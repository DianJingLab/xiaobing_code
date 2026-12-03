#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/jazzy/setup.bash
python_path="${A7_SIM_PYTHON:-/home/fan/文档/ChatGPT/sii/linkerhand_l6/.venv/bin/python}"
rviz_bin="$(ros2 pkg prefix rviz2)/lib/rviz2/rviz2"
MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}" \
    LIBGL_ALWAYS_SOFTWARE="${A7_SIM_SOFTWARE_GL:-1}" "$python_path" -u ros2_live.py "$@" &
bridge_pid=$!
rviz_pid=''
cleanup() {
    kill -TERM "$bridge_pid" 2>/dev/null || true
    if [[ -n "$rviz_pid" ]]; then kill -TERM "$rviz_pid" 2>/dev/null || true; fi
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$rviz_bin" -d "$PWD/a7_live.rviz" &
rviz_pid=$!
# Close the other process if either RViz or the bridge exits.
wait -n "$bridge_pid" "$rviz_pid"
