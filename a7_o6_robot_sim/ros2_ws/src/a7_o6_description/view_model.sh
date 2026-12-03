#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ros_workspace="$(cd -- "$package_dir/../.." && pwd)"
set +u
source /opt/ros/jazzy/setup.bash
set -u
cd -- "$ros_workspace"
if [[ ! -f install/a7_o6_description/share/a7_o6_description/package.xml ]]; then
    colcon build --base-paths "$package_dir" --packages-select a7_o6_description
fi
set +u
source install/setup.bash
set -u
# This preview uses a separate local ROS domain and model-only topic namespace.
export ROS_DOMAIN_ID=88
export ROS_LOCALHOST_ONLY=1
export ROS_LOG_DIR="${TMPDIR:-/tmp}/a7_o6_description_ros_logs"
exec ros2 launch a7_o6_description display.launch.py "$@"
