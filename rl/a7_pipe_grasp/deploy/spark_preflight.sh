#!/usr/bin/env bash
# Read the existing ROS graph on Spark without launching any drivers.
set -u

if ! command -v ros2 >/dev/null 2>&1; then
    printf '%s\n' '请在已加载 ROS 2 和机器人工作区的终端运行本脚本。' >&2
    exit 2
fi

printf '\n%s\n' '=== Spark 主机与 IPv4 ==='
hostname
ip -br -4 address show scope global
printf '\nROS_DISTRO=%s  ROS_DOMAIN_ID=%s  RMW_IMPLEMENTATION=%s\n' \
    "${ROS_DISTRO:-未设置}" "${ROS_DOMAIN_ID:-默认}" "${RMW_IMPLEMENTATION:-默认}"

printf '\n%s\n' '=== 现有 ROS 节点 ==='
timeout 10s ros2 node list
printf '\n%s\n' '=== 现有 ROS 话题与消息类型 ==='
if ! topics=$(timeout 10s ros2 topic list -t); then
    printf '%s\n' '未能读取 ROS 话题，请在原本用于读取关节反馈的终端运行。' >&2
    exit 3
fi
printf '%s\n' "$topics"
printf '\n%s\n' '=== 现有 ROS action 与类型 ==='
timeout 10s ros2 action list -t

printf '\n%s\n' '=== JointState 样本与发布者 ==='
while IFS= read -r line; do
    case "$line" in
        *'sensor_msgs/msg/JointState'*)
            read -r topic _ <<< "$line"
            printf '\n%s\n' "$topic"
            timeout 8s ros2 topic info "$topic" --verbose
            timeout 5s ros2 topic echo "$topic" sensor_msgs/msg/JointState --once --qos-reliability best_effort
            result=$?
            if [ "$result" -ne 0 ]; then
                printf '未取得样本，退出状态 %s\n' "$result" >&2
            fi
            ;;
    esac
done <<< "$topics"
