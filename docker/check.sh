#!/bin/bash
# Keep action tests isolated from any connected robot.
set -eu
case "${1:-dual}" in
    wrist|dual)
        launch=(sortbot_ros youbot.launch.py "profile:=${1:-dual}" "robot:=${2:-youbot}" namespace:=test)
        client=(-r __ns:=/test -p "profile:=${1:-dual}" -p "robot:=${2:-youbot}") ;;
    mock)
        launch=(youbot_bringup control.launch.py robot:=youbot use_mock:=true rviz:=false)
        client=(-p mock:=true) ;;
    *) echo "Use wrist, dual or mock" >&2; exit 2 ;;
esac
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch "${launch[@]}" &
pid=$!
trap 'kill -INT "$pid" 2>/dev/null || true' EXIT
timeout 120 ros2 run sortbot_ros check_youbot --ros-args "${client[@]}"
