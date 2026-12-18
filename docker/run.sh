#!/bin/bash
set -eu
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE=itmo-youbot:jazzy
docker build -q -t "$IMAGE" "$REPO/docker" >/dev/null
if [ "$#" -eq 0 ]; then
    set -- ros2 launch sortbot_ros youbot.launch.py
fi
flags=(--rm --init --name "${CONTAINER_NAME:-youbot}" -v "$REPO:/repo:ro"
       -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" -e SORTBOT_OUT=/tmp/sortbot_out)
[ -t 0 ] && flags+=(-it)
exec docker run "${flags[@]}" "$IMAGE" "$@"
