#!/usr/bin/env bash
# Run one Gazebo multi-robot episode end-to-end.
# usage: scripts/gz_episode.sh <world> <task> <out.npz> [domain_id] [params_file]

WORLD=$1; TASK=$2; OUT=$3; DOMAIN=${4:-43}; PARAMS=${5:-}
N=${TASK#n}; N=${N%%_*}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=${OUT%.npz}.launch.log
mkdir -p "$(dirname "$OUT")"
source /opt/ros/humble/setup.bash
source "$ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=$DOMAIN GAZEBO_MODEL_DATABASE_URI=""
# Fast DDS (Humble default) intermittently drops lifecycle service replies when many Nav2
# nodes start at once ("failed to send response to .../change_state (timeout)"), which hangs
# bring-up. Cyclone DDS is the usual fix for multi-robot Nav2 on Humble.
if [ -z "${RMW_IMPLEMENTATION:-}" ] && [ -f /opt/ros/humble/lib/librmw_cyclonedds_cpp.so ]; then
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
fi
echo "RMW=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp (default)}"
setsid ros2 launch fleet_scenarios multi_robot_launch.py world:=$WORLD task:=$TASK ${PARAMS:+params_file:=$PARAMS} > "$LOG" 2>&1 &
LPID=$!
cleanup() { kill -INT -- -$LPID 2>/dev/null; sleep 5; kill -KILL -- -$LPID 2>/dev/null; }
trap cleanup EXIT
for _ in $(seq 1 60); do
  [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -ge "$N" ] && break
  if grep -q "change_state (timeout)" "$LOG"; then
    echo "FAILED: lost lifecycle service reply (DDS) during bring-up ($WORLD $TASK)"; exit 2
  fi
  sleep 3
done
if [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -lt "$N" ]; then
  echo "FAILED to bring up $N robots ($WORLD $TASK)"; exit 1
fi
sleep 3
timeout 900 ros2 run fleet_scenarios run_scenario --world "$WORLD" --task "$TASK" --out "$OUT" 2>&1 | grep "done:"
