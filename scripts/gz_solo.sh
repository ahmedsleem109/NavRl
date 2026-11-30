#!/usr/bin/env bash
# Solo feasibility check for one world (one robot, teleported between tasks).
# usage: scripts/gz_solo.sh <world> <out.yaml> <domain_id> <gazebo_port> [task prefixes...]
# Several worlds can run in parallel with different domain ids and ports.
# Run scripts/gz_kill_all.sh once before a batch (this script does not, so parallel runs survive).
WORLD=$1; OUT=$2; DOMAIN=$3; PORT=$4; shift 4; PREFIXES=${*:-n3 n4}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=${OUT%.yaml}.launch.log
mkdir -p "$(dirname "$OUT")"
source /opt/ros/humble/setup.bash
source "$ROOT/ros2_ws/install/setup.bash"
export ROS_DOMAIN_ID=$DOMAIN GAZEBO_MODEL_DATABASE_URI="" GAZEBO_MASTER_URI=http://localhost:$PORT
[ -f /opt/ros/humble/lib/librmw_cyclonedds_cpp.so ] && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
TASK=$(python3 -c "import yaml;print(next(iter(yaml.safe_load(open('$ROOT/ros2_ws/src/fleet_scenarios/tasks/$WORLD.yaml'))['tasks'])))")
setsid ros2 launch fleet_scenarios multi_robot_launch.py world:=$WORLD task:=$TASK spawn:=1 > "$LOG" 2>&1 &
LSID=$!
cleanup() { pkill -INT -s "$LSID" 2>/dev/null; sleep 5; pkill -KILL -s "$LSID" 2>/dev/null; }
trap cleanup EXIT
for _ in $(seq 1 40); do
  grep -q 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG" && break
  if grep -q "change_state (timeout)" "$LOG"; then echo "FAILED bring-up ($WORLD)"; exit 2; fi
  sleep 3
done
grep -q 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG" || { echo "FAILED bring-up ($WORLD)"; exit 1; }
ros2 run fleet_scenarios solo_check --world "$WORLD" --tasks $PREFIXES --out "$OUT"
