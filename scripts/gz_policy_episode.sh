#!/usr/bin/env bash
# One Gazebo episode with the learned policy on top of Nav2 (or plain Nav2 for comparison).
# usage: scripts/gz_policy_episode.sh <world> <task> <out.npz> <run_dir|nav2> [gui]
#   run_dir: training run (args.json + agent_best.pt) -> learned policy via run_policy
#   nav2   : the same world/task with stock Nav2 (run_scenario), for the side-by-side
#   gui    : 1 to open gzclient (for screen recording)
#   env DRIVER=trained: the training env's local controller drives PROCEED instead of Nav2 MPPI
WORLD=$1; TASK=$2; OUT=$3; RUN=$4; GUI=${5:-0}; DOMAIN=${DOMAIN:-44}
N=${TASK#n}; N=${N%%_*}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LOG=${OUT%.npz}.launch.log
mkdir -p "$(dirname "$OUT")"
source /opt/ros/humble/setup.bash
source "$ROOT/ros2_ws/install/setup.bash"
SHARE=$(ros2 pkg prefix fleet_scenarios)/share/fleet_scenarios
export ROS_DOMAIN_ID=$DOMAIN GAZEBO_MODEL_DATABASE_URI="" NAVRL_REPO="$ROOT"
if [ -z "${RMW_IMPLEMENTATION:-}" ] && [ -f /opt/ros/humble/lib/librmw_cyclonedds_cpp.so ]; then
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
fi
if [ "$RUN" = nav2 ]; then
  EXTRA=""
else
  EXTRA="model:=waffle_gt_gated.model params_file:=$SHARE/params/nav2_mppi_policy.yaml"
fi
[ "$GUI" = 1 ] && EXTRA="$EXTRA gui:=true"
"$ROOT/scripts/gz_kill_all.sh" || exit 3
setsid ros2 launch fleet_scenarios multi_robot_launch.py world:=$WORLD task:=$TASK $EXTRA > "$LOG" 2>&1 &
LPID=$!
sleep 1
LSID=$(ps -o sid= -p "$(pgrep -n -f "multi_robot_launch.py world:=$WORLD task:=$TASK")" 2>/dev/null | tr -d ' ')
LSID=${LSID:-$LPID}
cleanup() { pkill -INT -s "$LSID" 2>/dev/null; sleep 5; pkill -KILL -s "$LSID" 2>/dev/null; "$ROOT/scripts/gz_kill_all.sh"; }
trap cleanup EXIT
for _ in $(seq 1 120); do
  [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -ge "$N" ] && break
  if grep -q "change_state (timeout)" "$LOG"; then
    echo "FAILED: lost lifecycle service reply (DDS) during bring-up ($WORLD $TASK)"; exit 2
  fi
  sleep 3
done
if [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -lt "$N" ]; then
  echo "FAILED to bring up $N robots ($WORLD $TASK)"; exit 1
fi
[ "$GUI" = 1 ] && { echo "robots up; starting in 10 s (start the screen recording now)"; sleep 10; }
sleep 3
if [ "$RUN" = nav2 ]; then
  timeout 1200 ros2 run fleet_scenarios run_scenario --world "$WORLD" --task "$TASK" --out "$OUT" 2>&1 | grep "done:"
else
  timeout 1200 ros2 run fleet_scenarios run_policy --world "$WORLD" --task "$TASK" --out "$OUT" --run "$RUN" --driver "${DRIVER:-nav2}" 2>&1 | grep -E "done:|Error|Traceback"
fi
