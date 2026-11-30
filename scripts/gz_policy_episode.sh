#!/usr/bin/env bash
# One Gazebo episode with the learned policy on top of Nav2 (or plain Nav2 for comparison).
# usage: scripts/gz_policy_episode.sh <world> <task> <out.npz> <run_dir|nav2> [gui]
#   run_dir: training run (args.json + agent_best.pt) -> learned policy via run_policy
#   nav2   : the same world/task with stock Nav2 (run_scenario), for the side-by-side
#   gui    : 1 to open gzclient (for screen recording)
#   env RECORD=out.mp4: spawn the demo camera and record the episode (raw, no overlay)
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
if [ -n "${RECORD:-}" ]; then
  # demo camera: oblique view of the whole map, 50 deg down, from the -y side
  read CX CY CZ <<< "$("$ROOT/.venv-train/bin/python" -c "
import yaml; from navrl.sim2d import maps
m = yaml.safe_load(open('$SHARE/tasks/$WORLD.yaml')); W, H = maps.make(m['scenario'], m['width'], m.get('layout', 'burger')).size
import math; d = (W / 2) / math.tan(0.625) + 0.8; p = 0.87
print(W / 2, H / 2 - d * math.cos(p), d * math.sin(p))")"
  ros2 run gazebo_ros spawn_entity.py -entity video_cam -file "$SHARE/models/video_cam.model" \
    -x "$CX" -y "$CY" -z "$CZ" -P 0.87 -Y 1.5708 > /dev/null 2>&1
  echo "{\"x\": $CX, \"y\": $CY, \"z\": $CZ, \"pitch\": 0.87, \"yaw\": 1.5708, \"hfov\": 1.25}" > "${RECORD%.mp4}.cam.json"
  ros2 run fleet_scenarios record_video --out "$RECORD" > "${RECORD%.mp4}.rec.log" 2>&1 &
  RECPID=$!
  sleep 2
fi
sleep 3
if [ "$RUN" = nav2 ]; then
  timeout 1200 ros2 run fleet_scenarios run_scenario --world "$WORLD" --task "$TASK" --out "$OUT" 2>&1 | grep "done:"
else
  timeout 1200 ros2 run fleet_scenarios run_policy --world "$WORLD" --task "$TASK" --out "$OUT" --run "$RUN" --driver "${DRIVER:-nav2}" 2>&1 | grep -E "done:|Error|Traceback"
fi
if [ -n "${RECPID:-}" ]; then
  sleep 3; pkill -INT -P "$RECPID" 2>/dev/null; kill -INT "$RECPID" 2>/dev/null
  for _ in $(seq 1 20); do kill -0 "$RECPID" 2>/dev/null || break; sleep 1; done
  tail -1 "${RECORD%.mp4}.rec.log"
fi
