#!/usr/bin/env bash
# One Gazebo episode with Open-RMF (optionally + navRl) on the same worlds/tasks as the other runs.
# usage: scripts/gz_rmf_episode.sh <world> <task> <out.npz> <rmf|navrl:policy_dir|policy_dir> [foreign robots...]
#   rmf              : Open-RMF alone coordinates the integrated robots
#   navrl:policy_dir : navRl alone (no Open-RMF), e.g. navrl:policies/mixed_v1; STATE_LOSS is then
#                      the neighbour message loss
#   policy_dir       : Open-RMF + navRl (experimental, superseded)
#   foreign    : indices of robots NOT in Open-RMF (plain Nav2, another vendor's)
#   env STATE_LOSS=0.3 : probability each robot state update to Open-RMF is lost
#   env SEED=0, DOMAIN=44
#   env DRESS=1        : demo look (scripts/dress_world.py: racks, floor, coloured robots), same physics
#   env RECORD=dir     : spawn the HD demo camera and save JPEG frames + stamps.npy into dir
#   env CAM="x y z pitch yaw" : camera pose (default: oblique view of the whole map from -y)
# Both modes use the same Nav2 params (nav2_mppi_policy.yaml: long progress allowance, so Nav2
# doesn't abort while Open-RMF or navRl holds a robot); only navRl adds the velocity gate.
WORLD=$1; TASK=$2; OUT=$3; MODE=$4; shift 4; FOREIGN="$*"
N=${TASK#n}; N=${N%%_*}
STATE_LOSS=${STATE_LOSS:-0}; SEED=${SEED:-0}; DOMAIN=${DOMAIN:-44}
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
ALONE=0; case "$MODE" in navrl:*) ALONE=1; MODE=${MODE#navrl:};; esac
[ $ALONE = 1 ] || python3 -c "import rmf_adapter" 2>/dev/null || { echo "Open-RMF not installed (rmf_adapter)"; exit 4; }

FREE_MB=$(df -Pm "$ROOT" | awk 'NR==2 {print $4}')
if [ "$FREE_MB" -lt 3000 ]; then echo "STOP: only ${FREE_MB} MB free on disk"; exit 6; fi
GRAPH=${OUT%.npz}.nav_graph.yaml
"$ROOT/.venv-train/bin/python" "$ROOT/scripts/make_nav_graph.py" "$SHARE/tasks/$WORLD.yaml" "$TASK" --out "$GRAPH" || exit 5
INTEGRATED=$(python3 -c "f=set(map(int,'$FOREIGN'.split())); print(' '.join(str(i) for i in range($N) if i not in f))")

PARAMS="params_file:=$SHARE/params/nav2_mppi_policy.yaml"
if [ "$MODE" = rmf ]; then EXTRA="$PARAMS"; else EXTRA="model:=waffle_gt_gated.model $PARAMS"; fi
if [ "${DRESS:-0}" = 1 ]; then
  DRESSDIR=${OUT%.npz}.dress
  M=waffle_gt_gated.model; [ "$MODE" = rmf ] && M=waffle_gt.model
  "$ROOT/.venv-train/bin/python" "$ROOT/scripts/dress_world.py" "$WORLD" "$TASK" "$DRESSDIR" --model $M \
    --share "$SHARE" ${FOREIGN:+--foreign $FOREIGN} > /dev/null || exit 5
  EXTRA="$EXTRA dress:=$(cd "$DRESSDIR" && pwd)"
fi
"$ROOT/scripts/gz_kill_all.sh" || exit 3
setsid ros2 launch fleet_scenarios multi_robot_launch.py world:=$WORLD task:=$TASK $EXTRA > "$LOG" 2>&1 &
sleep 1
LSID=$(ps -o sid= -p "$(pgrep -n -f "multi_robot_launch.py world:=$WORLD task:=$TASK")" 2>/dev/null | tr -d ' ')
SCHED=""
if [ $ALONE = 0 ]; then
  ros2 run rmf_traffic_ros2 rmf_traffic_schedule --ros-args -p use_sim_time:=true > "${OUT%.npz}.schedule.log" 2>&1 &
  SCHED=$!
fi
cleanup() {
  kill -INT ${ADAPTER:-} ${SCHED} 2>/dev/null; sleep 2; kill -KILL ${ADAPTER:-} ${SCHED} 2>/dev/null
  pkill -INT -s "$LSID" 2>/dev/null; sleep 5; pkill -KILL -s "$LSID" 2>/dev/null; "$ROOT/scripts/gz_kill_all.sh"
}
trap cleanup EXIT
for _ in $(seq 1 150); do
  [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -ge "$N" ] && break
  sleep 3
done
if [ "$(grep -c 'lifecycle_manager_navigation.*Managed nodes are active' "$LOG")" -lt "$N" ]; then
  echo "FAILED to bring up $N robots ($WORLD $TASK)"; exit 1
fi
if [ -n "${RECORD:-}" ]; then
  if [ -z "${CAM:-}" ]; then
    CAM=$("$ROOT/.venv-train/bin/python" -c "
import yaml, math; from navrl.sim2d import maps
m = yaml.safe_load(open('$SHARE/tasks/$WORLD.yaml')); W, H = maps.make(m['scenario'], m['width'], m.get('layout', 'burger')).size
p = 1.15; d = max((W / 2 + 0.3) / math.tan(0.5), (H / 2 + 0.3) / math.tan(0.5 * 9 / 16) / math.sin(p))
print(W / 2, H / 2 - d * math.cos(p), d * math.sin(p), p, 1.5708)")
  fi
  read CX CY CZ CP CYAW <<< "$CAM"
  ros2 run gazebo_ros spawn_entity.py -entity video_cam -file "$SHARE/models/video_cam_hd.model" \
    -x "$CX" -y "$CY" -z "$CZ" -P "$CP" -Y "$CYAW" > /dev/null 2>&1
  echo "{\"x\": $CX, \"y\": $CY, \"z\": $CZ, \"pitch\": $CP, \"yaw\": $CYAW, \"hfov\": 1.0}" > "$RECORD.cam.json"
  ros2 run fleet_scenarios record_video --out "$RECORD" > "$RECORD.rec.log" 2>&1 &
  RECPID=$!
  sleep 2
fi
RW=""; [ "$MODE" != rmf ] && RW="--direct"   # Open-RMF assigns destinations, navRl owns local traffic
if [ $ALONE = 0 ] && [ -n "$INTEGRATED" ]; then
  ros2 run fleet_scenarios rmf_nav2_adapter --nav-graph "$GRAPH" --robots $INTEGRATED \
    --state-loss "$STATE_LOSS" --seed "$SEED" $RW --ros-args -p use_sim_time:=true > "${OUT%.npz}.adapter.log" 2>&1 &
  ADAPTER=$!
  for _ in $(seq 1 60); do
    [ "$(grep -c 'added robot' "${OUT%.npz}.adapter.log")" -ge "$(echo $INTEGRATED | wc -w)" ] && break
    sleep 2
  done
fi
ARGS="--world $WORLD --task $TASK --out $OUT --state-loss $STATE_LOSS --seed $SEED"
[ -n "$FOREIGN" ] && ARGS="$ARGS --foreign $FOREIGN"
[ "$MODE" != rmf ] && ARGS="$ARGS --navrl $MODE"
[ $ALONE = 1 ] && ARGS="$ARGS --no-rmf"
timeout 1500 ros2 run fleet_scenarios rmf_episode $ARGS > "${OUT%.npz}.episode.log" 2>&1
grep -E "done:|Error|Traceback|what\(\)" "${OUT%.npz}.episode.log"
if [ -n "${RECPID:-}" ]; then
  sleep 3; pkill -INT -P "$RECPID" 2>/dev/null; kill -INT "$RECPID" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$RECPID" 2>/dev/null || break; sleep 1; done
  tail -1 "$RECORD.rec.log"
fi
