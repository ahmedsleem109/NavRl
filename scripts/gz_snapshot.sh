#!/usr/bin/env bash
# One camera frame of a dressed world with the robots at their start poses (no Nav2), to check
# the demo look quickly.
# usage: scripts/gz_snapshot.sh <world> <task> <out.jpg> [foreign...]   env CAM="x y z pitch yaw"
WORLD=$1; TASK=$2; OUTJ=$3; shift 3; FOREIGN="$*"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source /opt/ros/humble/setup.bash
source "$ROOT/ros2_ws/install/setup.bash"
SHARE=$(ros2 pkg prefix fleet_scenarios)/share/fleet_scenarios
export ROS_DOMAIN_ID=${DOMAIN:-45} GAZEBO_MODEL_DATABASE_URI="" GAZEBO_MODEL_PATH=/opt/ros/humble/share/turtlebot3_gazebo/models:/usr/share/gazebo-11/models
TMP=$(mktemp -d)
"$ROOT/.venv-train/bin/python" "$ROOT/scripts/dress_world.py" "$WORLD" "$TASK" "$TMP/dress" --share "$SHARE" \
  ${FOREIGN:+--foreign $FOREIGN} > /dev/null || exit 5
"$ROOT/scripts/gz_kill_all.sh" || exit 3
gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so "$TMP/dress/world.world" > "$TMP/gz.log" 2>&1 &
GZ=$!
trap 'kill -INT $GZ 2>/dev/null; sleep 2; kill -KILL $GZ 2>/dev/null; cp "$TMP/gz.log" "${OUTJ%.jpg}.gz.log"; rm -rf "$TMP"' EXIT
sleep 4
python3 - "$SHARE/tasks/$WORLD.yaml" "$TASK" > "$TMP/starts" <<'EOF'
import sys, yaml
for i, s in enumerate(yaml.safe_load(open(sys.argv[1]))["tasks"][sys.argv[2]]["starts"]):
    print(i, *s[:3])
EOF
while read i x y yaw; do
  ros2 run gazebo_ros spawn_entity.py -entity robot$i -file "$TMP/dress/robot$i.model" -robot_namespace robot$i \
    -x $x -y $y -z 0.01 -Y $yaw > "$TMP/spawn$i.log" 2>&1; tail -1 "$TMP/spawn$i.log"
done < "$TMP/starts"
if [ -z "${CAM:-}" ]; then
  CAM=$("$ROOT/.venv-train/bin/python" -c "
import yaml, math; from navrl.sim2d import maps
m = yaml.safe_load(open('$SHARE/tasks/$WORLD.yaml')); W, H = maps.make(m['scenario'], m['width'], m.get('layout', 'burger')).size
p = 1.15; d = max((W / 2 + 0.6) / math.tan(0.5), (H / 2 + 0.6) / math.tan(0.5 * 9 / 16) / math.sin(p))
print(W / 2, H / 2 - d * math.cos(p), d * math.sin(p), p, 1.5708)")
fi
read CX CY CZ CP CYAW <<< "$CAM"
ros2 run gazebo_ros spawn_entity.py -entity video_cam -file "$SHARE/models/video_cam_hd.model" \
  -x "$CX" -y "$CY" -z "$CZ" -P "$CP" -Y "$CYAW" > /dev/null 2>&1
ros2 run fleet_scenarios record_video --out "$TMP/frames" > /dev/null 2>&1 &
REC=$!
for _ in $(seq 1 60); do [ -f "$TMP/frames/f_00005.jpg" ] && break; sleep 1; done
kill -INT $REC 2>/dev/null; sleep 1
cp "$TMP/frames/f_00005.jpg" "$OUTJ" && echo "$OUTJ  (camera $CAM)"
