#!/usr/bin/env bash
# Open-RMF alone vs navRl alone (no Open-RMF), conditions A-D, same Gazebo tasks; resumable.
# usage: scripts/gz_rmf_batch.sh <world> <policy_dir> <out_dir> <task>...
#   A: all robots integrated, no state loss          (Open-RMF's best case)
#   B: 2 robots foreign (plain Nav2, not in Open-RMF)
#   C: all integrated, 30 % of state updates (Open-RMF) / neighbour messages (navRl) lost
#   D: B + C
#   E: navRl only: foreign robots + ALL neighbour messages lost (no communication; Open-RMF cannot run)
# The foreign robots are robot 1 and robot 5 (8 robots) or robot 1 (4 robots): fixed, not chosen per task.
WORLD=$1; POLICY=$2; OUT=$3; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
for TASK in "$@"; do
  N=${TASK#n}; N=${N%%_*}
  if [ "$N" -ge 8 ]; then F="1 5"; else F="1"; fi
  for C in A B C D E; do
    case $C in A) FOR=""; SL=0;; B) FOR="$F"; SL=0;; C) FOR=""; SL=0.3;; D) FOR="$F"; SL=0.3;; E) FOR="$F"; SL=1.0;; esac
    for M in rmf navrl; do
      FILE="$OUT/${WORLD}_${TASK}_${C}_${M}.npz"
      [ -f "$FILE" ] && continue
      [ $C = E ] && [ $M = rmf ] && continue
      if [ $M = rmf ]; then MODE=rmf; else MODE=navrl:$POLICY; fi
      if [ "$(df -Pm "$ROOT" | awk 'NR==2 {print $4}')" -lt 3000 ]; then echo "STOP: disk almost full"; exit 6; fi
      for TRY in 1 2; do
        STATE_LOSS=$SL "$ROOT/scripts/gz_rmf_episode.sh" "$WORLD" "$TASK" "$FILE" "$MODE" $FOR 2>&1 | tail -1
        [ -f "$FILE" ] && break
        echo "retry $TASK $C $M"
      done
    done
  done
done
