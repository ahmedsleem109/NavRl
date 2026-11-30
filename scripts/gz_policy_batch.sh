#!/usr/bin/env bash
# Learned policy (Nav2 drives PROCEED) vs plain Nav2 on the same Gazebo tasks; resumable.
# usage: scripts/gz_policy_batch.sh <world> <run_dir> <out_dir> <task>...
WORLD=$1; RUN=$2; OUT=$3; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
for TASK in "$@"; do
  for M in learned nav2; do
    F="$OUT/${WORLD}_${TASK}_${M}.npz"
    [ -f "$F" ] && continue
    if [ $M = learned ]; then R=$RUN; else R=nav2; fi
    for TRY in 1 2; do
      DRIVER=nav2 "$ROOT/scripts/gz_policy_episode.sh" "$WORLD" "$TASK" "$F" "$R" 2>&1 | tail -1
      [ -f "$F" ] && break
      echo "retry $TASK $M"
    done
  done
done
