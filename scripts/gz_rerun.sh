#!/usr/bin/env bash
# Re-run chosen episodes of an Open-RMF-comparison batch (navRl, condition from the file name).
# usage: scripts/gz_rerun.sh <out_dir> <world> <policy_dir> <task_cond>...   e.g. n4_s5001_B
OUT=$1; WORLD=$2; POLICY=$3; shift 3
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
for TC in "$@"; do
  TASK=${TC%_*}; C=${TC##*_}
  N=${TASK#n}; N=${N%%_*}
  if [ "$N" -ge 8 ]; then F="1 5"; else F="1"; fi
  case $C in A) FOR=""; SL=0;; B) FOR="$F"; SL=0;; C) FOR=""; SL=0.3;; D) FOR="$F"; SL=0.3;; E) FOR="$F"; SL=1.0;; esac
  FILE="$OUT/${WORLD}_${TASK}_${C}_navrl.npz"
  [ -f "$FILE" ] && continue
  for TRY in 1 2; do
    STATE_LOSS=$SL "$ROOT/scripts/gz_rmf_episode.sh" "$WORLD" "$TASK" "$FILE" "navrl:$POLICY" $FOR 2>&1 | tail -1
    [ -f "$FILE" ] && break
  done
done
