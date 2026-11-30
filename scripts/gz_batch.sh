#!/usr/bin/env bash
# Run every task in a selection file as one multi-robot Gazebo episode (sequentially: each
# episode gets the whole machine). Resumes: episodes whose .npz exists are skipped. A failed
# bring-up is retried once.
# usage: scripts/gz_batch.sh <out_dir> [selection.yaml] [params_file]
OUT=$1; SEL=${2:-ros2_ws/src/fleet_scenarios/tasks/selected.yaml}; PARAMS=${3:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"; mkdir -p "$OUT"
python3 -c "
import yaml
for w, g in yaml.safe_load(open('$SEL')).items():
    for n, tasks in g.items():
        for t in tasks: print(w, t)" > "$OUT/episodes.txt"
TOTAL=$(wc -l < "$OUT/episodes.txt"); K=0
while read -r WORLD TASK; do
  K=$((K + 1)); EP="$OUT/${WORLD}_${TASK}.npz"
  [ -f "$EP" ] && continue
  for TRY in 1 2; do
    T0=$(date +%s)
    RES=$(scripts/gz_episode.sh "$WORLD" "$TASK" "$EP" 43 $PARAMS 2>&1 | grep -E "done:|FAILED" | sed 's/.*\]: //')
    echo "[$K/$TOTAL] $WORLD $TASK try$TRY ($(( $(date +%s) - T0 ))s): $RES"
    [ -f "$EP" ] && break
  done
done < "$OUT/episodes.txt"
echo "batch finished: $(ls "$OUT"/*.npz 2>/dev/null | wc -l)/$TOTAL episodes"
