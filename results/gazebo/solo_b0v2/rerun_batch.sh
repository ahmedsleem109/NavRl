#!/usr/bin/env bash
# Second run of borderline (1.25-1.5x) and rejected (>1.5x) tasks from the first pass.
# Borderline: required by the method (slower run counts). Rejected: diagnostic only
# (is the slowness repeatable?); a rejected task stays rejected whatever the re-run shows.
cd /home/sleem/navRl
D=results/gazebo/solo_b0v2
scripts/gz_kill_all.sh
scripts/gz_solo.sh corridor_swap_w110    $D/corridor_swap_w110.rerun.yaml    51 11351 n4_s14 > $D/corridor_swap_w110.rerun.out 2>&1 &
sleep 20
scripts/gz_solo.sh intersection_w110     $D/intersection_w110.rerun.yaml     52 11352 n3_s7 n4_s15 n3_s15 > $D/intersection_w110.rerun.out 2>&1 &
sleep 20
scripts/gz_solo.sh warehouse_aisles_w110 $D/warehouse_aisles_w110.rerun.yaml 53 11353 n3_s0 n3_s16 n3_s2 n3_s4 n4_s0 n4_s10 > $D/warehouse_aisles_w110.rerun.out 2>&1 &
wait
grep -h "done:" $D/*.rerun.out
