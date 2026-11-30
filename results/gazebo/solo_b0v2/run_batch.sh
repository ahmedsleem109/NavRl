#!/usr/bin/env bash
cd /home/sleem/navRl
D=results/gazebo/solo_b0v2
scripts/gz_kill_all.sh
scripts/gz_solo.sh corridor_swap_w110    $D/corridor_swap_w110.yaml    51 11351 n4 > $D/corridor_swap_w110.n4.out 2>&1 &
sleep 20
scripts/gz_solo.sh intersection_w110     $D/intersection_w110.yaml     52 11352 n3 n4 > $D/intersection_w110.out 2>&1 &
sleep 20
scripts/gz_solo.sh warehouse_aisles_w110 $D/warehouse_aisles_w110.yaml 53 11353 n3 n4 > $D/warehouse_aisles_w110.out 2>&1 &
wait
grep -h "done:" $D/*.out
