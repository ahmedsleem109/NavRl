#!/usr/bin/env bash
# Second independent solo run of every task that passed the first pass (and wasn't re-run yet):
# a selected task must be clean (no abort, no stall, <= 1.5x ideal) in two runs.
# Same setup as pass 1: 3 worlds in parallel, one robot each. stalls are recorded by solo_check.
cd /home/sleem/navRl
D=results/gazebo/solo_b0v2
scripts/gz_kill_all.sh
scripts/gz_solo.sh corridor_swap_w110    $D/corridor_swap_w110.pass2.yaml    51 11351 n3_s0 n3_s1 n3_s2 n3_s3 n3_s4 n3_s5 n3_s6 n3_s7 n3_s8 n3_s9 n3_s10 n3_s11 n3_s12 n3_s13 n3_s14 n3_s15 n3_s16 n3_s17 n3_s18 n3_s19 n4_s0 n4_s1 n4_s2 n4_s3 n4_s4 n4_s5 n4_s6 n4_s7 n4_s8 n4_s9 n4_s10 n4_s11 n4_s12 n4_s13 n4_s15 n4_s16 n4_s17 n4_s18 n4_s19 > $D/corridor_swap_w110.pass2.out 2>&1 &
sleep 20
scripts/gz_solo.sh intersection_w110     $D/intersection_w110.pass2.yaml     52 11352 n3_s0 n3_s1 n3_s2 n3_s3 n3_s4 n3_s5 n3_s6 n3_s8 n3_s9 n3_s10 n3_s11 n3_s12 n3_s13 n3_s14 n3_s16 n3_s17 n3_s18 n3_s19 n4_s0 n4_s1 n4_s2 n4_s3 n4_s4 n4_s5 n4_s6 n4_s7 n4_s8 n4_s9 n4_s10 n4_s11 n4_s12 n4_s13 n4_s14 n4_s16 n4_s17 n4_s18 n4_s19 > $D/intersection_w110.pass2.out 2>&1 &
sleep 20
scripts/gz_solo.sh warehouse_aisles_w110 $D/warehouse_aisles_w110.pass2.yaml 53 11353 n3_s1 n3_s3 n3_s5 n3_s6 n3_s7 n3_s8 n3_s9 n3_s10 n3_s11 n3_s12 n3_s13 n3_s14 n3_s15 n3_s17 n3_s18 n3_s19 n4_s1 n4_s2 n4_s3 n4_s4 n4_s5 n4_s6 n4_s7 n4_s8 n4_s9 n4_s11 n4_s12 n4_s13 n4_s14 n4_s15 n4_s16 n4_s17 n4_s18 n4_s19 > $D/warehouse_aisles_w110.pass2.out 2>&1 &
wait
grep -h "done:" $D/*.pass2.out
