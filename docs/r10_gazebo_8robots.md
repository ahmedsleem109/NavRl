# R10: 8 robots in Gazebo + Nav2, unseen warehouse

- **Setup:** 8 TurtleBot3 Waffles in the warehouse world (1.2 m aisles), on 10 fresh tasks (seeds
  6000–6009). These tasks are used neither in training nor in checkpoint selection.
- **Policy:** `policies/mixed_v1`, trained only on corridors, intersections and aisles. It never
  saw this warehouse.
- **Learned + Nav2:**
  - Nav2 (MPPI) drives when the policy says go;
  - the navRl velocity gate handles yield / back off / make way.
- **Plain Nav2:** the same robots, worlds and tasks, with no coordination.
- **Conditions:** all robots are the same type and cooperative, with no message loss. This is the
  easy case for plain Nav2. The multi-vendor conditions come in the Open-RMF comparison.
- **Nav2 launch:** for 8 robots it uses lifecycle bonds off
  (`launch/navigation_nobond_launch.py`). Under the CPU load of 8 stacks, the 4 s bond heartbeat
  shut whole stacks down. This applies to both methods.

| task | method | all reached | robots reached | makespan (s) | contacts | min body gap (m) |
|---|---|---|---|---|---|---|
| n8_s6000 | nav2 | yes | 100% | 167 | 2 | -0.03 |
| n8_s6000 | learned | yes | 100% | 116 | 0 | 0.17 |
| n8_s6001 | nav2 | no | 38% | – | 0 | 0.07 |
| n8_s6001 | learned | yes | 100% | 97 | 0 | 0.13 |
| n8_s6002 | nav2 | yes | 100% | 287 | 0 | 0.11 |
| n8_s6002 | learned | yes | 100% | 113 | 0 | 0.17 |
| n8_s6003 | nav2 | no | 50% | – | 0 | 0.10 |
| n8_s6003 | learned | yes | 100% | 126 | 0 | 0.09 |
| n8_s6004 | nav2 | yes | 100% | 158 | 2 | -0.00 |
| n8_s6004 | learned | yes | 100% | 130 | 0 | 0.15 |
| n8_s6005 | nav2 | yes | 100% | 77 | 0 | 0.37 |
| n8_s6005 | learned | yes | 100% | 92 | 0 | 0.23 |
| n8_s6006 | nav2 | yes | 100% | 119 | 0 | 0.02 |
| n8_s6006 | learned | yes | 100% | 85 | 0 | 0.17 |
| n8_s6007 | nav2 | yes | 100% | 119 | 1 | -0.01 |
| n8_s6007 | learned | yes | 100% | 103 | 0 | 0.35 |
| n8_s6008 | nav2 | yes | 100% | 172 | 0 | 0.16 |
| n8_s6008 | learned | yes | 100% | 133 | 0 | 0.17 |
| n8_s6009 | nav2 | no | 38% | – | 0 | 0.05 |
| n8_s6009 | learned | yes | 100% | 96 | 0 | 0.17 |

| method | episodes | success (95 % CI) | robots reached | makespan (mean, successes) | contacts | min body gap |
|---|---|---|---|---|---|---|
| plain Nav2 | 10 | 7/10 (40%–89%) | 82% | 157 s | 5 | -0.03 |
| learned + Nav2 | 10 | 10/10 (72%–100%) | 100% | 109 s | 0 | 0.09 |

## Reading

- **Learned + Nav2:** every robot reached its goal in all 10 tasks, with **0 contacts**. The
  smallest body gap was 0.09 m.
- **Plain Nav2:**
  - completed 7/10 tasks; in the other 3, half or fewer of the robots arrived (38–50 %);
  - made 5 contacts, with bodies touching (gap −0.03 m).
- **Speed:** on the 7 tasks both methods completed, learned + Nav2 finished faster on 6. Mean
  makespan was 109 s vs 157 s, about 30 % less. Coordination makes the fleet faster here, not
  only more reliable.
- **Statistics:** with 10 tasks the success intervals overlap (72–100 % vs 40–89 %). The contact
  count and the makespan are the clearer differences.
- **Generalisation and transfer together:** this is the generalisation result (an unseen layout)
  confirmed in Gazebo with Nav2 at 8 robots.
