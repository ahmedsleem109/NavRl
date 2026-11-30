| task | method | all reached | robots reached | makespan (s) | contacts | min body gap (m) |
|---|---|---|---|---|---|---|
| n4_s5000 | nav2 | no | 0% | – | 2 | -0.01 |
| n4_s5000 | learned | yes | 100% | 83 | 0 | 0.09 |
| n4_s5001 | nav2 | no | 0% | – | 0 | 0.09 |
| n4_s5001 | learned | yes | 100% | 101 | 0 | 0.17 |
| n4_s5002 | nav2 | no | 0% | – | 0 | 0.10 |
| n4_s5002 | learned | yes | 100% | 101 | 0 | 0.17 |
| n4_s5003 | nav2 | no | 0% | – | 0 | 0.15 |
| n4_s5003 | learned | yes | 100% | 88 | 0 | 0.17 |
| n4_s5004 | nav2 | no | 0% | – | 0 | 0.09 |
| n4_s5004 | learned | yes | 100% | 101 | 0 | 0.06 |
| n4_s5005 | nav2 | no | 0% | – | 1 | -0.02 |
| n4_s5005 | learned | yes | 100% | 70 | 1 | -0.02 |
| n4_s5006 | nav2 | no | 0% | – | 0 | 0.01 |
| n4_s5006 | learned | yes | 100% | 80 | 1 | -0.06 |
| n4_s5007 | nav2 | no | 0% | – | 0 | 0.12 |
| n4_s5007 | learned | yes | 100% | 93 | 0 | 0.02 |
| n4_s5008 | nav2 | no | 0% | – | 0 | 0.09 |
| n4_s5008 | learned | yes | 100% | 84 | 0 | 0.19 |
| n4_s5009 | nav2 | no | 0% | – | 0 | 0.09 |
| n4_s5009 | learned | no | 25% | – | 0 | 0.18 |

| method | episodes | success (95 % CI) | robots reached | makespan (mean, successes) | contacts | min body gap |
|---|---|---|---|---|---|---|
| plain Nav2 | 10 | 0/10 (0%–28%) | 0% | – | 3 | -0.02 |
| learned + Nav2 | 10 | 9/10 (60%–98%) | 92% | 89 s | 2 | -0.06 |
