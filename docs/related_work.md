# Related work & landscape (searched 2026-11-29)

## Open-source / Nav2 ecosystem
| Project | What it is | Relevance |
|---|---|---|
| Nav2 core ([issue #1245](https://github.com/ros-planning/navigation2/issues/1245), [Route Server RFC](https://discourse.openrobotics.org/t/nav2-request-for-comment-route-server/28410)) | Maintainers deliberately keep multi-robot traffic out of core. They suggest plugin interfaces so users can inject it. | **The gap is confirmed.** Ship as a plugin and package, not a fork. |
| [nav2_route (Kilted)](http://docs.ros.org/en/ros2_packages/kilted/api/nav2_route/__README.html) | First Nav2 release with the Route Server. It has hooks for rerouting on multi-robot constraints (ReroutingService, blocked IDs). | **Integration opportunity**: a coordinator could feed the route server's blocked edges. Kilted/Jazzy need Ubuntu 24.04 (Docker). |
| Open-RMF / [free_fleet](https://github.com/open-rmf/free_fleet/pull/228), [Ekumen write-up](https://ekumenlabs.com/blog/posts/nav2-open-rmf-fleet-coordination/) | Centralized traffic schedule. Heavy to set up; robots outside RMF still deadlock. | The centralized alternative we position against: decentralized, no infrastructure. |
| [amr-nav-fleet-stack](https://github.com/FERBIN12/amr-nav-fleet-stack), [rosnav](https://github.com/darshmenon/rosnav) | Hobby/portfolio stacks with fleet modules. The first measures aisle deadlocks, but neither is a drop-in resolver. | Shows demand; no established package. |

**No widely adopted, decentralized Nav2 deadlock/coordination package was found.**

## Closest research
| Paper | Approach | Difference from ours |
|---|---|---|
| [CoRL-MPPI](https://arxiv.org/abs/2511.09331) (Dergachev et al.) | IPPO policy biases MPPI's *sampling distribution*. Decentralized; replaces the Nav2 controller. Up to 96 agents in numerical sims, 10 TB3 in Gazebo; no narrow-bottleneck test; no code found. | **Closest competitor.** We keep the stock Nav2 MPPI (parameter space only), target bottleneck deadlocks, and add discrete coordination actions. Must cite; compare if code appears. |
| [Virtual Traffic Lights](https://arxiv.org/abs/2511.07811) (Gupta et al.) | Decentralized planning; a central node gives stop/go per conflict zone. Nav2 quadrupeds. | This is our planned **B3** (passage reservation). Implement it as a baseline. |
| [Shifted Yielding Areas](https://arxiv.org/abs/2303.09139) (He, Pan, Manocha, ICRA 2023) | Decentralized: moves the conflict point into nearby open areas by modulating the reference path and speed in narrow passages. | Rule/optimization-based decentralized yielding, close to B2. **Strong-baseline candidate.** |
| APPLR ([2011.00397](https://arxiv.org/abs/2011.00397)) | Single-robot RL in parameter space of a classical planner. | We extend this to multiple interacting robots. |
| Müller, MARL for deadlock handling ([2511.07071](https://arxiv.org/abs/2511.07071)); RL-MAPF hybrid ([2511.22685](https://arxiv.org/abs/2511.22685)); Social Mini-Games ([2508.13459](https://arxiv.org/abs/2508.13459)) | MARL / hybrid deadlock resolution, not Nav2-native. | Cite; differentiate on Nav2 integration and parameter adaptation. |
| SRL-MPC ([2608.21175](https://arxiv.org/abs/2608.21175)) | RL outputs bounded increments to MPC weights and the safety distance online. | Analogous action design (bounded parameter changes). |

## Community activity (ROS Discourse, checked 2026-11-30)
* **Open-RMF Next-Gen** (GSoC 2026): a *centralized* path server (PiBT) plans for all robots, and Nav2
  follows locally; replans after 300 ms of blockage. Prototype in Rust.
  [thread](https://discourse.openrobotics.org/t/next-gen-open-rmf-traffic-management/57646)
* **Interoperability SIG, Feb 2026**: heterogeneous MAPF + "safety bubbles" so Nav2 can manoeuvre
  locally without a "global stop". No code.
  [thread](https://discourse.openrobotics.org/t/interoperability-special-interest-group-5-february-2026-making-multi-agent-path-finding-real-world-ready/52263)
* **pycoordination** (July 2026): Python port of coordination_oru (precedence constraints over
  trajectory envelopes); no Nav2 integration, GPL-3.0, no replies.
  [thread](https://discourse.openrobotics.org/t/multi-robot-coordination-package-python-port-of-orebro-universitys-coordination-oru/56705)
* Many hobby repos reinvent ad-hoc yielding / timed release for head-on Nav2 deadlocks.
* **Takeaway:** organized effort is centralized; nobody builds the decentralized drop-in layer.
  Demand is real but quiet (0–1 replies per thread), so a working demo matters more than an
  announcement.

## Positioning (what is defensible)
0. Complementary to Open-RMF: the whole solution where no central system exists, and the local
   layer + fallback where one does.
1. Drop-in and decentralized: stock Nav2 and MPPI stay unchanged, and the policy only touches bounded params and BT actions.
2. Bottleneck deadlocks, which CoRL-MPPI does not test.
3. Robust to unreliable communication and mixed fleets, which is where centralized, traffic-light and RMF approaches are weakest.
4. Open benchmark: multi-robot Nav2 scenarios + metrics (none exists).
