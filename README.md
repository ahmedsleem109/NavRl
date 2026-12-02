# navRl: decentralized right-of-way for mixed robot fleets

**Robots from different vendors sharing narrow corridors, aisles and doorways, with no central
coordinator.** navRl is a learned right-of-way layer that sits on top of each robot's existing
navigation stack (e.g. ROS 2 Nav2). Every few hundred milliseconds it decides, for its own robot
only: **go, yield, back off or make way**.

![Open-RMF (top) vs navRl (bottom), same task, one robot from another vendor (circled), Gazebo](docs/media/vs_openrmf_foreign_robot.gif)

*Live Gazebo runs, TurtleBot3 Waffles, same task for both. The orange robot belongs to another
vendor: plain Nav2, never yields, in neither system. Top: Open-RMF, stuck at 3/4. Bottom:
navRl, all 4 parked on their goals. More: [8 robots, 2 foreign](docs/media/vs_openrmf_warehouse_8robots.mp4),
[narrow aisle, all integrated](docs/media/vs_openrmf_narrow_aisle.mp4). Each clip is a single
run; rates over many tasks are below.*

## Why

Hospitals, airports, warehouses and factories increasingly run robots from several vendors in
the same spaces. Each vendor's fleet manager only controls its own robots. Open-RMF can
coordinate them, but only robots that are integrated into its central traffic schedule, and only
while their messages arrive. In narrow spaces, everything else falls back to "whoever gets there
first", which deadlocks.

navRl targets exactly that situation:

- **No central coordinator.** Each robot decides from its own sensing plus neighbours' messages
  when they arrive. There is no server and no single point of failure.
- **Mixed fleets.** It is trained with robots of different sizes and speeds in one scene.
- **Robots that don't cooperate.** Some robots are plain Nav2 that never yield and send nothing.
  navRl robots work around them.
- **Message loss.** It is trained with up to 30 % of messages dropped. Messages help, but nothing
  depends on them.
- **Drop-in.** Nav2 keeps planning and driving. navRl only gates what reaches the wheels: Nav2's
  command, a stop, or a short manoeuvre.

## Results so far

> **Being rerun (December 2026).** The numbers below were measured with an episode that ended
> once every robot had *touched* its goal. We found that navRl robots often reached their goal
> and then moved aside for others, so that rule overstated success. navRl now has a parking
> guard ([navrl/marl/park.py](navrl/marl/park.py)): arrived robots hold their goal and only move
> aside when another robot needs the space. Success now requires every robot to be parked on its
> goal at the same time at the end. All tables, including the Open-RMF comparison, are being
> rerun under this rule and will replace the ones below.

All numbers use the multi-vendor conditions: a mixed fleet (3 robot types), 15 % plain-Nav2
robots and up to 30 % message loss. Success means *every* robot reached its goal within the time
limit.

**Gazebo + Nav2, 4 robots, 1.1 m corridor, 10 held-out tasks**
([docs/r9_table.md](docs/r9_table.md)). Every Gazebo robot is a TurtleBot3 Waffle; the
learned-policy robots run the corridor policy `policies/corridor_n4_gazebo`.

| method | tasks fully completed | robots reached |
|---|---|---|
| plain Nav2 | 0 / 10 | 0 % |
| **navRl + Nav2** | **9 / 10** | **92 %** |

**Gazebo + Nav2, 8 robots, unseen warehouse, 10 fresh tasks**
([docs/r10_gazebo_8robots.md](docs/r10_gazebo_8robots.md)). The policy `policies/mixed_v1` never
saw this layout.

| method | tasks fully completed | robots reached | mean makespan | contacts |
|---|---|---|---|---|
| plain Nav2 | 7 / 10 | 82 % | 157 s | 5 |
| **navRl + Nav2** | **10 / 10** | **100 %** | **109 s** | **0** |

**Unseen layout.** One policy was trained on corridors, intersections and warehouse aisles, then
tested on a full warehouse it never saw: parking, 12 rack aisles, a packing room with 2 doorways.
128 held-out tasks per row ([docs/r6_generalisation.md](docs/r6_generalisation.md)).

![Unseen warehouse layout](docs/media/warehouse_layout.png)

| width | robots | **navRl** | always proceed | strict ID order + make way* |
|---|---|---|---|---|
| 1.1 m | 4 | **96 %** | 81 % | 77 % |
| 1.1 m | 8 | **87 %** | 50 % | 32 % |
| 1.2 m | 4 | **96 %** | 80 % | 77 % |
| 1.2 m | 8 | **88 %** | 52 % | 32 % |
| 1.4 m | 4 | **96 %** | 81 % | 70 % |
| 1.4 m | 8 | **89 %** | 48 % | 28 % |

\* This rule uses global knowledge of who has arrived, so it is an optimistic upper-bound-style
baseline, not deployable as is.

**What is not shown yet:**
- The comparison with Open-RMF (Open-RMF alone vs navRl alone; all integrated, foreign robots,
  30 % state/message loss, no comms) is being rerun under the stricter success rule above. Open-RMF
  runs through our own Nav2 fleet adapter and an auto-generated nav graph, so it is our baseline
  setup, not a verdict on Open-RMF.

These are tracked in [TASKS.md](TASKS.md).

## Quick start (no GPU, about 3 minutes)

```bash
git clone <this repo> navRl && cd navRl
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

# pretrained policy vs two rule baselines on 16 new corridor tasks, CPU
python scripts/eval_unseen.py policies/mixed_v1 --scenario corridor_swap --widths 1.1 \
    --robots 4 --tasks 16 --envs 16 --seed0 7000
```

Expected output (exact numbers vary slightly with hardware):

```
corridor_swap w=1.1 n=4 learned  success 0.938  robots reached 0.984  makespan 88 s
corridor_swap w=1.1 n=4 always   success 0.000  robots reached 0.016  makespan nan s
corridor_swap w=1.1 n=4 seq_mw   success 0.625  robots reached 0.656  makespan 129 s
```

Or with Docker: `docker build -t navrl . && docker run --rm navrl` (runs the same command).

Other scenarios: `--scenario warehouse | intersection | warehouse_aisles | doorway`,
`--robots 8`, `--widths 1.1 1.2 1.4`.

## How it works

- **Simulator** (`navrl/sim2d`, `navrl/marl/env.py`): a 2D multi-robot simulator, batched on the
  GPU. It has diff-drive robots with per-type sizes, speeds and accelerations, a local controller
  and collision monitor similar to Nav2's, and grid planners for each goal. It runs thousands of
  scenes in parallel, at about 160 k agent-steps/s on one RTX 4090.
- **Policy** (`navrl/marl/mappo.py`): MAPPO, i.e. a shared actor for all robots and a centralized
  critic that is used during training only.
  - Each robot's observation is its own state, plus its 3 nearest neighbours as sensed (position,
    velocity, size), plus what they last broadcast (distance to goal, last action) when the message
    arrived.
  - The actions are proceed, yield, back off and make way (pull aside to a free spot off others'
    routes).
- **ROS 2 / Gazebo bridge** (`ros2_ws/src/fleet_scenarios`, `navrl/marl/policy_server.py`).
  - Each robot's Nav2 keeps its real goal.
  - A velocity gate between Nav2 and the base passes Nav2's command for "go", zero for "yield",
    and a short local manoeuvre for "back off" and "make way".
  - The policy sees in Gazebo exactly the observation it was trained on.

## Reproducing

| result | command |
|---|---|
| train the generalist policy (about 40 min on an RTX 4090) | `python scripts/train_mappo.py --scenario corridor_swap intersection warehouse_aisles --width 1.1 1.4 1.8 --robots 4 6 8 --tasks 64 --envs 2048 --steps 200e6 --make-way --fleet burger waffle delivery --p-uncoop 0.15 --msg-loss 0.3 --init policies/corridor_n4_gazebo/agent_best.pt --out runs/r6_mix` |
| unseen warehouse table | `python scripts/eval_unseen.py policies/mixed_v1 --scenario warehouse --widths 1.1 1.2 1.4 --robots 4 8` |
| Gazebo table (ROS 2 Humble, Gazebo Classic, Nav2) | build `ros2_ws`, then `scripts/gz_policy_batch.sh corridor_swap_w110_wf policies/corridor_n4_gazebo results/gazebo/r9_n4 n4_s5000 ... n4_s5009` and `python scripts/r9_report.py results/gazebo/r9_n4` |
| Gazebo video | `RECORD=out.mp4 scripts/gz_policy_episode.sh corridor_swap_w110_wf n4_s5003 out.npz policies/corridor_n4_gazebo`, then `scripts/overlay_video.py` |

Task seeds are fixed:
- training tasks use seeds 1000+;
- checkpoint selection uses seeds 5000+;
- fresh test sets use 6000+ and 7000+.

## Repository layout

```
navrl/sim2d/       2D maps, planner, controller, rule baselines
navrl/marl/        batched GPU env, MAPPO, policy server for ROS 2
scripts/           training, evaluation, reports, Gazebo batch runs, videos
ros2_ws/           ROS 2 package: Gazebo worlds, multi-robot Nav2 launch, policy bridge
policies/          pretrained policies (mixed_v1: generalist; corridor_n4_gazebo: used in Gazebo)
docs/              result write-ups and media
```

## Status and limits

- This is research code. It has been tested in simulation (2D and Gazebo) only, not yet on
  physical robots.
- navRl decides right-of-way. It is **not** a safety system: the robot's own safety layer must
  stay in charge.
- Gazebo results so far use one robot type (TurtleBot3 Waffle). Mixed fleets and foreign
  plain-Nav2 robots in Gazebo come with the Open-RMF comparison.

## Using this on a real fleet?

If you run mixed-vendor robots and would like to try navRl on your site or robots, open an issue
or start a discussion. Integration help and site-specific training are available.

## License and attribution

Apache License 2.0, see [LICENSE](LICENSE). Copyright 2026 Ahmed Sleem.

You may use, modify and ship navRl, including commercially, **as long as you credit it**: any
redistribution of navRl or of software built on it must include the [NOTICE](NOTICE) file
(Apache-2.0, Section 4(d)), for example in your documentation or third-party notices. If you use
navRl in a paper, report or public demo, please cite it ([CITATION.cff](CITATION.cff); GitHub's
"Cite this repository" button gives BibTeX).
