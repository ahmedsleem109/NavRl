import numpy as np
import pytest

from navrl import baselines, metrics
from navrl.sim2d import maps
from navrl.sim2d.planner import GridPlanner
from navrl.sim2d.world import Sim


@pytest.mark.parametrize("name", list(maps.SCENARIOS))
@pytest.mark.parametrize("width", [0.5, 0.8])
def test_maps_connected_and_sampleable(name, width):
    scn = maps.make(name, width)
    rng = np.random.default_rng(0)
    starts, goals = scn.sample_task(4, rng, 0.105)
    pl = GridPlanner(scn, 0.105)
    for s, g in zip(starts, goals):
        path = pl.plan(s, g)
        assert path is not None and len(path) > 2
        assert np.all(scn.clearance_at(path) > 0.105)


def test_single_robot_reaches_goal():
    scn = maps.make("corridor_swap", 0.6)
    sim = Sim(scn, 1, seed=0)
    log = sim.run()
    m = metrics.episode_metrics(log, sim.spec.radius, False)
    assert m["success"] == 1 and m["collisions"] == 0


def test_b2_resolves_two_robot_corridor_swap():
    scn = maps.make("corridor_swap", 0.6)
    coord, p = baselines.make("B2")
    sim = Sim(scn, 2, seed=0, coordinator=coord, base_params=p)
    m = metrics.episode_metrics(sim.run(), sim.spec.radius, False)
    assert m["success"] == 1 and m["collisions"] == 0


def test_deadlock_detector():
    T, N = 1000, 2
    t = np.arange(T) * 0.1
    pos = np.zeros((T, N, 2)); pos[:, 1, 0] = 0.5        # robots close together
    d2g = np.full((T, N), 5.0)                            # no progress at all
    ev = metrics.deadlock_events(t, pos, d2g, np.zeros((T, N), int), np.ones((T, N), bool))
    assert len(ev) == 2 and all(res is False for *_, res in ev)


def test_conflict_zones():
    from navrl.baselines import conflict_zones
    assert conflict_zones(maps.make("corridor_swap", 0.6), 0.105, 1.1, 0.6)[2] == 1
    assert conflict_zones(maps.make("warehouse_aisles", 0.6), 0.105, 1.1, 0.6)[2] == 5


def test_b3_resolves_corridor_swap():
    scn = maps.make("corridor_swap", 0.6)
    coord, p = baselines.make("B3")
    sim = Sim(scn, 4, seed=0, coordinator=coord, base_params=p)
    m = metrics.episode_metrics(sim.run(), sim.spec.radius, False)
    assert m["success"] == 1 and m["collisions"] == 0
