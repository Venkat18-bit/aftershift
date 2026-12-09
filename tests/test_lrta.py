"""Tests for LRTAStarAgent in agents/lrta.py (Member 1, step 4)."""

import numpy as np
import pytest

from agents.astar import oracle_cost, oracle_cost_to_go
from agents.base import Observation
from agents.lrta import LRTAStarAgent
from experiments.runner import run_single
from logging_utils.run_logger import REPO_ROOT
from sim.grid import GridWorld
from sim.maps.loader import MapData, load_map
from sim.schedules import DoorChange, Schedule, blocked_route, load_schedule

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")
SCHEDULES = REPO_ROOT / "experiments" / "configs" / "schedules"
REG = {"lrta": lambda seed, map_data, run_env, **p: LRTAStarAgent(map_data, **p)}

# A 5x5 room with one wall block: S top-left, G bottom-right, optimal cost 4.
TINY = MapData(name="tiny", size=(5, 5),
               grid=("#####", "#S..#", "#.#.#", "#..G#", "#####"),
               start=(1, 1), goal=(3, 3), doors={})


def episode(env, agent):
    obs = env.reset()
    agent.reset(obs)
    total, tr = 0.0, None
    while tr is None or not tr.done:
        tr = env.step(agent.act(obs))
        agent.observe(tr)
        total += tr.cost
        obs = tr.observation
    return total, obs.at_goal


def phase(result, name):
    return [e for e in result.episodes if e["phase"] == name]


def close_then_reopen(map_name):
    """Door A open in Phase 1, closed at Phase-2 episode 0, reopened at Phase-2 episode 20."""
    return Schedule(name=f"{map_name}_close_reopen", map_name=map_name, test="blocked_route",
                    changes=(DoorChange(0, {"A": False}), DoorChange(20, {"A": True})))


def obs(cell):
    return Observation(cell=cell, adjacent_doors={}, at_goal=False)


# ---------- initial estimates and the update rule ----------

def test_initial_estimates():
    m = load_map("map1_corridors")
    s = (m.goal[0], m.goal[1] - 3)
    assert LRTAStarAgent(m).h0(s) == 3.0
    assert LRTAStarAgent(m, cost=2.0).h0(s) == 6.0
    assert LRTAStarAgent(m, h0="zero").h0(s) == 0.0
    assert LRTAStarAgent(m).h0(m.goal) == 0.0
    with pytest.raises(ValueError):
        LRTAStarAgent(m, h0="euclid")
    with pytest.raises(ValueError):
        LRTAStarAgent(m, cost=0)


def test_update_sets_h_to_the_best_neighbour_and_moves_there():
    """At S=(1,1) of TINY the neighbours are (2,1) below and (1,2) to the right, both at
    Manhattan distance 3 from G. H(S) <- min(1 + 3, 1 + 3) = 4, equal to h0(S) = 4 (so not
    counted as raised), and the tie goes to the first action in ACTIONS: down."""
    agent = LRTAStarAgent(TINY)
    agent.reset(obs((1, 1)))
    assert agent.act(obs((1, 1))) == "down"
    assert agent.H[(1, 1)] == 4.0
    assert agent.log()["h_updates"] == 1 and agent.log()["h_raised"] == 0


def test_update_raises_a_local_minimum():
    """With zero estimates every neighbour looks like 0, so H(S) is raised to c + 0 = 1."""
    agent = LRTAStarAgent(TINY, h0="zero")
    agent.reset(obs((1, 1)))
    agent.act(obs((1, 1)))
    assert agent.H[(1, 1)] == 1.0 and agent.log()["h_raised"] == 1


# ---------- a building that does not change ----------

@pytest.mark.parametrize("h0", ["manhattan", "zero"])
def test_converges_to_the_optimal_route_on_a_tiny_map(h0, monkeypatch):
    """Team plan correctness test: LRTA* reaches the optimal route on a tiny map."""
    import sim.grid
    monkeypatch.setattr(sim.grid, "load_map", lambda name: TINY)
    env = GridWorld("tiny")
    agent = LRTAStarAgent(TINY, h0=h0)
    costs = [episode(env, agent)[0] for _ in range(20)]
    assert costs[-5:] == [4.0] * 5


@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("h0", ["manhattan", "zero"])
def test_converges_to_the_oracle_route_and_estimates_stay_admissible(map_name, h0):
    """Repeated trips on an unchanged map converge to the oracle cost (Korf 1990). With admissible,
    consistent initial estimates H only goes UP and never above the true cost-to-go h*."""
    env = GridWorld(map_name)
    agent = LRTAStarAgent(env.map_data, h0=h0)
    costs = [episode(env, agent)[0] for _ in range(100)]
    assert costs[-10:] == [oracle_cost(env.map_data, env.door_states())] * 10
    true = oracle_cost_to_go(env.map_data, env.door_states())
    assert all(agent.H[s] <= true[s] for s in agent.H)
    assert agent.log()["h_lowered"] == 0


@pytest.mark.parametrize("map_name", MAPS)
def test_grid_distance_start_learns_cheaper_than_zero_start(map_name):
    """Team plan comparison: grid-distance vs zero starting estimates. The informed start pays
    less excess cost while learning the stable building."""
    def phase1_excess(h0):
        r = run_single(blocked_route(map_name, "A"), "lrta", {"h0": h0}, seed=0,
                       phase1={"mode": "fixed", "episodes": 60}, phase2_episodes=1, max_extra=0,
                       registry=REG)
        return sum(e["excess_cost"] for e in phase(r, "phase1"))
    assert phase1_excess("manhattan") < phase1_excess("zero")


# ---------- the disruptions ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("h0", ["manhattan", "zero"])
def test_recovers_after_a_blocked_route(map_name, h0):
    r = run_single(blocked_route(map_name, "A"), "lrta", {"h0": h0}, seed=0,
                   phase1={"mode": "fixed", "episodes": 60}, phase2_episodes=40, max_extra=0,
                   registry=REG)
    p2 = phase(r, "phase2")
    assert all(e["success"] for e in p2)
    assert all(e["excess_cost"] == 0 for e in p2[-10:])


@pytest.mark.parametrize("map_name", MAPS)
def test_new_shortcut_is_never_used(map_name):
    """After the shortcut door opens, the learned estimates keep the robot on its old route, where
    it never comes next to the door: the excess cost stays the same in every Phase-2 episode."""
    r = run_single(load_schedule(SCHEDULES / f"{map_name}_new_shortcut.json"), "lrta", {}, seed=0,
                   phase1={"mode": "fixed", "episodes": 60}, phase2_episodes=30, max_extra=0,
                   registry=REG)
    excess = [e["excess_cost"] for e in phase(r, "phase2")]
    assert excess[0] > 0 and all(x == excess[0] for x in excess)


@pytest.mark.parametrize("map_name, stuck_excess", [("map1_corridors", 6.0), ("map2_offices", 18.0)])
def test_pitfall_reopened_door_is_not_used_again(map_name, stuck_excess):
    """KNOWN PITFALL (team plan, Member 1). Door A closes, LRTA* raises the estimates of the cells
    that led to it and learns a detour; then A reopens. The raised estimates now OVERESTIMATE the
    true cost-to-go, so those cells look worse than they are and the robot never walks back to A:
    the detour's excess cost stays for all 40 episodes after the reopening (seed 0, no slips).
    The update never lowers them because the robot never revisits them."""
    r = run_single(close_then_reopen(map_name), "lrta", {}, seed=0,
                   phase1={"mode": "fixed", "episodes": 60}, phase2_episodes=60, max_extra=0,
                   registry=REG)
    p2 = phase(r, "phase2")
    assert p2[19]["excess_cost"] == 0                           # had recovered while A was closed
    assert all(e["excess_cost"] == stuck_excess for e in p2[20:])  # never uses reopened A

    # The mechanism: some learned estimates are now above the true cost-to-go (all doors as at the end).
    m = load_map(map_name)
    agent = LRTAStarAgent(m)
    env = GridWorld(map_name)
    for _ in range(60):
        episode(env, agent)
    env.set_door("A", False)
    for _ in range(20):
        episode(env, agent)
    env.set_door("A", True)
    for _ in range(40):
        episode(env, agent)
    true = oracle_cost_to_go(m, env.door_states())
    assert any(agent.H[s] > true[s] for s in agent.H)


def test_pitfall_does_not_appear_on_map3():
    """On map 3 the robot returns to the reopened door A (seed 0, grid-distance start): the
    pitfall depends on the layout, which the notes report."""
    r = run_single(close_then_reopen("map3_deadends"), "lrta", {}, seed=0,
                   phase1={"mode": "fixed", "episodes": 60}, phase2_episodes=60, max_extra=0,
                   registry=REG)
    assert all(e["excess_cost"] == 0 for e in phase(r, "phase2")[20:])


# ---------- logging and reproducibility ----------

def test_log_tables_have_the_map_shape():
    env = GridWorld("map2_offices")
    agent = LRTAStarAgent(env.map_data)
    episode(env, agent)
    log = agent.log()
    assert log["h_table"].shape == (15, 15) and log["h_updated"].shape == (15, 15)
    assert np.isnan(log["h_table"][0, 0])                        # a wall
    assert log["h_table"][env.goal] == 0.0
    assert log["h_updated"].sum() == log["h_cells"] == len(agent.H)
    assert log["h_updates"] >= log["h_cells"]


def test_runs_are_reproducible():
    def once():
        env = GridWorld("map3_deadends", slip_prob=0.1, seed=3)
        agent = LRTAStarAgent(env.map_data, h0="zero")
        costs = [episode(env, agent)[0] for _ in range(10)]
        return costs, agent.log()
    (c1, l1), (c2, l2) = once(), once()
    assert c1 == c2
    assert np.array_equal(l1["h_table"], l2["h_table"], equal_nan=True)
