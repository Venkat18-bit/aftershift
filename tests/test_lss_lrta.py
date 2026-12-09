"""Tests for LSSLRTAStarAgent in agents/lrta.py (Member 1, step 5)."""

import numpy as np
import pytest

from agents.astar import oracle_cost, oracle_cost_to_go
from agents.base import Observation
from agents.lrta import LRTAStarAgent, LSSLRTAStarAgent
from experiments.runner import run_single
from logging_utils.run_logger import REPO_ROOT
from sim.grid import GridWorld
from sim.maps.loader import MapData, load_map
from sim.schedules import DoorChange, Schedule, blocked_route, load_schedule

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")
SCHEDULES = REPO_ROOT / "experiments" / "configs" / "schedules"
REG = {"lss_lrta": lambda seed, map_data, run_env, **p: LSSLRTAStarAgent(map_data, **p)}
P1 = {"mode": "fixed", "episodes": 60}

# A straight corridor: S at (1,1), G at (1,5), 4 moves.
CORRIDOR = MapData(name="corridor", size=(3, 7), grid=("#######", "#S...G#", "#######"),
                   start=(1, 1), goal=(1, 5), doors={})


def trace(env, agent, episodes):
    """Run episodes; returns (every action, every episode cost)."""
    actions, costs = [], []
    for _ in range(episodes):
        obs = env.reset()
        agent.reset(obs)
        total, tr = 0.0, None
        while tr is None or not tr.done:
            a = agent.act(obs)
            tr = env.step(a)
            agent.observe(tr)
            actions.append(a)
            total += tr.cost
            obs = tr.observation
        costs.append(total)
    return actions, costs


def phase(result, name):
    return [e for e in result.episodes if e["phase"] == name]


def obs(cell):
    return Observation(cell=cell, adjacent_doors={}, at_goal=False)


# ---------- k = 1 is LRTA* ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("h0", ["manhattan", "zero"])
@pytest.mark.parametrize("slip", [0.0, 0.2])
def test_lookahead_1_behaves_exactly_like_lrta(map_name, h0, slip):
    """Team plan correctness test. With k = 1 the local search space is the robot's cell alone,
    the backup is the LRTA* update and the move goes to the best neighbour, with the same tie rule:
    over 30 episodes (with and without slips) every action and every estimate is identical."""
    e1, e2 = GridWorld(map_name, slip_prob=slip, seed=5), GridWorld(map_name, slip_prob=slip, seed=5)
    lrta = LRTAStarAgent(e1.map_data, h0=h0)
    lss = LSSLRTAStarAgent(e2.map_data, lookahead=1, h0=h0)
    assert trace(e1, lrta, 30)[0] == trace(e2, lss, 30)[0]
    a, b = lrta.log(), lss.log()
    assert np.array_equal(a["h_table"], b["h_table"], equal_nan=True)
    assert a["h_updates"] == b["h_updates"] == b["searches"]


# ---------- one search by hand ----------

def test_one_search_on_a_corridor_by_hand():
    """Zero estimates, k = 2, robot at S = (1,1) in a corridor.
    Bounded A*: expand (1,1), then (1,2) -> CLOSED = [(1,1), (1,2)], frontier = [(1,3)], H(1,3) = 0.
    Backup from the frontier inwards: H(1,2) = 1 + 0 = 1, then H(1,1) = 1 + 1 = 2.
    Move: the path to the frontier cell (1,3) is two moves right, made WITHOUT searching again."""
    agent = LSSLRTAStarAgent(CORRIDOR, lookahead=2, h0="zero")
    agent.reset(obs((1, 1)))
    assert agent.act(obs((1, 1))) == "right"
    assert agent.H == {(1, 1): 2.0, (1, 2): 1.0}
    log = agent.log()
    assert log["searches"] == 1 and list(log["lss_sizes"]) == [2.0] and log["h_raised"] == 2

    # The robot moves as planned: the second move follows the same path, no new search.
    from agents.base import Transition
    agent.observe(Transition(prev_cell=(1, 1), action="right", new_cell=(1, 2), cost=1.0,
                             blocked=None, slipped=False, observation=obs((1, 2)), done=False))
    assert agent.act(obs((1, 2))) == "right"
    assert agent.log()["searches"] == 1


def test_search_stops_at_the_goal():
    """With a large k, A* stops when G is the next cell to expand: one search, straight to G."""
    agent = LSSLRTAStarAgent(CORRIDOR, lookahead=100)
    agent.reset(obs((1, 1)))
    agent.act(obs((1, 1)))
    assert agent._path == [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]
    assert list(agent.log()["lss_sizes"]) == [4.0]                # G itself is not expanded


def test_rejects_bad_lookahead():
    m = load_map("map1_corridors")
    for bad in (0, -3, 2.5):
        with pytest.raises(ValueError):
            LSSLRTAStarAgent(m, lookahead=bad)


# ---------- a building that does not change ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("k", [10, 30, 100])
@pytest.mark.parametrize("h0", ["manhattan", "zero"])
def test_converges_to_the_oracle_and_estimates_stay_admissible(map_name, k, h0):
    env = GridWorld(map_name)
    agent = LSSLRTAStarAgent(env.map_data, lookahead=k, h0=h0)
    _, costs = trace(env, agent, 60)
    assert costs[-10:] == [oracle_cost(env.map_data, env.door_states())] * 10
    true = oracle_cost_to_go(env.map_data, env.door_states())
    assert all(agent.H[s] <= true[s] for s in agent.H)
    assert agent.log()["h_lowered"] == 0


@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("h0", ["manhattan", "zero"])
def test_larger_lookahead_learns_the_stable_building_at_no_more_cost(map_name, h0):
    """Team plan H1: larger local search spaces need fewer trips. Measured as the Phase-1 excess
    cost (60 episodes, seed 0), which does not increase with k. Every search expands at most k
    cells (fewer when the goal comes first, so the MEAN search size is not monotone in k)."""
    excess = []
    for k in (1, 10, 30, 100):
        r = run_single(blocked_route(map_name, "A"), "lss_lrta", {"lookahead": k, "h0": h0}, seed=0,
                       phase1=P1, phase2_episodes=1, max_extra=0, registry=REG)
        excess.append(sum(e["excess_cost"] for e in phase(r, "phase1")))
        assert 1 <= r.agent_scalars["p1"]["lss_size_mean"] <= k
    assert excess == sorted(excess, reverse=True)


# ---------- the disruptions ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("k", [10, 30, 100])
def test_recovers_after_a_blocked_route_and_never_bumps_the_door(map_name, k):
    r = run_single(blocked_route(map_name, "A"), "lss_lrta", {"lookahead": k}, seed=0, phase1=P1,
                   phase2_episodes=30, max_extra=0, registry=REG)
    p2 = phase(r, "phase2")
    assert all(e["success"] for e in p2)
    assert sum(e["blocked_door"] for e in p2) == 0
    assert all(e["excess_cost"] == 0 for e in p2[-10:])


def test_stops_early_when_a_closed_door_appears_on_its_path():
    """Map 2, k = 100: the robot plans a long path through door A; when A has closed it sees it
    next to the path, abandons the rest of the path and searches again."""
    r = run_single(blocked_route("map2_offices", "A"), "lss_lrta", {"lookahead": 100}, seed=0,
                   phase1=P1, phase2_episodes=3, max_extra=0, registry=REG)
    assert r.agent_scalars["p1"]["early_stops"] == 0
    assert r.agent_scalars["end"]["early_stops"] >= 1


@pytest.mark.parametrize("map_name", MAPS)
def test_new_shortcut_is_never_used(map_name):
    r = run_single(load_schedule(SCHEDULES / f"{map_name}_new_shortcut.json"), "lss_lrta",
                   {"lookahead": 30}, seed=0, phase1=P1, phase2_episodes=30, max_extra=0,
                   registry=REG)
    excess = [e["excess_cost"] for e in phase(r, "phase2")]
    assert excess[0] > 0 and all(x == excess[0] for x in excess)


@pytest.mark.parametrize("map_name, stuck_excess", [("map1_corridors", 6.0), ("map2_offices", 18.0)])
def test_pitfall_reopened_door_is_not_used_even_with_a_large_lookahead(map_name, stuck_excess):
    """Door A closes at Phase-2 episode 0 and reopens at episode 20 (seed 0, k = 100). As with
    LRTA*, the robot stays on its detour. The lookahead does not help, because it searches the
    BELIEVED map: A was last seen closed, so every search plans around it, and the robot never
    passes next to A to see that it reopened."""
    s = Schedule(name=f"{map_name}_close_reopen", map_name=map_name, test="blocked_route",
                 changes=(DoorChange(0, {"A": False}), DoorChange(20, {"A": True})))
    r = run_single(s, "lss_lrta", {"lookahead": 100}, seed=0, phase1=P1, phase2_episodes=60,
                   max_extra=0, registry=REG)
    p2 = phase(r, "phase2")
    assert p2[19]["excess_cost"] == 0
    assert all(e["excess_cost"] == stuck_excess for e in p2[20:])


# ---------- logging and reproducibility ----------

def test_log_and_reproducibility():
    def once():
        env = GridWorld("map2_offices", slip_prob=0.1, seed=11)
        agent = LSSLRTAStarAgent(env.map_data, lookahead=30, h0="zero")
        acts, _ = trace(env, agent, 10)
        return acts, agent.log()
    (a1, l1), (a2, l2) = once(), once()
    assert a1 == a2
    assert np.array_equal(l1["h_table"], l2["h_table"], equal_nan=True)
    assert np.array_equal(l1["lss_sizes"], l2["lss_sizes"])
    assert len(l1["lss_sizes"]) == l1["searches"]
    assert l1["expansions_total"] == l1["lss_sizes"].sum()
    assert l1["lss_sizes"].max() <= 30
