"""Tests for DoorBelief and AStarReplanAgent in agents/astar.py (Member 1, step 3)."""

import numpy as np
import pytest

from agents.astar import AStarReplanAgent, DoorBelief, oracle_cost
from agents.base import Observation
from experiments.runner import run_single
from sim.grid import GridWorld
from sim.maps.loader import Door, MapData, load_map
from sim.schedules import blocked_route, load_schedule
from logging_utils.run_logger import REPO_ROOT

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")
SCHEDULES = REPO_ROOT / "experiments" / "configs" / "schedules"
REG = {"astar_replan": lambda seed, map_data, run_env, **p: AStarReplanAgent(map_data, **p)}
SHORT = {"mode": "fixed", "episodes": 5}


def run_episode(env, agent):
    """One episode in GridWorld; returns (actions, total cost, reached goal)."""
    obs = env.reset()
    agent.reset(obs)
    actions, total, tr = [], 0.0, None
    while tr is None or not tr.done:
        a = agent.act(obs)
        tr = env.step(a)
        agent.observe(tr)
        actions.append(a)
        total += tr.cost
        obs = tr.observation
    return actions, total, obs.at_goal


def phase2(result):
    return [e for e in result.episodes if e["phase"] == "phase2"]


# ---------- DoorBelief ----------

def test_belief_starts_from_the_map_file_and_follows_observations():
    m = load_map("map2_offices")                  # A starts open, B starts closed
    b = DoorBelief(m)
    assert b.believed_open == {"A": True, "B": False}
    assert b.blocked() == frozenset({m.doors["B"].cell})
    # Seeing A closed changes the belief (and is counted); seeing it closed again does not.
    assert b.update(Observation(cell=(10, 11), adjacent_doors={"A": False}, at_goal=False))
    assert not b.update(Observation(cell=(10, 11), adjacent_doors={"A": False}, at_goal=False))
    assert b.believed_open["A"] is False and b.changes == 1
    assert m.doors["A"].cell in b.blocked()
    # Neighbours exclude believed-closed doors: from (10, 11), right is door A.
    assert ("right", (10, 12)) not in b.neighbours((10, 11))
    assert not b.passable(m.doors["A"].cell)


# ---------- following a correct belief ----------

@pytest.mark.parametrize("map_name", MAPS)
def test_with_a_correct_belief_every_episode_costs_exactly_the_oracle(map_name):
    """Doors as in the map file, so the belief is right: A* plans once per episode and the
    cost equals the oracle's optimal cost every time."""
    env = GridWorld(map_name)
    agent = AStarReplanAgent(env.map_data)
    best = oracle_cost(env.map_data, env.door_states())
    for _ in range(3):
        _, total, success = run_episode(env, agent)
        assert success and total == best
    log = agent.log()
    assert log["replans"] == log["replans_episode"] == 3
    assert log["replans_door"] == 0 and log["no_path"] == 0


# ---------- the two core disruptions ----------

@pytest.mark.parametrize("map_name", MAPS)
def test_blocked_route_is_seen_replanned_around_and_never_bumped(map_name):
    """Door A (on the preferred route) closes. The agent sees it when it gets next to it,
    replans from scratch, still reaches G, never walks into the door, and from the next episode
    on (belief now correct) takes the new optimal route."""
    r = run_single(blocked_route(map_name, "A"), "astar_replan", {}, seed=0, phase1=SHORT,
                   phase2_episodes=5, max_extra=0, registry=REG)
    p2 = phase2(r)
    assert all(e["success"] for e in p2)
    assert sum(e["blocked_door"] for e in p2) == 0
    assert all(e["excess_cost"] == 0 for e in p2[1:])
    assert r.agent_scalars["end"]["replans_door"] >= 1


@pytest.mark.parametrize("map_name", MAPS)
def test_new_shortcut_is_never_discovered(map_name):
    """KNOWN LIMITATION (reported in paper/notes/member1_notes.md): after the shortcut door
    opens, the agent still believes it closed, and its route never passes next to it, so it never
    sees it open. Excess cost stays the same, above 0, in every Phase-2 episode."""
    r = run_single(load_schedule(SCHEDULES / f"{map_name}_new_shortcut.json"), "astar_replan", {},
                   seed=0, phase1=SHORT, phase2_episodes=10, max_extra=0, registry=REG)
    excess = [e["excess_cost"] for e in phase2(r)]
    assert excess[0] > 0 and all(x == excess[0] for x in excess)
    assert all(e["success"] for e in phase2(r))


# ---------- slips, reproducibility, fallback ----------

def test_slips_push_it_off_its_route_and_it_replans():
    r = run_single(blocked_route("map1_corridors", "A"), "astar_replan", {}, seed=0, phase1=SHORT,
                   phase2_episodes=10, max_extra=0, slip_prob=0.1, registry=REG)
    assert all(e["success"] for e in r.episodes)
    assert r.agent_scalars["end"]["replans_off_path"] > 0


def test_runs_are_reproducible():
    def once():
        env = GridWorld("map2_offices", slip_prob=0.1, seed=7)
        agent = AStarReplanAgent(env.map_data)
        acts = [run_episode(env, agent)[0] for _ in range(3)]
        env.set_door("A", False)
        acts += [run_episode(env, agent)[0] for _ in range(3)]
        return acts, agent.log()
    (a1, l1), (a2, l2) = once(), once()
    assert a1 == a2
    assert l1["replans"] == l2["replans"]
    assert np.array_equal(l1["plan_expansions"], l2["plan_expansions"])


def test_log_has_one_expansion_entry_per_plan():
    env = GridWorld("map3_deadends")
    agent = AStarReplanAgent(env.map_data)
    run_episode(env, agent)
    log = agent.log()
    assert len(log["plan_expansions"]) == log["replans"] + log["no_path"]
    assert log["expansions_total"] == float(log["plan_expansions"].sum())


def test_if_the_belief_cuts_off_the_goal_it_assumes_unseen_doors_open():
    """Cannot happen on our maps (G is reachable with every door closed), so it is tested on a
    hand-made corridor whose only door is believed closed and is out of sight."""
    m = MapData(name="corridor", size=(3, 7), grid=("#######", "#S..AG#", "#######"),
                start=(1, 1), goal=(1, 5), doors={"A": Door(cell=(1, 4), initially_open=False)})
    agent = AStarReplanAgent(m)
    obs = Observation(cell=(1, 1), adjacent_doors={}, at_goal=False)
    agent.reset(obs)
    assert agent.act(obs) == "right"
    assert agent.log()["no_path"] == 1 and agent.belief.believed_open["A"] is True


def test_rejects_non_positive_cost():
    with pytest.raises(ValueError):
        AStarReplanAgent(load_map("map1_corridors"), cost=0)
