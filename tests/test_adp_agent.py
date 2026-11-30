"""Tests for ADP on the real GridWorld maps (agents/adp.py). No slips."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agents.adp import ADPAgent, TransitionModel, best_action, exploration_function, value_iteration
from agents.base import ACTIONS, Observation, Transition
from sim.grid import GridWorld
from sim.maps.check_maps import door_combination_costs
from sim.maps.loader import WALL, load_map, shortest_route_cost

MAPS = ["map1_corridors", "map2_offices", "map3_deadends"]

# Row/column change per action. Written out here on purpose (not imported from sim/grid.py),
# so the true model below is an independent check of value iteration, not a copy of the simulator.
STEP = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
COST, PENALTY = 1.0, 1.0   # GridWorld defaults: a move costs 1, a failed move costs 1 + 1


def floor_cells(m, blocked):
    """Every enterable cell: not a wall and not a closed door. Row by row, so the order is fixed."""
    return [(r, c) for r, row in enumerate(m.grid) for c, ch in enumerate(row)
            if ch != WALL and (r, c) not in blocked]


def true_model(m, blocked):
    """The exact model of the building, built from the grid (deterministic, no slips):
    from each enterable cell, each action either moves (cost 1) or hits a wall / closed door /
    grid edge and stays (cost 1 + penalty). One record per (cell, action) gives P = 1."""
    model = TransitionModel()
    cells = set(floor_cells(m, blocked))
    for cell in floor_cells(m, blocked):
        for a in ACTIONS:
            target = (cell[0] + STEP[a][0], cell[1] + STEP[a][1])
            if target in cells:
                model.record(cell, a, target, COST)
            else:
                model.record(cell, a, cell, COST + PENALTY)
    return model


# ---------- value iteration with the TRUE model = BFS shortest costs (team-plan correctness test) ----------

@pytest.mark.parametrize("name", MAPS)
def test_value_iteration_with_true_model_matches_bfs(name):
    m = load_map(name)
    for closed in door_combination_costs(m):          # every open/closed combination of the doors
        blocked = {m.doors[d].cell for d in closed}
        U, sweeps = value_iteration(true_model(m, blocked), goals=[m.goal])
        for cell in floor_cells(m, blocked):
            bfs = shortest_route_cost(m.grid, cell, m.goal, blocked)
            assert bfs is not None, f"{name}: {cell} cut off with {sorted(closed)} closed"
            assert U[cell] == pytest.approx(bfs), f"{name}, closed={sorted(closed)}, cell={cell}"
        assert sweeps < 10_000                         # converged, not stopped by the cap


# ---------- ADPAgent on GridWorld ----------

def run_episode(env, agent):
    """One episode: reset both, then act / step / observe until done. Returns the total cost.
    (Local helper until experiments/runner.py exists.)"""
    obs = env.reset()
    agent.reset(obs)
    total, done = 0.0, False
    while not done:
        tr = env.step(agent.act(obs))
        agent.observe(tr)
        obs, total, done = tr.observation, total + tr.cost, tr.done
    return total


def drive(env, agent, actions):
    """Feed the agent a scripted walk (its own choices are ignored). Returns the last observation."""
    obs = env.reset()
    agent.reset(obs)
    for a in actions:
        tr = env.step(a)
        agent.observe(tr)
        obs = tr.observation
    return obs


# map1: start (7, 1); door C at (4, 7), A at (7, 7). This walk sees C first, then A.
SEE_C_THEN_A = ["up"] * 3 + ["right"] * 5 + ["left"] * 5 + ["down"] * 3 + ["right"] * 5


@pytest.mark.parametrize("door_memory", [False, True])
def test_reaches_optimal_cost_on_map1(door_memory):
    m = load_map("map1_corridors")
    optimal = shortest_route_cost(m.grid, m.start, m.goal)   # 12; BFS until Jimil's A* oracle exists
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, door_memory=door_memory)
    costs = [run_episode(env, agent) for _ in range(30)]
    assert costs[0] > optimal                                 # first episode explores
    assert costs[-5:] == [optimal] * 5                        # then reaches 12 and stays there


def test_plain_keys_show_only_adjacent_doors():
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1)
    obs = drive(env, agent, SEE_C_THEN_A)
    assert agent.state_key(obs) == ((7, 6), (("A", True),))  # next to A: A only, not C
    assert agent.state_key(env.reset()) == ((7, 1), ())      # at the start: no door visible


def test_door_memory_keys_list_every_seen_door_sorted():
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, door_memory=True)
    obs = drive(env, agent, SEE_C_THEN_A)
    assert list(agent.memory) == ["C", "A"]                   # seen in this order ...
    remembered = (("A", True), ("C", True))                   # ... but the key is sorted by id
    assert agent.state_key(obs) == ((7, 6), remembered)
    agent.reset(env.reset())                                  # new episode: memory persists
    assert agent.state == ((7, 1), remembered)


def test_door_memory_states_are_new_after_a_door_change():
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, door_memory=True)
    for _ in range(15):
        run_episode(env, agent)                               # Phase 1: learns the route through A
    assert agent.memory["A"] is True
    env.set_door("A", False)                                  # the building changes
    obs = env.reset()
    agent.reset(obs)
    done = False
    while not done and agent.memory["A"]:                     # walk until the robot SEES A closed
        tr = env.step(agent.act(obs))
        agent.observe(tr)
        obs, done = tr.observation, tr.done
    assert agent.memory["A"] is False
    assert dict(agent.state[1])["A"] is False                 # the key carries the new status
    assert all(agent.model.tried(agent.state, a) == 0 for a in ACTIONS)   # a brand-new state, N = 0


def test_plain_state_does_not_change_away_from_the_door():
    # Contrast: in plain ADP the start state is the same key before and after A closes,
    # so its old counts are kept (the count-mixing problem).
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1)
    for _ in range(10):
        run_episode(env, agent)
    env.set_door("A", False)
    agent.reset(env.reset())
    assert agent.state == ((7, 1), ())
    assert sum(agent.model.tried(agent.state, a) for a in ACTIONS) > 0


def test_goal_is_learned_from_at_goal_only():
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1)
    assert agent.goals == []                                  # knows nothing about the map
    run_episode(env, agent)
    assert agent.goals == [((7, 13), ())]


def test_agent_rejects_bad_vi_every():
    with pytest.raises(ValueError):
        ADPAgent(n_e=1, vi_every=0)


# ---------- replanning triggers, log(), reproducibility ----------

COUNT_KEYS = ["vi_runs", "vi_runs_triggered", "vi_capped", "total_sweeps", "model_states",
              "goal_states", "pairs_tried", "pairs_under_n_e", "n_sa_min", "n_sa_mean", "n_sa_max"]
TIME_KEYS = ["decision_time", "vi_time_step", "total_step_time"]


def test_wall_bumps_do_not_trigger_a_replan():
    # A first bump (N = 0) is exploration; a repeated bump is the outcome already in the model.
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, vi_every=10_000)
    drive(env, agent, ["left", "left", "up", "up"])      # (7, 0) is a wall; then a normal move
    assert agent.log()["vi_runs_triggered"] == 0


def fake_step(prev, action, new, cost, blocked=None):
    """A hand-made Transition with no doors in view (plain-ADP keys stay (cell, ()))."""
    obs = Observation(cell=new, adjacent_doors={}, at_goal=False)
    return Transition(prev_cell=prev, action=action, new_cell=new, cost=cost, blocked=blocked,
                      slipped=False, observation=obs, done=False)


def test_surprising_outcome_triggers_a_replan():
    agent = ADPAgent(n_e=1, vi_every=10_000)
    start = Observation(cell=(1, 1), adjacent_doors={}, at_goal=False)
    agent.reset(start)
    agent.observe(fake_step((1, 1), "right", (1, 2), 1.0))          # learned: right -> (1, 2)
    assert agent.log()["vi_runs_triggered"] == 0                    # first try: not a surprise
    agent.reset(start)
    agent.observe(fake_step((1, 1), "right", (1, 2), 1.0))          # same outcome again
    assert agent.log()["vi_runs_triggered"] == 0
    agent.reset(start)
    agent.observe(fake_step((1, 1), "right", (1, 1), 2.0, "door"))  # now blocked: never seen before
    assert agent.log()["vi_runs_triggered"] == 1


def test_door_change_triggers_a_replan():
    # vi_every is huge, so every run counted here is a trigger, not the schedule.
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, vi_every=10_000)
    drive(env, agent, ["right"] * 5)                     # sees A open: first sighting, no change
    assert agent.log()["vi_runs_triggered"] == 0
    env.set_door("A", False)
    drive(env, agent, ["right"] * 5)                     # sees A closed: differs from memory
    assert agent.log()["vi_runs_triggered"] == 1


def test_log_has_counts_and_aligned_per_step_times():
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1)
    run_episode(env, agent)
    log = agent.log()
    assert set(log) == set(COUNT_KEYS) | set(TIME_KEYS)
    assert all(isinstance(log[k], (int, float)) for k in COUNT_KEYS)
    steps = len(log["decision_time"])
    assert steps > 0 and all(isinstance(log[k], np.ndarray) and len(log[k]) == steps for k in TIME_KEYS)
    # Fairness: total step time includes planning done in observe(), not just act().
    assert np.allclose(log["total_step_time"], log["decision_time"] + log["vi_time_step"])
    assert np.count_nonzero(log["vi_time_step"]) == log["vi_runs"]   # one entry per VI run
    assert log["pairs_tried"] > 0 and log["goal_states"] == 1


def counts_and_costs(map_name, door_memory, episodes, decay=None):
    env, agent = GridWorld(map_name, seed=7), ADPAgent(n_e=1, door_memory=door_memory, decay=decay)
    costs = [run_episode(env, agent) for _ in range(episodes)]
    log = agent.log()
    return costs, {k: log[k] for k in COUNT_KEYS}      # times are wall-clock: excluded


@pytest.mark.parametrize("door_memory", [False, True])
def test_same_seed_same_parameters_same_run(door_memory):
    assert counts_and_costs("map2_offices", door_memory, 10) == counts_and_costs("map2_offices", door_memory, 10)


def test_reproducible_across_processes_with_different_string_hashing():
    # Within one process string hashes never change, so the test above cannot catch set-order
    # bugs. Here two fresh Python processes use different hash seeds and must still agree.
    code = ("from tests.test_adp_agent import counts_and_costs; "
            "print(counts_and_costs('map1_corridors', True, 6))")
    root = Path(__file__).resolve().parents[1]
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                                capture_output=True, text=True, check=True)
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1] and outputs[0].strip()


# ---------- recency-weighted ADP (decay) ----------

def test_decay_none_is_plain_adp():
    # Same seed, same episodes: ADPAgent(decay=None) must give exactly plain ADP's costs and counts.
    assert counts_and_costs("map2_offices", False, 10, decay=None) == counts_and_costs("map2_offices", False, 10)


def test_names_of_the_three_versions():
    assert ADPAgent(n_e=1).name == "adp_plain"
    assert ADPAgent(n_e=1, door_memory=True).name == "adp_door_memory"
    assert ADPAgent(n_e=1, decay=0.95).name == "adp_recency"


@pytest.mark.parametrize("kwargs", [
    {"n_e": 1, "decay": 0.95, "door_memory": True},   # not a fourth, mixed version
    {"n_e": 2, "decay": 0.5},                          # 1/(1 - 0.5) = 2: N never reaches N_e
    {"n_e": 20, "decay": 0.95},                        # 1/(1 - 0.95) = 20
    {"n_e": 1, "decay": 1.0},                          # decay must be in (0, 1)
])
def test_bad_recency_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        ADPAgent(**kwargs)


def test_decayed_count_below_n_e_keeps_the_action_optimistic():
    # lambda = 0.6, N_e = 2. N after k tries = (1 - 0.6^k) / 0.4: 1, 1.6, 1.96, 2.176.
    # Plain ADP trusts its model after 2 tries; recency ADP is still optimistic (f = c+ = 0)
    # after 2 and 3 tries, because the decayed count is below N_e, and trusts it after 4.
    start = Observation(cell=(1, 1), adjacent_doors={}, at_goal=False)
    s = ((1, 1), ())
    # Value used for (s, right) after tries 1..4: c+ = 0 while N < N_e, else the model's
    # Q(s, right) = 1 + U((1, 2)) = 1 (U is still empty: no replan with vi_every = 10_000).
    # pairs_under_n_e in log() must agree: 1 while (s, right) is under N_e, else 0.
    f = exploration_function(2)
    expected = {"plain":   ([0.0, 1.0, 1.0, 1.0], [1, 0, 0, 0]),
                "recency": ([0.0, 0.0, 0.0, 1.0], [1, 1, 1, 0])}
    for version, decay in (("plain", None), ("recency", 0.6)):
        agent = ADPAgent(n_e=2, decay=decay, vi_every=10_000)
        values, under = [], []
        for _ in range(4):
            agent.reset(start)
            agent.observe(fake_step((1, 1), "right", (1, 2), 1.0))
            _, v = best_action(agent.model, agent.U, s, ["right"], exploration=f)
            values.append(v)
            under.append(agent.log()["pairs_under_n_e"])
        assert values == pytest.approx(expected[version][0]), version
        assert under == expected[version][1], version
    assert agent.model.tried(s, "right") == pytest.approx(2.176)   # recency agent after 4 tries


def test_recency_reaches_optimal_cost_on_map1():
    m = load_map("map1_corridors")
    optimal = shortest_route_cost(m.grid, m.start, m.goal)    # 12
    env, agent = GridWorld("map1_corridors"), ADPAgent(n_e=1, decay=0.95)
    costs = [run_episode(env, agent) for _ in range(30)]
    assert costs[-5:] == [optimal] * 5


def test_recency_reproducible_across_processes():
    code = ("from tests.test_adp_agent import counts_and_costs; "
            "print(counts_and_costs('map1_corridors', False, 6, 0.95))")
    root = Path(__file__).resolve().parents[1]
    outputs = []
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                                capture_output=True, text=True, check=True)
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1] and outputs[0].strip()
