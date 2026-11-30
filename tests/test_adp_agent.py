"""Tests for ADP on the real GridWorld maps (agents/adp.py). No slips."""

import pytest

from agents.adp import ADPAgent, TransitionModel, value_iteration
from agents.base import ACTIONS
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
