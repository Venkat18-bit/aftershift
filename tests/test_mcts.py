"""Tests for MCTS and pure Monte Carlo (agents/mcts.py). No runner needed: the agents get the
map, the Phase-1 doors and the move model directly."""

import numpy as np
import pytest

from agents.base import ACTIONS
from agents.mcts import BeliefMap, rollout
from sim.grid import GridWorld
from sim.maps.loader import WALL, load_map, map_from_data

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")


def file_doors(map_data):
    return {d: map_data.doors[d].initially_open for d in sorted(map_data.doors)}


def make_belief(map_name, doors=None, slip_prob=0.0, cost=1.0, penalty=1.0):
    map_data = load_map(map_name)
    doors = file_doors(map_data) if doors is None else doors
    return BeliefMap(map_data, doors, slip_prob, cost, penalty)


def floor_cells(map_data):
    return [(r, c) for r, row in enumerate(map_data.grid) for c, ch in enumerate(row) if ch != WALL]


# ---------- step 1: BeliefMap, what the agent believes about the doors ----------

def test_belief_starts_from_initial_doors_not_from_the_map_file():
    # map2's file says A open, B closed; we pass the opposite.
    belief = make_belief("map2_offices", doors={"A": False, "B": True})
    assert belief.doors() == {"A": False, "B": True}
    assert belief.next_cell((8, 10), "up") == (7, 10)        # B believed open: can enter
    assert belief.next_cell((10, 11), "right") == (10, 11)   # A believed closed: stays


def test_initial_doors_must_name_exactly_the_doors_of_the_map():
    for doors in ({"A": True}, {"A": True, "B": True, "C": True}):
        with pytest.raises(ValueError, match="initial_doors"):
            make_belief("map2_offices", doors=doors)


@pytest.mark.parametrize("bad", [{"slip_prob": -0.1}, {"slip_prob": 1.1}, {"cost": 0.0}, {"penalty": -1.0}])
def test_bad_move_model_is_rejected(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        make_belief("map2_offices", **bad)


def test_belief_copies_initial_doors():
    doors = {"A": True, "B": False}
    belief = make_belief("map2_offices", doors=doors)
    doors["A"] = False                         # editing the caller's dict ...
    belief.doors()["B"] = True                 # ... or the returned dict changes nothing
    assert belief.doors() == {"A": True, "B": False}


def test_update_reports_and_applies_only_a_real_difference():
    belief = make_belief("map2_offices", doors={"A": True, "B": False})
    assert belief.update({}) is False                         # no door in view
    assert belief.update({"A": True}) is False                # seen, as expected
    assert belief.update({"B": True}) is True                 # surprise
    assert belief.doors() == {"A": True, "B": True}           # A untouched
    assert belief.next_cell((8, 10), "up") == (7, 10)         # moves use the new belief
    assert belief.update({"B": False}) is True                # and it can be closed again
    assert belief.next_cell((8, 10), "up") == (8, 10)


def test_update_rejects_an_unknown_door():
    with pytest.raises(KeyError):
        make_belief("map2_offices").update({"Z": True})


def test_belief_does_not_follow_the_real_building():
    env = GridWorld("map2_offices")
    belief = BeliefMap(env.map_data, env.door_states(), 0.0, 1.0, 1.0)
    env.set_door("B", True)                                   # a real change nobody observed
    assert belief.doors()["B"] is False
    belief.update(env.reset().adjacent_doors)                 # B is not visible from S
    assert belief.doors()["B"] is False


# ---------- step 1: the move model ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("is_open", [True, False])
def test_moves_match_gridworld_for_every_cell_and_action(map_name, is_open):
    env = GridWorld(map_name, cost=2.0, penalty=3.0)
    for d in env.door_states():
        env.set_door(d, is_open)
    belief = BeliefMap(env.map_data, env.door_states(), 0.0, 2.0, 3.0)
    rng = np.random.default_rng(0)
    for cell in floor_cells(env.map_data):
        if cell == env.goal:
            continue                                          # the episode ends there
        legal = []
        for action in ACTIONS:
            env.reset()
            env._cell = cell                                  # put the robot in this cell
            tr = env.step(action)
            assert belief.sample_move(cell, action, rng) == (tr.new_cell, tr.cost)
            if tr.blocked is None:
                legal.append(action)
        assert belief.legal_actions(cell) == tuple(legal)


def test_slip_frequencies_are_p_split_over_the_two_sides():
    # map2 S = (4, 10): up, left and right are all open, so each direction is a different cell.
    belief = make_belief("map2_offices", slip_prob=0.2)
    rng = np.random.default_rng(1)
    n = 20_000
    cells = [belief.sample_move((4, 10), "up", rng)[0] for _ in range(n)]
    freq = {cell: cells.count(cell) / n for cell in set(cells)}
    assert set(freq) == {(3, 10), (4, 9), (4, 11)}            # never backwards
    assert freq[(3, 10)] == pytest.approx(0.8, abs=0.015)     # about 5 standard errors
    assert freq[(4, 9)] == pytest.approx(0.1, abs=0.015)
    assert freq[(4, 11)] == pytest.approx(0.1, abs=0.015)


@pytest.mark.parametrize("action", ACTIONS)
def test_a_certain_slip_goes_to_the_same_sides_as_gridworld(action):
    # slip_prob = 1: both models must reach exactly the same set of cells.
    env = GridWorld("map2_offices", slip_prob=1.0, seed=2)
    belief = BeliefMap(env.map_data, env.door_states(), 1.0, 1.0, 1.0)
    rng = np.random.default_rng(3)
    real = set()
    for _ in range(60):
        env.reset()
        real.add(env.step(action).new_cell)
    assert len(real) == 2
    assert {belief.sample_move(env.start, action, rng)[0] for _ in range(60)} == real


def test_a_slip_into_a_wall_pays_the_penalty():
    # A slip sideways inside a one-cell-wide corridor always bumps.
    belief = make_belief("map2_offices", slip_prob=1.0, cost=1.0, penalty=4.0)
    # (6, 10) is the one-cell gap above door B: walls at (6, 9) and (6, 11).
    assert belief.sample_move((6, 10), "up", np.random.default_rng(0)) == ((6, 10), 5.0)


def test_same_seed_gives_the_same_moves():
    def moves(seed):
        belief, rng = make_belief("map2_offices", slip_prob=0.3), np.random.default_rng(seed)
        return [belief.sample_move((4, 10), "up", rng) for _ in range(50)]
    assert moves(5) == moves(5)
    assert moves(5) != moves(6)


# ---------- step 2: map distance on the belief ----------

# A tiny test-only map with a one-cell pocket (3, 3) that can only be reached through door A.
#   #######
#   #S...G#
#   ###A###
#   ###.###     <- pocket
#   #######
POCKET_MAP = {
    "name": "pocket_test",
    "size": [5, 7],
    "grid": ["#######", "#S...G#", "###A###", "###.###", "#######"],
    "doors": {"A": {"cell": [2, 3], "initially_open": True}},
}


def pocket_belief(a_open):
    return BeliefMap(map_from_data(POCKET_MAP), {"A": a_open}, 0.0, 1.0, 1.0)


def test_distance_is_fewest_moves_on_the_believed_map():
    belief = make_belief("map1_corridors")                    # all doors open
    assert belief.distance(belief.goal) == 0
    assert belief.distance((7, 1)) == 12                      # S, straight through door A
    assert belief.distance((7, 12)) == 1


def test_distance_follows_door_updates():
    belief = make_belief("map1_corridors")
    belief.update({"A": False})                               # robot sees A closed
    assert belief.distance((7, 1)) == 18                      # around via B or C
    assert belief.distance((7, 6)) == 23                      # back to S's column, then around
    belief.update({"A": True})
    assert belief.distance((7, 1)) == 12


def test_cut_off_cell_gets_a_finite_distance_longer_than_any_route():
    # 7 floor cells (S, 3 floor, G, door A, pocket): no real route can be 7 moves or longer.
    assert pocket_belief(True).distance((3, 3)) == 4
    assert pocket_belief(False).distance((3, 3)) == 7


# ---------- step 2: rollout ----------

def test_greedy_rollout_without_slips_follows_a_shortest_route():
    belief, rng = make_belief("map1_corridors"), np.random.default_rng(0)
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) == 12.0
    belief.update({"A": False})
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) == 18.0


def test_rollout_from_the_goal_costs_nothing():
    belief = make_belief("map1_corridors")
    assert rollout(belief, belief.goal, np.random.default_rng(0), epsilon=0.5, max_steps=100) == 0.0


def test_cut_off_rollout_adds_the_cost_of_the_remaining_distance():
    # cost 2 per move. With no steps the whole route is estimated: 12 moves * 2.
    belief = make_belief("map1_corridors", cost=2.0)
    rng = np.random.default_rng(0)
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=0) == 24.0
    # 5 real (imagined) steps cost 10, then 7 moves are left: 10 + 14. A greedy rollout's
    # estimate does not depend on where it is cut off.
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=5) == 24.0


def test_random_moves_make_rollouts_longer_and_varied():
    belief, rng = make_belief("map1_corridors"), np.random.default_rng(0)
    costs = [rollout(belief, (7, 1), rng, epsilon=1.0, max_steps=100) for _ in range(200)]
    assert min(costs) >= 12.0                                  # never better than the optimum
    assert np.mean(costs) > 20.0
    assert len(set(costs)) > 10


def test_slips_never_make_a_rollout_cheaper_than_the_optimum():
    belief, rng = make_belief("map1_corridors", slip_prob=0.3), np.random.default_rng(0)
    costs = [rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) for _ in range(200)]
    assert min(costs) >= 12.0
    assert np.mean(costs) > 12.0


def test_rollout_never_passes_a_door_believed_closed():
    # Start next to closed door A in map1; random moves must never cross it, so G costs >= 23.
    belief = make_belief("map1_corridors", doors={"A": False, "B": True, "C": True})
    rng = np.random.default_rng(0)
    costs = [rollout(belief, (7, 6), rng, epsilon=0.3, max_steps=200) for _ in range(100)]
    assert min(costs) >= 23.0


def test_rollout_is_reproducible_with_the_same_seed():
    def run(seed):
        belief, rng = make_belief("map1_corridors", slip_prob=0.1), np.random.default_rng(seed)
        return [rollout(belief, (7, 1), rng, epsilon=0.3, max_steps=100) for _ in range(20)]
    assert run(4) == run(4)
    assert run(4) != run(5)


def test_random_moves_are_chosen_only_among_legal_actions():
    # A huge bump penalty: one random move into a wall would show up in the cost.
    # 100 moves plus the distance left is far below 1000, so no rollout may bump.
    belief = make_belief("map1_corridors", penalty=1000.0)
    rng = np.random.default_rng(0)
    assert max(rollout(belief, (7, 1), rng, epsilon=1.0, max_steps=100) for _ in range(50)) < 1000.0
