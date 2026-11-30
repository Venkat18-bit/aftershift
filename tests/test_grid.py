"""Tests for the simulator core (sim/grid.py)."""

import pytest

import sim.grid
from sim.grid import GridWorld
from sim.maps.loader import map_from_data

# ---------- helpers ----------

# A tiny test-only map in which cell (1, 1) touches TWO doors: B at (1, 2) to its right
# and A at (2, 1) below it. (None of our real maps has a cell next to two doors.)
# Doors are declared B first, then A,
# so a sorted result proves sorting and not just file (insertion) order.
#   #####
#   #.B.#
#   #A#.#
#   #S.G#
TWO_DOOR_MAP = {
    "name": "two_doors_test",
    "size": [4, 5],
    "grid": ["#####", "#.B.#", "#A#.#", "#S.G#"],
    "doors": {
        "B": {"cell": [1, 2], "initially_open": True},
        "A": {"cell": [2, 1], "initially_open": False},
    },
}


def two_door_world(monkeypatch):
    """GridWorld on TWO_DOOR_MAP: replaces load_map inside sim.grid for this test only."""
    monkeypatch.setattr(sim.grid, "load_map", lambda name: map_from_data(TWO_DOOR_MAP))
    return GridWorld("two_doors_test")


# ---------- Step 2: construction and basics ----------

def test_defaults_and_read_only_attributes():
    env = GridWorld("map1_corridors")
    assert env.start == (7, 1) and env.goal == (7, 13)
    assert env.map_data.name == "map1_corridors"
    assert env.steps == 0
    assert env.max_steps == 4 * 15 * 15
    assert env.door_states() == {"A": True, "B": True, "C": True}
    with pytest.raises(AttributeError):
        env.start = (0, 0)


def test_reset_returns_observation_at_start():
    obs = GridWorld("map1_corridors").reset()
    assert obs.cell == (7, 1) and obs.at_goal is False


def test_invalid_action_raises():
    with pytest.raises(ValueError):
        GridWorld("map1_corridors").step("jump")


# ---------- Step 2: canonical, independent adjacent_doors ----------

def test_adjacent_doors_sorted_by_door_id(monkeypatch):
    env = two_door_world(monkeypatch)
    env.set_door("A", True)           # open A so the robot can walk through it
    env.reset()
    env.step("up")                    # S (3,1) -> A (2,1)
    obs = env.step("up").observation  # A (2,1) -> (1,1), next to A and B
    assert obs.cell == (1, 1)
    assert list(obs.adjacent_doors) == ["A", "B"]   # sorted, although the file says B, A
    assert list(env.door_states()) == ["A", "B"]


def test_adjacent_doors_is_a_fresh_dict(monkeypatch):
    env = two_door_world(monkeypatch)
    env.set_door("A", True)
    env.reset()
    env.step("up")
    obs = env.step("up").observation
    obs.adjacent_doors["B"] = False          # an agent scribbling on its percept ...
    obs.adjacent_doors["Z"] = True
    assert env.door_states() == {"A": True, "B": True}   # ... does not touch the simulator
    again = env.step("down").observation                  # back onto door A
    assert again.adjacent_doors is not obs.adjacent_doors
    assert again.adjacent_doors == {"A": True}


# ---------- Step 3: behaviour on map1_corridors ----------
# map1: S = (7, 1), G = (7, 13), doors A = (7, 7), B = (10, 7), C = (4, 7), all open at first.
# The middle corridor (row 7) runs straight from S through A to G: 12 moves right.

def walk(env, actions):
    """Take each action in turn; return the list of Transitions."""
    return [env.step(a) for a in actions]


def test_straight_route_reaches_goal():
    env = GridWorld("map1_corridors")
    env.reset()
    trs = walk(env, ["right"] * 12)
    assert trs[-1].new_cell == env.goal == (7, 13)
    assert trs[-1].done and trs[-1].observation.at_goal
    assert not any(t.done for t in trs[:-1])        # not done before the goal
    assert env.steps == 12
    assert sum(t.cost for t in trs) == 12
    assert all(t.blocked is None and not t.slipped for t in trs)


def test_move_into_wall():
    env = GridWorld("map1_corridors", cost=1.5, penalty=3.0)
    env.reset()
    tr = env.step("left")                           # (7, 0) is the outer wall
    assert tr.prev_cell == tr.new_cell == (7, 1)
    assert tr.blocked == "wall"
    assert tr.cost == 1.5 + 3.0
    assert not tr.done


def test_closed_door_blocks_then_reopened_door_lets_through():
    env = GridWorld("map1_corridors")
    env.set_door("A", False)
    env.reset()
    walk(env, ["right"] * 5)                        # S (7,1) -> (7,6), one cell before A
    tr = env.step("right")
    assert tr.new_cell == (7, 6) and tr.blocked == "door" and tr.cost == 2.0
    env.set_door("A", True)
    tr = env.step("right")
    assert tr.new_cell == (7, 7) and tr.blocked is None and tr.cost == 1.0


def test_doors_observed_only_when_adjacent():
    env = GridWorld("map1_corridors")
    assert env.reset().adjacent_doors == {}         # at S no door is in view
    obs = walk(env, ["right"] * 5)[-1].observation  # at (7, 6), next to A
    assert obs.adjacent_doors == {"A": True}        # B and C are far away: not visible
    on_door = env.step("right").observation         # standing on A itself
    assert on_door.adjacent_doors == {"A": True}

    env.set_door("A", False)                        # same spot, door closed
    env.reset()
    obs = walk(env, ["right"] * 5)[-1].observation
    assert obs.adjacent_doors == {"A": False}


def test_slips_go_sideways_only():
    # slip_prob = 1: every move slips, so "right" from S must go up or down, never right.
    for seed in range(20):
        env = GridWorld("map1_corridors", slip_prob=1.0, seed=seed)
        env.reset()
        tr = env.step("right")
        assert tr.slipped and tr.action == "right"
        assert tr.new_cell in ((6, 1), (8, 1))      # up or down from (7, 1): both are floor
    sides = {GridWorld("map1_corridors", slip_prob=1.0, seed=s).step("right").new_cell
             for s in range(20)}
    assert sides == {(6, 1), (8, 1)}                # both sideways directions do happen


# 40 moves that wander near S and never reach G, used for the reproducibility tests.
WANDER = ["up", "down", "right", "left"] * 10


def run(slip_prob, seed):
    env = GridWorld("map1_corridors", slip_prob=slip_prob, seed=seed)
    env.reset()
    return walk(env, WANDER)


def test_no_slips_is_deterministic():
    a, b = run(0.0, seed=1), run(0.0, seed=2)       # different seeds must not matter at p = 0
    assert a == b
    assert not any(t.slipped for t in a)


def test_same_seed_same_transitions_different_seed_different():
    a, b = run(0.1, seed=7), run(0.1, seed=7)
    assert a == b                                   # exactly reproducible
    assert any(t.slipped for t in a)                # and slips really happened
    assert run(0.1, seed=8) != a                    # another seed gives another run


def test_episode_stops_at_max_steps():
    env = GridWorld("map1_corridors", max_steps=3)
    env.reset()
    trs = walk(env, ["left"] * 3)                   # bump the wall three times
    assert [t.done for t in trs] == [False, False, True]
    assert not trs[-1].observation.at_goal          # a failure, not a success
    with pytest.raises(RuntimeError):
        env.step("left")


def test_max_steps_must_be_positive():
    with pytest.raises(ValueError):
        GridWorld("map1_corridors", max_steps=0)


def test_reset_returns_to_start_and_keeps_doors():
    env = GridWorld("map1_corridors", max_steps=3)
    env.set_door("A", False)
    env.reset()
    walk(env, ["right"] * 3)                        # episode ends at max_steps
    obs = env.reset()
    assert obs.cell == env.start and env.steps == 0
    assert env.door_states() == {"A": False, "B": True, "C": True}
    assert env.step("right").blocked is None        # stepping works again after reset


def test_set_door_unknown_id_raises():
    env = GridWorld("map1_corridors")
    with pytest.raises(KeyError):
        env.set_door("Z", True)
