"""Tests for experiments/oracle.py, which re-exports the A* oracle from agents/astar.py.
Written for the earlier BFS stand-in; they describe the interface and pass unchanged against A*."""

import pytest

from experiments.oracle import oracle_cost, oracle_cost_to_go
from sim.maps.loader import load_map

# (map, door states, optimal cost) from paper/notes/member3_maps_notes.md
TABLE = [
    ("map1_corridors", {"A": True, "B": True, "C": True}, 12),
    ("map1_corridors", {"A": False, "B": True, "C": True}, 18),
    ("map1_corridors", {"A": False, "B": False, "C": False}, 24),
    ("map2_offices", {"A": True, "B": False}, 18),
    ("map2_offices", {"A": False, "B": False}, 36),
    ("map2_offices", {"A": True, "B": True}, 6),
    ("map3_deadends", {"A": True, "B": False}, 22),
    ("map3_deadends", {"A": False, "B": False}, 32),
    ("map3_deadends", {"A": True, "B": True}, 18),
]


@pytest.mark.parametrize("map_name, doors, expected", TABLE)
def test_oracle_cost_matches_map_notes(map_name, doors, expected):
    assert oracle_cost(load_map(map_name), doors) == expected


@pytest.mark.parametrize("map_name, doors, expected", TABLE)
def test_cost_to_go_at_start_equals_oracle_cost_and_goal_is_zero(map_name, doors, expected):
    m = load_map(map_name)
    ctg = oracle_cost_to_go(m, doors)
    assert ctg[m.start] == expected
    assert ctg[m.goal] == 0


def test_cost_scales_with_move_cost():
    m = load_map("map2_offices")
    doors = {"A": False, "B": False}
    assert oracle_cost(m, doors, cost=2.0) == 72
    assert oracle_cost_to_go(m, doors, cost=0.5)[m.start] == 18


def test_cost_to_go_satisfies_bellman_equation():
    """For every cell except G: h*(s) = c + min over neighbours s' of h*(s') -- the shortest-path
    Bellman equation. Checked on every map with all doors open and all doors closed."""
    for name in ("map1_corridors", "map2_offices", "map3_deadends"):
        m = load_map(name)
        for is_open in (True, False):
            ctg = oracle_cost_to_go(m, {d: is_open for d in m.doors})
            for (r, c), h in ctg.items():
                if (r, c) == m.goal:
                    continue
                nbrs = [ctg[n] for n in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if n in ctg]
                assert h == 1 + min(nbrs)


def test_closed_door_cells_and_walls_are_excluded():
    m = load_map("map2_offices")
    ctg = oracle_cost_to_go(m, {"A": False, "B": False})
    assert m.doors["A"].cell not in ctg and m.doors["B"].cell not in ctg
    assert (0, 0) not in ctg                                   # a wall
    assert m.doors["B"].cell in oracle_cost_to_go(m, {"A": False, "B": True})


def test_door_state_order_does_not_matter_and_results_are_cached():
    m = load_map("map1_corridors")
    a = oracle_cost_to_go(m, {"A": False, "B": True, "C": True})
    b = oracle_cost_to_go(m, {"C": True, "B": True, "A": False})
    assert a is b                                              # same cached object
