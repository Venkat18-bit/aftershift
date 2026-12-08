"""Tests for the A* search and the A* oracle in agents/astar.py (Member 1, step 1).
The oracle interface itself is also tested by tests/test_oracle.py, which now runs against A*."""

from itertools import product

import pytest

from agents.astar import (astar, cost_to_go_all, manhattan, neighbours, oracle_cost,
                          oracle_cost_to_go)
from sim.maps.loader import WALL, load_map, shortest_route_cost

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")


def door_combinations(m):
    """Every open/closed combination of the map's doors (2^doors, at most 16)."""
    ids = sorted(m.doors)
    for states in product((True, False), repeat=len(ids)):
        yield dict(zip(ids, states))


def closed(m, doors):
    return frozenset(m.doors[d].cell for d, is_open in doors.items() if not is_open)


def free_cells(m, blocked):
    return [(r, c) for r, row in enumerate(m.grid) for c, ch in enumerate(row)
            if ch != WALL and (r, c) not in blocked]


TINY = (
    "#####",
    "#S..#",
    "#.#.#",
    "#..G#",
    "#####",
)


def test_manhattan():
    assert manhattan((1, 1), (3, 4)) == 5
    assert manhattan((3, 4), (1, 1)) == 5
    assert manhattan((2, 2), (2, 2)) == 0


def test_neighbours_follow_action_order_and_skip_walls_and_blocked():
    # (2, 1) on TINY: up (1,1) free, down (3,1) free, left (2,0) wall, right (2,2) wall
    assert neighbours(TINY, (2, 1)) == [("up", (1, 1)), ("down", (3, 1))]
    assert neighbours(TINY, (2, 1), blocked=frozenset({(1, 1)})) == [("down", (3, 1))]


def test_tiny_grid_path_is_optimal_and_valid():
    path, cost, expansions = astar(TINY, (1, 1), (3, 3))
    assert cost == 4
    assert path[0] == (1, 1) and path[-1] == (3, 3) and len(path) == 5
    assert expansions >= 1


def test_start_equals_goal():
    path, cost, expansions = astar(TINY, (1, 1), (1, 1))
    assert path == [(1, 1)] and cost == 0 and expansions == 0


def test_unreachable_goal_returns_none():
    # Block both ways out of S.
    blocked = frozenset({(1, 2), (2, 1)})
    path, cost, _ = astar(TINY, (1, 1), (3, 3), blocked)
    assert path is None and cost is None
    # A start or goal on a wall or a blocked cell is unreachable too.
    assert astar(TINY, (0, 0), (3, 3))[0] is None
    assert astar(TINY, (1, 1), (3, 3), frozenset({(3, 3)}))[0] is None


@pytest.mark.parametrize("map_name", MAPS)
def test_astar_matches_bfs_from_every_cell_for_every_door_combination(map_name):
    """A* is optimal: from every free cell, under all 2^doors door states, its cost equals the
    fewest moves found by breadth-first search (the map checker in sim/maps/loader.py)."""
    m = load_map(map_name)
    for doors in door_combinations(m):
        blocked = closed(m, doors)
        for cell in free_cells(m, blocked):
            _, cost, _ = astar(m.grid, cell, m.goal, blocked)
            assert cost == shortest_route_cost(m.grid, cell, m.goal, blocked), (doors, cell)


@pytest.mark.parametrize("map_name", MAPS)
def test_astar_paths_are_valid_routes(map_name):
    """Each step moves to a 4-neighbour, never enters a wall or closed door, and ends at G."""
    m = load_map(map_name)
    for doors in door_combinations(m):
        blocked = closed(m, doors)
        path, cost, _ = astar(m.grid, m.start, m.goal, blocked)
        assert path[0] == m.start and path[-1] == m.goal
        assert len(path) - 1 == cost
        for a, b in zip(path, path[1:]):
            assert manhattan(a, b) == 1
            assert m.grid[b[0]][b[1]] != WALL and b not in blocked


@pytest.mark.parametrize("map_name", MAPS)
def test_manhattan_heuristic_never_expands_more_than_no_heuristic(map_name):
    """The heuristic is what makes A* better than uniform-cost search: with the admissible,
    consistent Manhattan h it expands no more cells than with h = 0, for the same optimal cost."""
    m = load_map(map_name)
    for doors in door_combinations(m):
        blocked = closed(m, doors)
        _, c_h, e_h = astar(m.grid, m.start, m.goal, blocked)
        _, c_0, e_0 = astar(m.grid, m.start, m.goal, blocked, h=lambda cell: 0)
        assert c_h == c_0
        assert e_h <= e_0


def test_cost_is_moves_times_c():
    m = load_map("map2_offices")
    blocked = closed(m, {"A": False, "B": False})
    assert astar(m.grid, m.start, m.goal, blocked, cost=2.0)[1] == 72
    assert astar(m.grid, m.start, m.goal, blocked, cost=0.5)[1] == 18


@pytest.mark.parametrize("map_name", MAPS)
def test_backward_search_matches_astar_from_every_cell(map_name):
    """The one backward uniform-cost search gives the same cost-to-go as one A* per cell."""
    m = load_map(map_name)
    for doors in door_combinations(m):
        blocked = closed(m, doors)
        table = cost_to_go_all(m.grid, m.goal, blocked)
        for cell in free_cells(m, blocked):
            assert table.get(cell) == astar(m.grid, cell, m.goal, blocked)[1]


def test_searches_are_reproducible():
    m = load_map("map1_corridors")
    assert astar(m.grid, m.start, m.goal) == astar(m.grid, m.start, m.goal)
    assert list(cost_to_go_all(m.grid, m.goal)) == list(cost_to_go_all(m.grid, m.goal))


def test_experiments_oracle_is_the_astar_oracle():
    """experiments/oracle.py now re-exports these functions (no stand-in left)."""
    import experiments.oracle as oracle
    assert oracle.oracle_cost is oracle_cost
    assert oracle.oracle_cost_to_go is oracle_cost_to_go
