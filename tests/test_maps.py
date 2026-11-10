"""Tests for the map files, loader, validator and map checker (sim/maps/)."""

import pytest

from sim.maps.check_maps import count_shortest_routes, door_combination_costs, initial_route_count
from sim.maps.loader import WALL, MapError, load_map, read_map_file, validate_map


# ---------- map1_corridors loads as designed ----------

def test_map1_loads():
    m = load_map("map1_corridors")
    assert m.size == (15, 15)
    assert len(m.grid) == 15
    assert m.start == (7, 1)
    assert m.goal == (7, 13)
    assert {d: door.cell for d, door in m.doors.items()} == {"A": (7, 7), "B": (10, 7), "C": (4, 7)}
    assert all(door.initially_open for door in m.doors.values())


@pytest.mark.parametrize("closed, expected", [
    (set(), 12),               # straight along the middle corridor
    ({"A"}, 18),               # detour through C or B
    ({"A", "B", "C"}, 24),     # all the way round the outer corridor
])
def test_map1_route_costs(closed, expected):
    costs = door_combination_costs(load_map("map1_corridors"))
    assert costs[frozenset(closed)] == expected


def test_checker_covers_every_combination():
    costs = door_combination_costs(load_map("map1_corridors"))
    assert len(costs) == 2 ** 3
    assert all(cost is not None for cost in costs.values())


def test_route_count_on_map1():
    m = load_map("map1_corridors")
    assert count_shortest_routes(m.grid, m.start, m.goal) == 1                      # straight through A
    assert count_shortest_routes(m.grid, m.start, m.goal, {m.doors["A"].cell}) == 2  # via C or via B: a tie


def test_route_count_unreachable_is_zero():
    m = load_map("map1_corridors")
    walled_in = {(6, 1), (8, 1), (7, 2)}  # every neighbour of S
    assert count_shortest_routes(m.grid, m.start, m.goal, walled_in) == 0


# ---------- map2_offices and map3_deadends ----------

# Exact checker tables, keyed by the set of CLOSED doors. B starts closed in both maps.
EXPECTED_COSTS = {
    "map2_offices": {
        frozenset(): 6,
        frozenset({"B"}): 18,          # initial state
        frozenset({"A"}): 6,
        frozenset({"A", "B"}): 36,
    },
    "map3_deadends": {
        frozenset(): 18,
        frozenset({"B"}): 22,          # initial state
        frozenset({"A"}): 18,
        frozenset({"A", "B"}): 32,
    },
}
NEW_MAPS = sorted(EXPECTED_COSTS)


def test_map2_layout():
    m = load_map("map2_offices")
    assert (m.start, m.goal) == ((4, 10), (10, 10))
    assert m.doors["A"].cell == (10, 12) and m.doors["A"].initially_open
    assert m.doors["B"].cell == (7, 10) and not m.doors["B"].initially_open


def test_map3_layout():
    m = load_map("map3_deadends")
    assert (m.start, m.goal) == ((1, 1), (9, 11))
    assert m.doors["A"].cell == (9, 12) and m.doors["A"].initially_open
    assert m.doors["B"].cell == (7, 11) and not m.doors["B"].initially_open


@pytest.mark.parametrize("name", NEW_MAPS)
def test_exact_costs(name):
    assert door_combination_costs(load_map(name)) == EXPECTED_COSTS[name]


@pytest.mark.parametrize("name", NEW_MAPS)
def test_start_and_goal_on_different_rows_than_map1(name):
    m, m1 = load_map(name), load_map("map1_corridors")
    assert m.start[0] != m.goal[0]
    assert (m.start, m.goal) != (m1.start, m1.goal)


@pytest.mark.parametrize("name", NEW_MAPS)
def test_unique_shortest_route_initially(name):
    assert initial_route_count(load_map(name)) == 1


@pytest.mark.parametrize("name", NEW_MAPS)
def test_blocked_route_door(name):
    # A is on the unique preferred route, so closing it must raise the cost, by at least 30%.
    costs = door_combination_costs(load_map(name))
    preferred = costs[frozenset({"B"})]
    assert costs[frozenset({"A", "B"})] >= 1.3 * preferred


@pytest.mark.parametrize("name", NEW_MAPS)
def test_shortcut_door(name):
    # B starts closed; opening it (A still open) gives a cheaper route than the preferred one.
    costs = door_combination_costs(load_map(name))
    assert costs[frozenset()] < costs[frozenset({"B"})]


@pytest.mark.parametrize("name", NEW_MAPS)
def test_at_most_four_doors(name):
    assert len(load_map(name).doors) <= 4


@pytest.mark.parametrize("cell", [(5, 9), (9, 8)])
def test_map3_dead_ends(cell):
    """Each dead end has one way in, and its end looks closer to G than S does (grid distance)."""
    m = load_map("map3_deadends")
    r, c = cell
    open_neighbours = [(nr, nc) for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                       if m.grid[nr][nc] != WALL]
    assert len(open_neighbours) == 1

    def grid_distance(x):
        return abs(x[0] - m.goal[0]) + abs(x[1] - m.goal[1])
    assert grid_distance(cell) < grid_distance(m.start)


# ---------- the validator rejects broken maps ----------

@pytest.fixture
def raw():
    """A fresh copy of map1's JSON for each test to break."""
    return read_map_file("map1_corridors")


def set_cell(data, r, c, ch):
    row = data["grid"][r]
    data["grid"][r] = row[:c] + ch + row[c + 1:]


def test_valid_map_passes(raw):
    validate_map(raw)  # must not raise


def test_wrong_size(raw):
    raw["grid"].pop()
    with pytest.raises(MapError, match="14 rows"):
        validate_map(raw)


def test_two_starts(raw):
    set_cell(raw, 13, 1, "S")
    with pytest.raises(MapError, match="exactly one S"):
        validate_map(raw)


def test_missing_goal(raw):
    set_cell(raw, 7, 13, ".")
    with pytest.raises(MapError, match="exactly one G"):
        validate_map(raw)


def test_door_on_wall(raw):
    raw["doors"]["A"]["cell"] = [0, 0]
    with pytest.raises(MapError, match="door A at"):
        validate_map(raw)


def test_door_letter_missing_from_grid(raw):
    set_cell(raw, 7, 7, ".")  # door A is declared at (7, 7) but not drawn there
    with pytest.raises(MapError, match="letter A must appear exactly once"):
        validate_map(raw)


def test_door_letter_at_wrong_cell(raw):
    raw["doors"]["A"]["cell"] = [7, 5]  # floor cell, but the grid draws A at (7, 7)
    with pytest.raises(MapError, match=r"door A at \(7, 5\) is on '\.'"):
        validate_map(raw)


def test_unknown_character_in_grid(raw):
    set_cell(raw, 1, 1, "x")
    with pytest.raises(MapError, match=r"unknown character 'x' at \(1, 1\)"):
        validate_map(raw)


def test_too_many_doors(raw):
    set_cell(raw, 1, 5, "D")
    set_cell(raw, 13, 5, "E")
    raw["doors"]["D"] = {"cell": [1, 5], "initially_open": True}
    raw["doors"]["E"] = {"cell": [13, 5], "initially_open": True}
    with pytest.raises(MapError, match="at most 4"):
        validate_map(raw)


def test_goal_unreachable_with_all_doors_closed(raw):
    # Wall off the outer corridors; with A, B, C closed nothing connects S to G.
    set_cell(raw, 1, 5, "#")
    set_cell(raw, 13, 5, "#")
    with pytest.raises(MapError, match="not reachable"):
        validate_map(raw)
