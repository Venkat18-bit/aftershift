"""Tests for the map files, loader, validator and map checker (sim/maps/)."""

import pytest

from sim.maps.check_maps import door_combination_costs
from sim.maps.loader import MapError, load_map, read_map_file, validate_map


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
