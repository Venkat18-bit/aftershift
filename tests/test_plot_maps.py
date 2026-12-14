"""Tests for analysis/plot_maps.py: the map figure draws exactly what the map files say."""

from analysis.plot_maps import CORE_MAPS, draw_maps, map_marks
from sim.maps.loader import load_map, read_map_file


def test_marks_come_from_the_map_files():
    for name in CORE_MAPS:
        raw = read_map_file(name)
        marks = map_marks(load_map(name))
        # S and G where the grid has them.
        r, c = marks["S"]
        assert raw["grid"][r][c] == "S"
        r, c = marks["G"]
        assert raw["grid"][r][c] == "G"
        # Every wall character, and nothing else, is a wall.
        walls = {(r, c) for r, row in enumerate(raw["grid"]) for c, ch in enumerate(row)
                 if ch == "#"}
        assert marks["walls"] == walls
        # Doors: same letters, cells and open/closed states as the file.
        assert set(marks["doors"]) == set(raw["doors"])
        for letter, info in raw["doors"].items():
            cell, is_open = marks["doors"][letter]
            assert cell == tuple(info["cell"])
            assert is_open == info["initially_open"]


def test_known_door_states():
    # Map 1: all three doors open in the file; maps 2 and 3: A open, B (the shortcut) closed.
    assert {d: o for d, (_, o) in map_marks(load_map("map1_corridors"))["doors"].items()} == \
        {"A": True, "B": True, "C": True}
    for name in ("map2_offices", "map3_deadends"):
        states = {d: o for d, (_, o) in map_marks(load_map(name))["doors"].items()}
        assert states == {"A": True, "B": False}


def test_figure_is_written(tmp_path):
    out = draw_maps(tmp_path / "sub" / "maps.png")
    assert out.exists()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
