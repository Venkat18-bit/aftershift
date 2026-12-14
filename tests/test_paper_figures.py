"""Tests for analysis/paper_figures.py: the blocked-route-only figure 2 is drawn from the saved CSV."""

import csv
from pathlib import Path

from analysis.paper_figures import fig2_blocked_only, read_bar_rows

HEADER = ["scenario", "map", "test", "agent", "n", "n_distinct", "mean", "ci_lo", "ci_hi", "std",
          "min", "max", "n_lower_bound", "note"]


def _write_csv(folder):
    rows = []
    for m in ("map1_corridors", "map2_offices"):
        for test, value in (("blocked_route", 0.3), ("new_shortcut", 0.5)):
            for agent, lb in (("adp_plain", 10), ("qlearning_plain", 0)):
                rows.append([f"{m}_{test}", m, test, agent, 10, 2, value, value - 0.01,
                             value + 0.01, 0.01, value, value, lb, ""])
    path = Path(folder) / "fig2_relative_excess.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    return path


def test_rows_are_read_as_numbers(tmp_path):
    rows = read_bar_rows(_write_csv(tmp_path))
    assert len(rows) == 8
    assert rows[0]["mean"] == 0.3 and rows[0]["ci_lo"] == 0.29
    assert rows[0]["n_lower_bound"] == 10 and rows[1]["n_lower_bound"] == 0
    assert isinstance(rows[0]["n_distinct"], int)


def test_figure_is_written(tmp_path):
    _write_csv(tmp_path)
    out = fig2_blocked_only(tmp_path, tmp_path / "out")
    assert out.name == "fig2_relative_excess_blocked.png"
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_real_csv_has_three_blocked_panels_of_twelve_agents():
    path = Path("results") / "core_eval" / "analysis" / "fig2_relative_excess.csv"
    rows = [r for r in read_bar_rows(path) if r["test"] == "blocked_route"]
    assert len({r["map"] for r in rows}) == 3
    assert len({r["agent"] for r in rows}) == 12
