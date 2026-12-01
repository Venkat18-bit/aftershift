"""Tests for analysis/plots.py: the numbers behind each figure, and that each figure is written."""

from pathlib import Path

import numpy as np
import pytest

from analysis.load import WINDOW_AFTER, WINDOW_BEFORE, RunRecord
from analysis.plots import (agent_styles, bar_data, change_window_data, fig1_change_window,
                            fig2_relative_excess, fig3_first_episode_cost)

AGENTS = ["adp_plain", "adp_door_memory"]
N = WINDOW_BEFORE + WINDOW_AFTER


def rec(label, seed, scenario="map2_offices_blocked_route", test="blocked_route", cost=None,
        rel=1.0, first=50.0, first_ok=True, p2_success=1.0, sig=None):
    costs = np.full(N, 18.0) if cost is None else np.asarray(cost, dtype=float)
    oracle = np.r_[np.full(WINDOW_BEFORE, 18.0), np.full(WINDOW_AFTER, 36.0)]
    success = np.ones(N)
    if not first_ok:
        success[WINDOW_BEFORE] = 0.0
    summary = {"first_phase2_episode.cost": first, "first_phase2_episode.excess_cost": first - 36.0,
               "first_phase2_episode.success": first_ok, "phase2.success_rate": p2_success}
    return RunRecord(label=label, agent=label, map=scenario.rsplit("_", 2)[0], test=test,
                     scenario=scenario, seed=seed, tau=200 + seed, run_dir=Path("x"),
                     summary=summary, rel_excess=rel, window_costs=costs, window_oracle=oracle,
                     signature=sig or f"{label}-{seed}", detailed=True, window_success=success)


def test_agent_styles_fixed_order_and_cap():
    s = agent_styles(AGENTS)
    assert s["adp_plain"][0] == "#257de0" and s["adp_door_memory"][0] == "#f47230"
    assert s["adp_plain"][2] == "plain ADP"
    with pytest.raises(ValueError):
        agent_styles([f"a{i}" for i in range(9)])


def test_change_window_data_mean_and_timeouts():
    # seed 0 costs 10 everywhere, seed 1 costs 30: mean 20 at every point; seed 1 times out at 0
    runs = [rec("adp_plain", 0, cost=np.full(N, 10.0)),
            rec("adp_plain", 1, cost=np.full(N, 30.0), first_ok=False)]
    rows = change_window_data(runs, ["adp_plain"], ["map2_offices_blocked_route"])
    assert len(rows) == N
    assert rows[0]["episode_from_change"] == -WINDOW_BEFORE and rows[-1]["episode_from_change"] == 29
    at_change = rows[WINDOW_BEFORE]
    assert at_change["mean"] == 20.0 and at_change["n_timed_out"] == 1
    assert at_change["oracle"] == 36.0 and rows[WINDOW_BEFORE - 1]["oracle"] == 18.0
    assert rows[0]["n_timed_out"] == 0


def test_change_window_data_refuses_differing_oracle():
    a, b = rec("adp_plain", 0), rec("adp_plain", 1)
    b.window_oracle = b.window_oracle + 1
    with pytest.raises(ValueError):
        change_window_data([a, b], ["adp_plain"], ["map2_offices_blocked_route"])


def test_bar_data_lower_bound_count_and_distinct():
    runs = [rec("adp_plain", 0, rel=1.0, p2_success=0.95, sig="s"),
            rec("adp_plain", 1, rel=3.0, sig="s")]
    (row,) = bar_data(runs, ["adp_plain"], ["map2_offices_blocked_route"],
                      value=lambda r: r.rel_excess,
                      lower_bound=lambda r: r.summary["phase2.success_rate"] < 1)
    assert row["mean"] == 2.0 and row["n_lower_bound"] == 1
    assert row["n_distinct"] == 1 and row["note"].startswith("CI not informative")


def make_runs():
    runs = []
    for scen, test in (("map2_offices_blocked_route", "blocked_route"),
                       ("map2_offices_new_shortcut", "new_shortcut")):
        for label in AGENTS:
            for seed in range(3):
                costs = np.r_[np.full(WINDOW_BEFORE, 18.0), [900.0], np.full(WINDOW_AFTER - 1, 36.0)]
                runs.append(rec(label, seed, scenario=scen, test=test, cost=costs,
                                first_ok=label != "adp_plain", rel=0.5 + seed))
    return runs


def test_figures_are_written(tmp_path):
    runs = make_runs()
    scenarios = ["map2_offices_blocked_route", "map2_offices_new_shortcut"]
    written = (fig1_change_window(runs, AGENTS, scenarios, tmp_path)
               + fig2_relative_excess(runs, AGENTS, scenarios, tmp_path)
               + fig3_first_episode_cost(runs, AGENTS, scenarios, tmp_path))
    names = sorted(p.name for p in written)
    assert names == sorted(["fig1_change_window.csv", "fig1_change_window_main.png",
                            "fig1_change_window_all.png", "fig2_relative_excess.csv",
                            "fig2_relative_excess.png", "fig3_first_episode_cost.csv",
                            "fig3_first_episode_cost.png"])
    for p in written:
        assert p.exists() and p.stat().st_size > 0
    assert "oracle_after_change" in (tmp_path / "fig3_first_episode_cost.csv").read_text()
