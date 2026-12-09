"""Tests for analysis/plots.py: the numbers behind each figure, and that each figure is written."""

from pathlib import Path

import numpy as np
import pytest

from analysis.load import WINDOW_AFTER, WINDOW_BEFORE, RunRecord
from analysis.plots import (FAMILY_SHADES, agent_styles, bar_data, change_window_data, fig1_change_window,
                            fig2_relative_excess, fig3_first_episode_cost, fig4_recovery,
                            fig5_tradeoff, fig6_latency, fig6_latency_detailed, latency_data,
                            recovery_data, tradeoff_data)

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


def test_agent_styles_family_shades_and_caps():
    s = agent_styles(AGENTS)
    m3 = FAMILY_SHADES["member3"]
    # Shade 0 is the base's (Q-learning) even when it is absent: members start at shade 1.
    assert s["adp_plain"][0] == m3[1] and s["adp_door_memory"][0] == m3[2]
    assert s["adp_plain"][2] == "plain ADP"
    assert agent_styles(AGENTS + ["qlearning_plain"])["adp_plain"][0] == m3[1]
    with pytest.raises(ValueError, match="markers"):
        agent_styles([f"a{i}" for i in range(13)])
    with pytest.raises(ValueError, match="palette has 8"):
        agent_styles([f"a{i}" for i in range(9)])      # 9 agents of no family: no 9th colour
    with pytest.raises(ValueError, match="member3"):
        agent_styles([f"adp_plain_ne{i}" for i in range(4)])   # 4 members, 3 member shades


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


def add_metrics(r, rec_ep=None, rec_st=None, p1=800.0, times=(1e-5, 1e-5, 1e-3)):
    """Fill the summary fields figures 4-6 need."""
    for theta in ("0.05", "0.10", "0.20"):
        r.summary[f"recovery_episodes.{theta}"] = rec_ep
        r.summary[f"recovery_steps.{theta}"] = rec_st
    r.summary["phase2.episodes"] = 100.0
    r.summary["phase1.steps_to_level"] = p1
    r.step_times = np.asarray(times, dtype=float)
    t = r.step_times          # the per-run latency summary a timing run keeps
    r.summary.update({"latency_phase2.n": float(t.size), "latency_phase2.mean": float(t.mean()),
                      "latency_phase2.median": float(np.median(t)),
                      "latency_phase2.p95": float(np.percentile(t, 95)),
                      "latency_phase2.max": float(t.max())})
    return r


def test_recovery_data_counts_not_recovered_and_censoring():
    runs = [add_metrics(rec("adp_plain", 0), rec_ep=2.0, rec_st=100.0),
            add_metrics(rec("adp_plain", 1), rec_ep=4.0, rec_st=300.0),
            add_metrics(rec("adp_plain", 2))]                               # not recovered
    rows = recovery_data(runs, ["adp_plain"], ["map2_offices_blocked_route"], thetas=("0.10",))
    ep, st = rows
    assert (ep["measure"], ep["n_recovered"], ep["n_not_recovered"], ep["mean"]) == \
        ("episodes", 2, 1, 3.0)
    assert ep["censored_above"] == 95               # k + 4 <= 99 -> k <= 95
    assert st["mean"] == 200.0 and st["censored_above"] is None


def test_recovery_data_none_recovered():
    runs = [add_metrics(rec("adp_plain", s)) for s in range(2)]
    ep = recovery_data(runs, ["adp_plain"], ["map2_offices_blocked_route"], thetas=("0.10",))[0]
    assert ep["n_recovered"] == 0 and ep["mean"] is None
    assert ep["note"] == "not recovered in any seed"


def test_tradeoff_data_pooled_and_per_scenario():
    runs = [add_metrics(rec("adp_plain", 0, rel=1.0), p1=600.0),
            add_metrics(rec("adp_plain", 0, scenario="map2_offices_new_shortcut",
                            test="new_shortcut", rel=3.0, p2_success=0.9), p1=1000.0)]
    rows = tradeoff_data(runs, ["adp_plain"],
                         ["map2_offices_blocked_route", "map2_offices_new_shortcut"])
    pooled, s1, s2 = rows
    assert pooled["scope"] == "all" and pooled["n_runs"] == 2
    assert (pooled["ci_units"], pooled["ci_basis"]) == (2, "scenario means")
    assert pooled["phase1_steps_to_level_mean"] == 800.0 and pooled["rel_excess_mean"] == 2.0
    # CI over the two scenario means 600 and 1000: s = 282.84, half = 12.706 * 282.84 / sqrt(2)
    assert pooled["phase1_ci_hi"] - 800.0 == pytest.approx(12.706 * 200.0, rel=1e-9)
    assert pooled["rel_excess_lower_bound"] is True and s1["rel_excess_lower_bound"] is False
    assert (s1["scope"], s2["rel_excess_mean"]) == ("map2_offices_blocked_route", 3.0)


def test_latency_data_pools_seeds():
    runs = [add_metrics(rec("adp_plain", 0), times=[1.0, 2.0]),
            add_metrics(rec("adp_plain", 1), times=[3.0, 4.0])]
    (row,) = latency_data(runs, ["adp_plain"], ["map2_offices_blocked_route"])
    assert row["n_steps"] == 4 and row["mean"] == 2.5 and row["median"] == 2.5
    assert row["max"] == 4.0


def make_runs():
    runs = []
    for scen, test in (("map2_offices_blocked_route", "blocked_route"),
                       ("map2_offices_new_shortcut", "new_shortcut")):
        for label in AGENTS:
            for seed in range(3):
                costs = np.r_[np.full(WINDOW_BEFORE, 18.0), [900.0], np.full(WINDOW_AFTER - 1, 36.0)]
                r = rec(label, seed, scenario=scen, test=test, cost=costs,
                        first_ok=label != "adp_plain", rel=0.5 + seed)
                recovered = test == "blocked_route"
                runs.append(add_metrics(r, rec_ep=3.0 if recovered else None,
                                        rec_st=200.0 if recovered else None))
    return runs


def test_figures_are_written(tmp_path):
    runs = make_runs()
    scenarios = ["map2_offices_blocked_route", "map2_offices_new_shortcut"]
    written = (fig1_change_window(runs, AGENTS, scenarios, tmp_path)
               + fig2_relative_excess(runs, AGENTS, scenarios, tmp_path)
               + fig3_first_episode_cost(runs, AGENTS, scenarios, tmp_path)
               + fig4_recovery(runs, AGENTS, scenarios, tmp_path)
               + fig5_tradeoff(runs, AGENTS, scenarios, tmp_path)
               + fig6_latency_detailed(runs, AGENTS, scenarios, tmp_path)
               + fig6_latency(runs, AGENTS, scenarios, tmp_path))
    names = sorted(p.name for p in written)
    assert names == sorted(["fig1_change_window.csv", "fig1_change_window_main.png",
                            "fig1_change_window_all.png", "fig2_relative_excess.csv",
                            "fig2_relative_excess.png", "fig3_first_episode_cost.csv",
                            "fig3_first_episode_cost.png", "table_recovery.csv",
                            "fig4_recovery.png", "fig5_tradeoff.csv", "fig5_tradeoff.png",
                            "fig6_latency_detailed.csv", "fig6_latency_detailed.png",
                            "fig6_latency.csv", "fig6_latency.png"])
    for p in written:
        assert p.exists() and p.stat().st_size > 0
    assert "oracle_after_change" in (tmp_path / "fig3_first_episode_cost.csv").read_text()
