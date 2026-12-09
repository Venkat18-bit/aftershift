"""Tests for H1 in analysis/hypotheses.py, on hand-made run records checked by hand."""

from pathlib import Path

import numpy as np

from analysis.hypotheses import (H1_SEEDS_NEEDED, h1_k_rows, h1_markdown, h1_rows,
                                 h1_seed_outcome, h1_verdict, lss_sizes, order_breaks,
                                 summary_markdown)
from analysis.load import RunRecord

SCEN = "map2_offices_blocked_route"
CONFIG = {"agents": [
    {"label": "lrta_manhattan", "agent": "lrta", "params": {"h0": "manhattan"}},
    {"label": "lrta_zero", "agent": "lrta", "params": {"h0": "zero"}},
    {"label": "lss_lrta_k100", "agent": "lss_lrta", "params": {"lookahead": 100}},
    {"label": "lss_lrta_k10", "agent": "lss_lrta", "params": {"lookahead": 10}}]}


def rec(label, seed, rec10, p1=100.0, scenario=SCEN):
    return RunRecord(label=label, agent=label, map="map2_offices", test="blocked_route",
                     scenario=scenario, seed=seed, tau=200 + seed, run_dir=Path("x"),
                     summary={"recovery_episodes.0.10": rec10, "phase1.total_cost": p1},
                     rel_excess=0.0, window_costs=np.zeros(1), window_oracle=np.zeros(1),
                     signature=f"{label}-{seed}", detailed=True)


def test_seed_outcome_edge_cases():
    assert h1_seed_outcome(3, 5) == "pass"
    assert h1_seed_outcome(5, 5) == "fail"              # a tie is not "fewer"
    assert h1_seed_outcome(6, 5) == "fail"
    assert h1_seed_outcome(3, None) == "pass"           # only the base never recovered
    assert h1_seed_outcome(None, 3) == "fail"
    assert h1_seed_outcome(None, None) == "neither"     # the condition does not arise


def test_verdict_needs_8_passes_and_says_untested():
    assert H1_SEEDS_NEEDED == 8
    assert h1_verdict(["pass"] * 8 + ["fail"] * 2) == (8, 10, "holds")
    assert h1_verdict(["pass"] * 7 + ["fail"] * 3) == (7, 10, "does not hold")
    assert h1_verdict(["pass"] * 7 + ["neither"] * 3) == (7, 7, "does not hold")
    assert h1_verdict(["neither"] * 10) == (0, 0, "untested")


def test_lss_sizes_sorted_by_k():
    assert lss_sizes(CONFIG) == [(10, "lss_lrta_k10"), (100, "lss_lrta_k100")]


def runs():
    """10 seeds. LRTA* grid 5 episodes; zero start 9 (seeds 0-7) and 5 (seeds 8-9);
    k = 10: 3 everywhere; k = 100: 5 (ties) in seeds 0-4, 1 in seeds 5-9."""
    out = []
    for s in range(10):
        out += [rec("lrta_manhattan", s, 5, p1=100.0), rec("lrta_zero", s, 9 if s < 8 else 5, p1=300.0),
                rec("lss_lrta_k10", s, 3), rec("lss_lrta_k100", s, 5 if s < 5 else 1)]
    return out


def test_h1_rows_per_comparison():
    rows = {(r["part"], r["agent"]): r for r in h1_rows(runs(), CONFIG, [SCEN])}
    k10 = rows[("H1a", "lss_lrta_k10")]
    assert (k10["seeds_passing"], k10["verdict"], k10["n_fewer"]) == (10, "holds", 10)
    k100 = rows[("H1a", "lss_lrta_k100")]
    assert (k100["seeds_passing"], k100["n_equal"], k100["verdict"]) == (5, 5, "does not hold")
    grid = rows[("H1c", "lrta_manhattan")]
    assert (grid["base"], grid["seeds_passing"], grid["verdict"]) == ("lrta_zero", 8, "holds")
    assert (grid["phase1_cost_agent"], grid["phase1_cost_base"]) == (100.0, 300.0)   # context
    assert grid["per_seed"].startswith("0:5/9:pass;") and grid["per_seed"].endswith("9:5/5:fail")


def test_h1_untested_when_neither_recovers():
    rs = [rec(label, s, None) for s in range(10) for label in ("lrta_manhattan", "lss_lrta_k10")]
    rows = h1_rows(rs, {"agents": [CONFIG["agents"][0], CONFIG["agents"][3]]}, [SCEN])
    assert [(r["verdict"], r["seeds_condition"]) for r in rows] == [("untested", 0)]


def test_order_breaks_names_the_step():
    assert order_breaks([1, 10, 30, 100], [4.7, 11.1, 12.2, 11.1], lambda n, o: n > o) == [
        "k = 100 vs k = 30"]
    assert order_breaks([1, 10], [2, 3], lambda n, o: n > o) == []


def test_h1_k_rows_trips_and_time():
    lat = [{"scenario": SCEN, "agent": a, "mean": m, "median_of_run_medians": 1e-6,
            "median_of_run_p95": 2e-6}
           for a, m in (("lrta_manhattan", 4.7e-6), ("lss_lrta_k10", 11.1e-6),
                        ("lss_lrta_k100", 9.0e-6))]
    (row,) = h1_k_rows(runs(), CONFIG, [SCEN], lat)
    assert row["k"] == "1;10;100" and row["trips_mean_recovered"] == "5;3;3"
    assert row["trips_verdict"] == "holds"               # 5 -> 3 -> 3: never more
    assert (row["time_verdict"], row["time_breaks"]) == ("does not hold", "k = 100 vs k = 10")
    assert row["time_mean_us"] == "4.7;11.1;9"
    (no_time,) = h1_k_rows(runs(), CONFIG, [SCEN], None)
    assert no_time["time_verdict"] == "no timing runs"


def test_more_not_recovered_seeds_count_as_more_trips():
    rs = [rec("lrta_manhattan", s, 5) for s in range(10)]
    rs += [rec("lss_lrta_k10", s, None if s < 2 else 1) for s in range(10)]   # mean 1 but 2 NR
    (row,) = h1_k_rows(rs, {"agents": [CONFIG["agents"][0], CONFIG["agents"][3]]}, [SCEN])
    assert row["trips_not_recovered"] == "0;2" and row["trips_verdict"] == "does not hold"


def test_markdown_has_an_h1_section_with_summary_lines():
    h1, h1k = h1_rows(runs(), CONFIG, [SCEN]), h1_k_rows(runs(), CONFIG, [SCEN], None)
    text = "\n".join(h1_markdown(h1, h1k))
    assert text.startswith("## H1:")
    assert ("**H1a: LSS-LRTA* (each k) needs fewer trips than LRTA*: holds in 1 of 2 testable "
            "comparisons.** Does not hold: map2_offices_blocked_route (lss_lrta_k100).") in text
    assert ("**H1c: the grid-distance start needs fewer trips than the zero start: holds in 1 of "
            "1 testable comparisons.**") in text
    md = summary_markdown([], [], h1, h1k)
    assert md.startswith("# Hypotheses H1, H3 and H4") and "## H1:" in md
    assert summary_markdown([], []).startswith("# Hypotheses H3 and H4")     # unchanged without H1
