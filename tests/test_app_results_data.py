"""Tests for app/results_data.py: the Overview cards, read from the analysis CSVs."""

import csv
from pathlib import Path

import pytest

from app.results_data import (FIGURES, card_h3, card_phase1_ratio, card_plain_timeouts,
                              figure_list, filter_rows,
                              card_recovery_vs_base, comparison, display_rows, family,
                              family_metric_table, hypothesis_rows, hypothesis_status,
                              hypothesis_summary, key_numbers, number, own_hypothesis_status,
                              paired_vs_base, read_rows)

REAL = Path(__file__).resolve().parents[1] / "results" / "core_eval" / "analysis"


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def analysis(tmp_path):
    """Small analysis folder: member 3 = plain, door vs base q."""
    write(tmp_path / "families.csv", [
        {"family": "member1", "agents": "", "base": "", "status": "skipped"},
        {"family": "member3", "agents": "plain;door", "base": "q", "status": "ok"}])
    paired = [{"family": "member3", "test": t, "metric": "recovery_episodes.0.10", "agent": a,
               "mean_diff": d, "n_distinct": n}
              for t, a, d, n in [("blocked_route", "plain", "-14", "4"),
                                 ("blocked_route", "door", "-3", "2"),
                                 ("new_shortcut", "door", "", "0")]]   # no recovery: skipped
    write(tmp_path / "table_paired_vs_family_base.csv", paired)
    write(tmp_path / "hypotheses_h3.csv", [
        {"role": "hypothesis", "map": "map2_offices", "holds": "True"},
        {"role": "hypothesis", "map": "map1_corridors", "holds": "False"},
        {"role": "comparison", "map": "map1_corridors", "holds": "True"}])    # not counted
    write(tmp_path / "table_stats.csv", [
        {"agent": "adp_plain", "test": "blocked_route", "metric": "first_phase2_episode.success",
         "n_used": "10", "mean": m} for m in ("0", "0.2")])
    write(tmp_path / "fig5_tradeoff.csv", [
        {"agent": a, "scope": s, "phase1_steps_to_level_mean": v}
        for a, s, v in [("q", "all", "3000"), ("plain", "all", "1000"), ("door", "all", "1500"),
                        ("q", "map1", "1")]])
    return tmp_path


def test_helpers(analysis, tmp_path):
    assert read_rows(tmp_path / "missing.csv") == []
    assert number("") is None and number("2.5") == 2.5
    assert family(analysis) == (["plain", "door"], "q")
    assert family(analysis, "member1") is None                     # skipped family


def test_cards_from_hand_made_csvs(analysis):
    rec = card_recovery_vs_base(analysis)
    assert rec["value"] == "3–14" and rec["label"].startswith("fewer episodes")
    assert "2 map × agent comparisons" in rec["detail"] and "2–4 distinct" in rec["detail"]
    h3 = card_h3(analysis)
    assert h3["value"] == "1 of 2" and "Map 2 (offices)" in h3["detail"]
    assert card_plain_timeouts(analysis)["value"] == "18 / 20"     # 10 x 1 + 10 x 0.8
    assert card_phase1_ratio(analysis)["value"] == "2.0–3.0×"      # 3000/1500, 3000/1000


def test_recovery_card_does_not_say_fewer_when_some_agent_is_slower(analysis):
    path = analysis / "table_paired_vs_family_base.csv"
    rows = read_rows(path)
    rows[1]["mean_diff"] = "2"                                     # door slower than q
    write(path, rows)
    card = card_recovery_vs_base(analysis)
    assert card["value"] == "-14–+2" and "fewer" not in card["label"]


def test_missing_sources_leave_cards_out(tmp_path):
    cards, missing = key_numbers(tmp_path)
    assert cards == [] and len(missing) == 4


# ---------- the Comparison page ----------

STATS_COLS = ["scenario", "map", "test", "agent", "metric", "n_seeds", "n_used",
              "n_not_recovered", "n_distinct", "distinct_basis", "mean", "ci_lo", "ci_hi",
              "half_width", "std", "min", "max", "note"]
SC = "map2_offices_blocked_route"


def stat(agent, metric, mean, lo="", hi="", n_used="10", nr="", d="4", note=""):
    row = dict.fromkeys(STATS_COLS, "")
    row.update(scenario=SC, agent=agent, metric=metric, n_seeds="10", n_used=n_used,
               n_not_recovered=nr, n_distinct=d, mean=mean, ci_lo=lo, ci_hi=hi, std="0",
               min=mean, max=mean, note=note)
    return row


@pytest.fixture
def compare_dir(tmp_path):
    write(tmp_path / "table_stats.csv", [
        stat("plain", "rel_excess", "1.2", "1.19", "1.21"),
        stat("plain", "phase2.success_rate", "0.95"),            # some timeouts: lower bound
        stat("door", "rel_excess", "0.4", "0.39", "0.41", d="2", note="CI likely too narrow"),
        stat("door", "phase2.success_rate", "1"),
        stat("plain", "recovery_episodes.0.10", "5", "5", "5", n_used="7", nr="3"),
        stat("door", "recovery_episodes.0.10", "", n_used="0", nr="10", d="0"),
    ])
    write(tmp_path / "fig6_latency.csv", [
        {"source": "timing", "scenario": SC, "agent": "plain", "n_runs": "10",
         "n_steps": "5000", "mean": "0.01", "median_of_run_medians": "1.3e-05",
         "run_median_min": "1.2e-05", "run_median_max": "1.5e-05", "median_of_run_p95": "0.1",
         "run_p95_min": "0.08", "run_p95_max": "0.2", "max": "1.7"}])
    return tmp_path


def test_stats_comparison_reads_ci_distinct_and_lower_bounds(compare_dir):
    rows, missing = comparison(compare_dir, SC, "rel_excess", ["plain", "door", "lrta"])
    assert missing == ["lrta"]
    plain, door = rows
    assert (plain["mean"], plain["lo"], plain["hi"], plain["lower_bound"]) == (1.2, 1.19, 1.21, True)
    assert door["lower_bound"] is False and door["n_distinct"] == 2


def test_recovery_keeps_not_recovered_seeds_out_of_the_mean(compare_dir):
    rows, _ = comparison(compare_dir, SC, "recovery_episodes.0.10", ["plain", "door"])
    assert (rows[0]["mean"], rows[0]["n_used"], rows[0]["n_not_recovered"]) == (5.0, 7, 3)
    assert rows[1]["mean"] is None and rows[1]["n_not_recovered"] == 10
    table = display_rows(rows, "recovery_episodes.0.10", {"plain": "plain ADP"})
    assert table[0]["agent"] == "plain ADP" and table[0]["seeds used"] == "7 of 10"
    assert table[1]["value"] == "not recovered in any seed"
    assert "interval (95% t-CI)" in table[0]


def test_latency_has_a_seed_range_or_no_interval_never_a_ci(compare_dir):
    rows, _ = comparison(compare_dir, SC, "latency.median", ["plain"])
    r = rows[0]
    assert (r["mean"], r["lo"], r["hi"], r["count_text"]) == (1.3e-05, 1.2e-05, 1.5e-05,
                                                               "n=10 runs")
    rows, _ = comparison(compare_dir, SC, "latency.mean", ["plain"])
    assert rows[0]["lo"] is None and rows[0]["hi"] is None
    table = display_rows(rows, "latency.mean", {})
    assert "interval (none (pooled over all steps of the 10 seeds))" in table[0]


def test_lower_bound_is_written_in_the_table(compare_dir):
    rows, _ = comparison(compare_dir, SC, "rel_excess", ["plain"])
    assert display_rows(rows, "rel_excess", {})[0]["value"] == "1.2 (lower bound)"


def test_cross_member_hypotheses_are_never_given_a_verdict_without_their_output(tmp_path):
    config = {"slip_prob": 0.0, "agents": [{"agent": "adp_plain"}]}
    h2 = hypothesis_status("H2", config, ["map2_offices_blocked_route"], tmp_path)
    assert h2["status"] == "not tested yet"
    assert h2["missing"] == ["no runs of mcts", "no runs of lrta",
                             "no slips in this experiment (slip probability 0)",
                             "no analysis output (hypotheses_h2.csv)"]
    h5 = hypothesis_status("H5", config, ["map2_offices_blocked_route"], tmp_path)
    assert "no repeated-change scenarios in this experiment" in h5["missing"]
    (tmp_path / "hypotheses_h5.csv").write_text("x\n")
    full = {"slip_prob": 0.0, "agents": [{"agent": "mcts"}]}
    assert hypothesis_status("H5", full, ["map1_x_repeated"], tmp_path)["status"] == "tested"


# ---------- the Results page ----------

def test_figure_list_pairs_figures_with_captions_and_tables(tmp_path):
    (tmp_path / "fig2_relative_excess.png").write_bytes(b"png")
    (tmp_path / "fig2_relative_excess.csv").write_text("a\n")
    (tmp_path / "fig3_first_episode_cost.png").write_bytes(b"png")        # no CSV, no caption
    shown, missing = figure_list(tmp_path, {"Figure 2": "Relative excess."})
    assert [f["label"] for f in shown] == ["Figure 2", "Figure 3"]
    assert shown[0]["caption"] == "Relative excess." and shown[0]["csv"].name.endswith(".csv")
    assert shown[1]["caption"] is None and shown[1]["csv"] is None
    assert "fig1_change_window_main.png" in missing and len(missing) == len(FIGURES) - 2


def test_filter_rows():
    rows = [{"agent": "a", "metric": "x"}, {"agent": "b", "metric": "x"},
            {"agent": "a", "metric": "y"}]
    assert filter_rows(rows, agent=["a"], metric=[]) == [rows[0], rows[2]]
    assert filter_rows(rows, agent=["a"], metric=["y"]) == [rows[2]]
    assert filter_rows(rows) == rows


@pytest.mark.skipif(not (REAL / "fig1_change_window_main.png").exists(),
                    reason="core_eval analysis missing")
def test_real_figures_all_present_with_captions():
    from app.story import NOTES, figure_captions, read_text
    shown, missing = figure_list(REAL, figure_captions(read_text(NOTES)))
    assert missing == [] and len(shown) == len(FIGURES)
    assert all(f["caption"] and f["csv"] for f in shown)


# ---------- the Per-member page ----------

def test_family_metric_table_cells(compare_dir):
    rows = family_metric_table(compare_dir, SC, ["plain", "door"], {"plain": "plain ADP"})
    plain, door = rows
    assert plain["agent"] == "plain ADP"
    assert plain["Phase-2 relative excess cost"] == "1.2 [1.19, 1.21] · d=4 (lower bound)"
    assert plain["Recovery (b): episodes, at 10%"] == "5 · d=4 · NR 3/10"   # zero-width CI: no []
    assert door["Recovery (b): episodes, at 10%"] == "NR 10/10"
    assert plain["Cost of the first episode after the change"] == ""       # no row: empty


def test_paired_vs_base_filters_family_and_scenario(tmp_path):
    base = {"family": "member3", "scenario": SC, "agent": "door", "metric": "rel_excess",
            "mean_diff": "-0.5", "t_ci_lo": "-0.6", "t_ci_hi": "-0.4", "boot_ci_lo": "-0.6",
            "boot_ci_hi": "-0.4", "n_pairs": "10", "n_distinct": "4", "note": ""}
    write(tmp_path / "table_paired_vs_family_base.csv", [
        base, {**base, "family": "member1"}, {**base, "scenario": "other"},
        {**base, "metric": "recovery_episodes.0.10", "mean_diff": "", "t_ci_lo": "",
         "t_ci_hi": "", "boot_ci_lo": "", "boot_ci_hi": "", "n_pairs": "0",
         "note": "no seed where both recovered"}])
    rows = paired_vs_base(tmp_path, "member3", SC, {"door": "door-memory ADP"})
    assert len(rows) == 2
    assert rows[0]["agent"] == "door-memory ADP" and rows[0]["metric"] == "relative excess"
    assert rows[0]["mean difference (agent − base)"] == "-0.5"
    assert rows[0]["95% t-CI"] == "-0.6 – -0.4"
    assert rows[1]["mean difference (agent − base)"] == "" and rows[1]["seed pairs"] == "0"


MD = """# Hypotheses
## H3: door-memory ADP needs fewer
| a | b |
|---|---|
| 1 | 2 |

**H3 holds on 1 of 3 blocked-route maps (map2_offices).**
Door-memory seeds decided by an edge-case rule: 0 of 30.

## H4: shortcut
| x |
- map1: **untested** (never seen)
"""


def test_hypothesis_summary_takes_the_sentences_not_the_table():
    assert hypothesis_summary(MD, "H3") == [
        "**H3 holds on 1 of 3 blocked-route maps (map2_offices).**",
        "Door-memory seeds decided by an edge-case rule: 0 of 30."]
    assert hypothesis_summary(MD, "H4") == ["- map1: **untested** (never seen)"]
    assert hypothesis_summary(MD, "H1") == [] and hypothesis_summary(None, "H3") == []


def test_own_hypothesis_status_needs_its_csv(tmp_path):
    from analysis.families import FAMILIES, resolve_family
    m1 = resolve_family(next(f for f in FAMILIES if f.key == "member1"), {"agents": []})
    status = own_hypothesis_status("H1", m1, tmp_path)
    assert status["status"] == "not tested yet"
    assert status["reasons"][0].startswith("not run yet: no runs of lrta, lss_lrta")
    assert status["reasons"][-1] == "no analysis output (hypotheses_h1.csv)"
    (tmp_path / "hypotheses_h1.csv").write_text("x\n")
    assert own_hypothesis_status("H1", m1, tmp_path)["status"] == "tested"
    assert hypothesis_rows(tmp_path, "H1") == []                 # header only


@pytest.mark.skipif(not (REAL / "table_paired_vs_family_base.csv").exists(),
                    reason="core_eval analysis missing")
def test_real_member3_paired_rows_and_h3_summary():
    rows = [r for r in paired_vs_base(REAL, "member3", SC, {})
            if r["metric"] == "recovery (b) episodes, 10%"]
    assert [(r["agent"], r["mean difference (agent − base)"]) for r in rows] == [
        ("adp_plain", "-21"), ("adp_door_memory", "-24"), ("adp_recency_0.95", "-25")]
    summary = hypothesis_summary((REAL / "hypotheses.md").read_text(encoding="utf-8"), "H3")
    assert summary[0] == "**H3 holds on 1 of 3 blocked-route maps (map2_offices).**"


@pytest.mark.skipif(not (REAL / "table_stats.csv").exists(), reason="core_eval analysis missing")
def test_real_comparison_values_match_the_notes():
    agents = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain"]
    rows, missing = comparison(REAL, SC, "recovery_episodes.0.10", agents)
    assert missing == [] and [r["mean"] for r in rows] == [5, 2, 1, 26]
    rows, _ = comparison(REAL, SC, "rel_excess", agents)
    assert [r["lower_bound"] for r in rows] == [True, False, False, False]
    rows, _ = comparison(REAL, SC, "first_phase2_episode.cost", agents)
    assert rows[0]["lower_bound"] and rows[0]["mean"] > 900       # the timed-out episode
    rows, _ = comparison(REAL, "map1_corridors_blocked_route", "latency.median", agents)
    assert rows[0]["mean"] == pytest.approx(1.32e-05, rel=1e-3) and rows[0]["lo"] < rows[0]["hi"]


@pytest.mark.skipif(not (REAL / "families.csv").exists(), reason="core_eval analysis missing")
def test_real_cards_match_the_notes():
    cards, missing = key_numbers(REAL)
    assert missing == []
    assert [c["value"] for c in cards] == ["13–27", "1 of 3", "30 / 30", "2.9–4.4×"]
