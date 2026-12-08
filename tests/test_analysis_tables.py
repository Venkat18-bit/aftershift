"""Tests for analysis/tables.py on hand-made run records (values chosen so results are easy to
check by hand)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from analysis.load import RunRecord
from analysis.tables import paired_rows, stats_rows, write_csv

SCEN = "map2_offices_blocked_route"


def rec(label, seed, rel, rec10=None, sig=None, p1=100.0):
    summary = {"phase2.excess_cost_total": rel * 100, "first_phase2_episode.cost": 50.0,
               "recovery_episodes.0.10": rec10, "phase1.steps_to_level": p1}
    return RunRecord(label=label, agent=label, map="map2_offices", test="blocked_route",
                     scenario=SCEN, seed=seed, tau=200 + seed, run_dir=Path("x"),
                     summary=summary, rel_excess=rel, window_costs=np.zeros(1),
                     window_oracle=np.zeros(1), signature=sig or f"{label}-{seed}",
                     detailed=True)


METRICS = {"rel_excess": "phase2", "recovery_episodes.0.10": "phase2",
           "phase1.steps_to_level": "phase1"}


def by_metric(rows, agent):
    return {r["metric"]: r for r in rows if r["agent"] == agent}


def test_stats_mean_ci_and_distinct():
    # rel = 1, 2, 3: mean 2, s = 1, half-width = t(2) * 1/sqrt(3) = 4.303 / 1.73205 = 2.48434
    runs = [rec("adp_plain", s, rel) for s, rel in enumerate([1.0, 2.0, 3.0])]
    row = by_metric(stats_rows(runs, ["adp_plain"], [SCEN], METRICS), "adp_plain")["rel_excess"]
    assert row["mean"] == 2.0 and row["std"] == 1.0
    assert row["half_width"] == pytest.approx(2.48434, abs=1e-5)
    assert row["n_used"] == 3 and row["n_distinct"] == 3 and row["note"] == ""
    assert row["n_not_recovered"] is None          # not a recovery metric


def test_stats_flags_identical_runs():
    runs = [rec("adp_plain", s, 2.0, sig="same") for s in range(10)]
    row = by_metric(stats_rows(runs, ["adp_plain"], [SCEN], METRICS), "adp_plain")["rel_excess"]
    assert row["n_distinct"] == 1 and row["ci_lo"] == row["ci_hi"] == 2.0
    assert row["note"].startswith("CI not informative")


def test_stats_recovery_uses_only_recovered_seeds():
    runs = [rec("adp_plain", 0, 1.0, rec10=4.0), rec("adp_plain", 1, 1.0, rec10=6.0),
            rec("adp_plain", 2, 1.0, rec10=None)]
    row = by_metric(stats_rows(runs, ["adp_plain"], [SCEN], METRICS),
                    "adp_plain")["recovery_episodes.0.10"]
    assert (row["n_used"], row["n_not_recovered"], row["mean"]) == (2, 1, 5.0)


def test_stats_no_recovered_seed():
    runs = [rec("adp_plain", s, 1.0) for s in range(3)]
    row = by_metric(stats_rows(runs, ["adp_plain"], [SCEN], METRICS),
                    "adp_plain")["recovery_episodes.0.10"]
    assert row["n_used"] == 0 and row["mean"] is None and row["note"] == "no recovered seed"


def test_stats_phase1_metric_counts_distinct_values():
    runs = [rec("adp_plain", s, float(s), p1=962.0) for s in range(4)]
    row = by_metric(stats_rows(runs, ["adp_plain"], [SCEN], METRICS),
                    "adp_plain")["phase1.steps_to_level"]
    assert row["n_distinct"] == 1 and row["distinct_basis"] == "values (phase 1)"


def test_paired_differences_against_plain():
    # door - plain per seed: 1-3 = -2, 2-3 = -1, 3-3 = 0 -> mean -1, s = 1
    plain = [rec("adp_plain", s, 3.0, rec10=5.0) for s in range(3)]
    door = [rec("adp_door_memory", s, rel, rec10=r)
            for s, (rel, r) in enumerate([(1.0, 2.0), (2.0, None), (3.0, 2.0)])]
    rows = paired_rows(plain + door, ["adp_plain", "adp_door_memory"], [SCEN],
                       metrics=("rel_excess", "recovery_episodes.0.10"))
    rel, rec_row = rows
    assert rel["agent"] == "adp_door_memory" and rel["base"] == "adp_plain"
    assert rel["mean_diff"] == -1.0 and rel["std"] == 1.0 and rel["n_pairs"] == 3
    assert rel["per_seed"] == "0:-2;1:-1;2:0"
    assert rel["boot_ci_lo"] <= -1.0 <= rel["boot_ci_hi"]
    # recovery: seed 1 skipped (door-memory not recovered); diffs -3, -3
    assert (rec_row["n_pairs"], rec_row["n_skipped_not_recovered"]) == (2, 1)
    assert rec_row["mean_diff"] == -3.0 and rec_row["t_ci_lo"] == rec_row["t_ci_hi"] == -3.0


def test_paired_no_common_recovery():
    plain = [rec("adp_plain", 0, 1.0, rec10=None)]
    door = [rec("adp_door_memory", 0, 1.0, rec10=None)]
    (row,) = paired_rows(plain + door, ["adp_plain", "adp_door_memory"], [SCEN],
                         metrics=("recovery_episodes.0.10",))
    assert row["n_pairs"] == 0 and row["mean_diff"] is None
    assert row["note"] == "no seed where both recovered"


def test_paired_seed_mismatch_raises():
    runs = [rec("adp_plain", 0, 1.0), rec("adp_door_memory", 1, 1.0)]
    with pytest.raises(ValueError):
        paired_rows(runs, ["adp_plain", "adp_door_memory"], [SCEN], metrics=("rel_excess",))


def test_write_csv_formats_none_and_floats(tmp_path):
    path = tmp_path / "sub" / "t.csv"
    write_csv(path, [{"a": None, "b": 1 / 3, "c": "x"}])
    with path.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [["a", "b", "c"], ["", "0.3333333333", "x"]]
