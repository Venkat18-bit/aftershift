"""Tests for analysis/stats.py on hand-worked examples."""

import math

import numpy as np
import pytest

from analysis.stats import (bootstrap_mean_ci, ci_note, count_distinct, h3_seed_outcome,
                            h3_verdict, mean_ci, paired_differences, t_critical_95)


# ---------- t critical values ----------

def test_t_table_known_values():
    assert t_critical_95(1) == 12.706
    assert t_critical_95(4) == 2.776
    assert t_critical_95(9) == 2.262          # n = 10 seeds
    assert t_critical_95(30) == 2.042
    assert t_critical_95(31) == 1.960         # normal value above the table


def test_t_table_rejects_df_zero():
    with pytest.raises(ValueError):
        t_critical_95(0)


# ---------- mean and CI ----------

def test_mean_ci_hand_worked_one_to_five():
    # x = 1..5: mean 3; squared deviations 4+1+0+1+4 = 10; s = sqrt(10/4) = 1.5811;
    # SE = s/sqrt(5) = 0.70711; half-width = t(4) * SE = 2.776 * 0.70711 = 1.96293.
    r = mean_ci([1, 2, 3, 4, 5])
    assert r["n"] == 5 and r["mean"] == 3.0
    assert r["std"] == pytest.approx(math.sqrt(2.5))
    assert r["half_width"] == pytest.approx(2.776 * math.sqrt(2.5) / math.sqrt(5))
    assert r["half_width"] == pytest.approx(1.96293, abs=1e-5)
    assert r["ci_lo"] == pytest.approx(3 - 1.96293, abs=1e-5)
    assert r["ci_hi"] == pytest.approx(3 + 1.96293, abs=1e-5)
    assert (r["min"], r["max"]) == (1.0, 5.0)


def test_mean_ci_ten_seeds_uses_df_nine():
    # x = 0 (x5), 2 (x5): mean 1; each squared deviation is 1, sum 10; s = sqrt(10/9) = 1.05409;
    # half-width = 2.262 * 1.05409 / sqrt(10) = 0.75400.
    r = mean_ci([0] * 5 + [2] * 5)
    assert r["mean"] == 1.0
    assert r["half_width"] == pytest.approx(0.75400, abs=1e-5)


def test_mean_ci_constant_data_has_zero_width():
    r = mean_ci([7.0] * 10)
    assert r["mean"] == 7.0 and r["std"] == 0.0
    assert r["ci_lo"] == r["ci_hi"] == 7.0


def test_mean_ci_identical_floats_have_exactly_zero_spread():
    # 0.946... ten times: the computed mean can differ from the value in the last bit.
    # Values from core_eval whose NumPy mean of ten copies is off in the last bit.
    for v in (0.688125, 0.2222222222222222):
        assert float(np.mean([v] * 10)) != v
        r = mean_ci([v] * 10)
        assert r["std"] == 0.0 and r["mean"] == v and r["ci_lo"] == r["ci_hi"] == v


def test_mean_ci_single_value_and_empty():
    one = mean_ci([4.0])
    assert one["mean"] == 4.0 and one["std"] is None and one["ci_lo"] is None
    empty = mean_ci([])
    assert empty["n"] == 0 and empty["mean"] is None


def test_mean_ci_refuses_missing_values():
    with pytest.raises(ValueError):
        mean_ci([1.0, None, 3.0])


# ---------- bootstrap ----------

def test_bootstrap_two_points_hand_worked():
    # x = [0, 10]: a resample of size 2 has mean 0 (prob 1/4), 5 (1/2) or 10 (1/4).
    # So the 2.5th percentile of 10,000 resample means is 0 and the 97.5th is 10.
    assert bootstrap_mean_ci([0.0, 10.0]) == (0.0, 10.0)


def test_bootstrap_constant_data_is_degenerate():
    assert bootstrap_mean_ci([3.0] * 10) == (3.0, 3.0)


def test_bootstrap_reproducible_and_contains_mean():
    x = [1, 4, 2, 8, 5, 7, 3, 9, 6, 0]
    assert bootstrap_mean_ci(x) == bootstrap_mean_ci(x)
    lo, hi = bootstrap_mean_ci(x)
    assert lo < 4.5 < hi                       # sample mean 4.5


def test_bootstrap_empty():
    assert bootstrap_mean_ci([]) == (None, None)


# ---------- paired differences ----------

def test_paired_differences_by_seed():
    seeds, d = paired_differences({1: 5.0, 0: 2.0}, {0: 3.0, 1: 1.0})
    assert seeds == [0, 1]
    assert list(d) == [-1.0, 4.0]


def test_paired_differences_seed_mismatch_raises():
    with pytest.raises(ValueError):
        paired_differences({0: 1.0, 1: 2.0}, {0: 1.0, 2: 2.0})


def test_paired_differences_missing_value_raises():
    with pytest.raises(ValueError):
        paired_differences({0: None}, {0: 1.0})


# ---------- distinct runs and the CI flag ----------

def test_count_distinct():
    assert count_distinct([(1, 2), (1, 2), (3,), (1, 2)]) == 2
    assert count_distinct([]) == 0


def test_ci_note():
    assert ci_note(10, 1).startswith("CI not informative")
    assert "only 4 distinct runs of 10" in ci_note(10, 4)
    assert ci_note(10, 10) == ""


# ---------- H3 rule ----------

@pytest.mark.parametrize("agent, plain, expected", [
    (2, 5, True),        # 2 <= 2.5: 60% fewer
    (2, 4, True),        # exactly 50% fewer counts
    (3, 5, False),       # 3 > 2.5: only 40% fewer
    (4, 3, False),       # more episodes than plain
    (4, 4, False),       # equal
    (0, 0, True),        # neither lost performance: 0 <= 0
    (1, 0, False),       # plain never lost performance, agent did
    (None, 5, False),    # agent not recovered
    (None, None, False), # neither recovered: no evidence for H3
    (30, None, True),    # plain not recovered (> 100 episodes), agent did
])
def test_h3_seed_outcome(agent, plain, expected):
    assert h3_seed_outcome(agent, plain) is expected


def test_h3_verdict_threshold_eight_of_ten():
    assert h3_verdict([True] * 8 + [False] * 2) == (8, 10, True)
    assert h3_verdict([True] * 7 + [False] * 3) == (7, 10, False)
