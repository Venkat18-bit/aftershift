"""Statistics for the analysis (team plan section 5): mean, 95% confidence interval and spread
over the evaluation seeds, paired comparisons against a base agent, distinct-run counts, and the
H3 per-seed rule. Pure functions, no file reading; NumPy only (no SciPy).

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Confidence interval of a mean (Student t, two-sided 95%):
    mean  = (1/n) * sum_i x_i
    s     = sqrt( sum_i (x_i - mean)^2 / (n - 1) )        sample standard deviation (ddof = 1)
    CI    = mean -/+ t_{0.975, n-1} * s / sqrt(n)
t_{0.975, df} comes from a fixed table (SciPy is not allowed), see T_CRITICAL_95.

Percentile bootstrap of a mean (Efron and Tibshirani 1993): draw B resamples of size n with
replacement, take each resample's mean, and use the 2.5th and 97.5th percentiles of those B means.
The generator is seeded, so the interval is reproducible.

Distinct runs: at p = 0 the simulator and the agents are deterministic, so different seeds can
give the SAME Phase-2 trajectory. Ten identical runs are one observation, not ten: their CI has
zero width and says nothing about uncertainty. Every CI is therefore reported next to the number
of distinct runs behind it (ci_note).
"""

import math

import numpy as np

# Two-sided 95% critical values of Student's t distribution, t_{0.975, df}, df = 1..30
# (standard table, 3 decimals). Above 30 the normal value 1.960 is used; that slightly
# understates the width (df 30: 2.042), but every analysis here has n = 10, df = 9.
T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120,
    17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
Z_95 = 1.960

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 5100            # fixed, so every rerun of the analysis gives the same intervals

H3_FRACTION = 0.5                # "needs >= 50% fewer episodes"
H3_SEEDS_NEEDED = 8              # "in >= 8 of 10 seeds"


def t_critical_95(df):
    """t_{0.975, df}: half the CI width in units of the standard error."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    return T_CRITICAL_95.get(int(df), Z_95)


def _as_array(values):
    x = np.asarray(list(values), dtype=float)
    if np.isnan(x).any():
        raise ValueError("values contain NaN/None; filter out missing values first")
    return x


def mean_ci(values):
    """Mean, 95% t-CI and spread of `values`.
    Returns a dict: n, mean, ci_lo, ci_hi, half_width, std (ddof = 1), min, max.
    n = 0: everything None. n = 1: mean/min/max only (no spread, no CI)."""
    x = _as_array(values)
    n = int(x.size)
    out = {"n": n, "mean": None, "ci_lo": None, "ci_hi": None, "half_width": None,
           "std": None, "min": None, "max": None}
    if n == 0:
        return out
    # Identical values: mean = that value and spread exactly 0. Computed, the mean of ten equal
    # floats can differ from them in the last bit (e.g. 0.688125 -> 0.6881250000000001, std 1e-16),
    # which would print as a tiny, meaningless (even inverted) CI.
    identical = bool((x == x[0]).all())
    mean = float(x[0]) if identical else float(x.mean())
    out.update(mean=mean, min=float(x.min()), max=float(x.max()))
    if n == 1:
        return out
    std = 0.0 if identical else float(x.std(ddof=1))
    half = t_critical_95(n - 1) * std / math.sqrt(n)
    out.update(std=std, half_width=half, ci_lo=mean - half, ci_hi=mean + half)
    return out


def bootstrap_mean_ci(values, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Percentile-bootstrap 95% CI of the mean: (lo, hi), or (None, None) if empty."""
    x = _as_array(values)
    n = x.size
    if n == 0:
        return None, None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))     # each row: one resample (indices)
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_differences(a_by_seed, b_by_seed):
    """Per-seed differences a - b for two agents run on the same scenario and seeds.
    a_by_seed, b_by_seed -- dict seed -> value. The seed sets must be identical (a pairing
    with a missing partner is an error, not something to skip silently).
    Returns (seeds sorted, numpy array of differences)."""
    if set(a_by_seed) != set(b_by_seed):
        raise ValueError(f"seeds differ: only in a {sorted(set(a_by_seed) - set(b_by_seed))}, "
                         f"only in b {sorted(set(b_by_seed) - set(a_by_seed))}")
    seeds = sorted(a_by_seed)
    diffs = _as_array(a_by_seed[s] - b_by_seed[s] if None not in (a_by_seed[s], b_by_seed[s])
                      else float("nan") for s in seeds)
    return seeds, diffs


def count_distinct(signatures):
    """Number of different runs among `signatures` (any hashable summary of a trajectory)."""
    return len(set(signatures))


def ci_note(n, n_distinct):
    """The honesty flag printed next to every CI."""
    if n_distinct <= 1:
        return f"CI not informative: {n} seeds, 1 distinct run"
    if n_distinct < n:
        return f"only {n_distinct} distinct runs of {n}: CI likely too narrow"
    return ""


def h3_seed_outcome(rec_agent, rec_plain, fraction=H3_FRACTION):
    """H3 for one seed: does the agent need >= 50% fewer recovery episodes than plain ADP?
    rec_* -- recovery (b) in episodes, or None = not recovered within Phase 2 (censored).
    Rules (fixed in paper/notes/member3_analysis_notes.md):
      agent not recovered                 -> False (whatever plain did)
      plain not recovered, agent did      -> True  (agent's count is finite, plain's is > 100)
      plain = 0                           -> True only if agent = 0 (0 <= 0.5 * 0)
      otherwise                           -> rec_agent <= 0.5 * rec_plain"""
    if rec_agent is None:
        return False
    if rec_plain is None:
        return True
    return rec_agent <= fraction * rec_plain


def h3_verdict(outcomes, need=H3_SEEDS_NEEDED):
    """(k, n, holds): k of n seeds pass; H3 holds for this scenario if k >= need."""
    outcomes = list(outcomes)
    k = sum(bool(o) for o in outcomes)
    return k, len(outcomes), k >= need
