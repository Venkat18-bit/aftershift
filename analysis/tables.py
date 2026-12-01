"""Summary tables (team plan section 5): per agent x scenario statistics over the seeds, and
paired per-seed comparisons against plain ADP. Every row carries n_distinct and the honesty flag.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

table_stats.csv -- one row per agent, scenario and metric:
    n_seeds          seeds loaded for this agent and scenario (10 in core_eval)
    n_used           seeds that enter the statistics (recovery: only recovered seeds)
    n_not_recovered  recovery metrics: seeds that did not recover within Phase 2 (else empty)
    n_distinct       distinct runs among the used seeds (see distinct_basis)
    mean, ci_lo, ci_hi, half_width   mean and 95% t-CI (analysis.stats.mean_ci)
    std, min, max    spread
    note             analysis.stats.ci_note, plus "no recovered seed" when n_used = 0

table_paired_vs_plain.csv -- one row per other agent, scenario and metric:
    d_i = metric(agent, seed i) - metric(adp_plain, seed i), on the same scenario and seed.
    Recovery metrics use only seeds where BOTH recovered (n_skipped_not_recovered counts the
    rest), because a difference with "not recovered" has no value.
    n_distinct = distinct (agent run, plain run) pairs among the used seeds.
    mean_diff with t-CI and percentile-bootstrap CI, std/min/max, and the per-seed list.
"""

import csv
from pathlib import Path

from analysis.stats import (bootstrap_mean_ci, ci_note, count_distinct, mean_ci,
                            paired_differences)

BASE_AGENT = "adp_plain"
THETAS = ("0.05", "0.10", "0.20")
RECOVERY_METRICS = tuple(f"recovery_{kind}.{t}" for kind in ("episodes", "steps") for t in THETAS)

# metric name -> (where it comes from, which runs it describes)
#   "phase2": measured after the change -> distinct runs = distinct Phase-2 trajectories
#   "phase1": measured before the change -> there is no Phase-1 trajectory fingerprint, so
#             n_distinct counts distinct VALUES (a lower bound on distinct runs)
STATS_METRICS = {
    "rel_excess": "phase2",
    "phase2.excess_cost_total": "phase2",
    "first_phase2_episode.cost": "phase2",
    "first_phase2_episode.steps": "phase2",
    "first_phase2_episode.success": "phase2",   # 0 = timed out: its cost is cut off at max_steps
    **{m: "phase2" for m in RECOVERY_METRICS},
    "phase2.success_rate": "phase2",
    "phase2.blocked_total": "phase2",
    # latency is not here: it comes from the --timing runs (analysis/timing.py, fig6_latency.csv)
    "phase1.steps_to_level": "phase1",
    "phase1.total_cost": "phase1",
}

PAIRED_METRICS = ("rel_excess", "phase2.excess_cost_total", "first_phase2_episode.cost",
                  "recovery_episodes.0.10", "recovery_steps.0.10")

DISTINCT_BASIS = {"phase2": "phase-2 trajectory", "phase1": "values (phase 1)"}


def metric_value(run, metric):
    """A run's value of `metric`: rel_excess is computed by the loader, the rest is summary.csv."""
    if metric == "rel_excess":
        return run.rel_excess
    return run.summary.get(metric)


def group_runs(runs):
    """{(scenario, label): [runs sorted by seed]}."""
    groups = {}
    for r in runs:
        groups.setdefault((r.scenario, r.label), []).append(r)
    return {k: sorted(v, key=lambda r: r.seed) for k, v in groups.items()}


def _distinct(runs, metric, basis):
    if basis == "phase2":
        return count_distinct(r.signature for r in runs)
    return count_distinct(metric_value(r, metric) for r in runs)


def stats_rows(runs, agents, scenarios, metrics=STATS_METRICS):
    """Rows of table_stats.csv, in config order (scenario, then agent, then metric)."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        for label in agents:
            group = groups.get((scenario, label), [])
            if not group:
                continue
            for metric, basis in metrics.items():
                is_recovery = metric in RECOVERY_METRICS
                used = [r for r in group if metric_value(r, metric) is not None]
                if not is_recovery and len(used) != len(group):
                    raise ValueError(f"{scenario} {label}: {metric} missing in some runs")
                s = mean_ci(metric_value(r, metric) for r in used)
                n_distinct = _distinct(used, metric, basis) if used else 0
                note = ci_note(len(used), n_distinct) if used else "no recovered seed"
                rows.append({
                    "scenario": scenario, "map": group[0].map, "test": group[0].test,
                    "agent": label, "metric": metric, "n_seeds": len(group), "n_used": len(used),
                    "n_not_recovered": len(group) - len(used) if is_recovery else None,
                    "n_distinct": n_distinct, "distinct_basis": DISTINCT_BASIS[basis],
                    "mean": s["mean"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                    "half_width": s["half_width"], "std": s["std"], "min": s["min"],
                    "max": s["max"], "note": note})
    return rows


def paired_rows(runs, agents, scenarios, metrics=PAIRED_METRICS, base=BASE_AGENT):
    """Rows of table_paired_vs_plain.csv: every agent other than `base`, against `base`."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        base_runs = {r.seed: r for r in groups.get((scenario, base), [])}
        if not base_runs:
            continue
        any_base = next(iter(base_runs.values()))
        for label in agents:
            if label == base or (scenario, label) not in groups:
                continue
            agent_runs = {r.seed: r for r in groups[(scenario, label)]}
            if set(agent_runs) != set(base_runs):
                raise ValueError(f"{scenario}: seeds of {label} and {base} differ")
            for metric in metrics:
                both = sorted(s for s in agent_runs
                              if metric_value(agent_runs[s], metric) is not None
                              and metric_value(base_runs[s], metric) is not None)
                seeds, d = paired_differences(
                    {s: metric_value(agent_runs[s], metric) for s in both},
                    {s: metric_value(base_runs[s], metric) for s in both})
                s = mean_ci(d)
                boot_lo, boot_hi = bootstrap_mean_ci(d)
                n_distinct = count_distinct((agent_runs[x].signature, base_runs[x].signature)
                                            for x in seeds)
                rows.append({
                    "scenario": scenario, "map": any_base.map, "test": any_base.test,
                    "agent": label, "base": base, "metric": metric, "n_pairs": len(seeds),
                    "n_skipped_not_recovered": len(agent_runs) - len(seeds),
                    "n_distinct": n_distinct, "mean_diff": s["mean"],
                    "t_ci_lo": s["ci_lo"], "t_ci_hi": s["ci_hi"],
                    "boot_ci_lo": boot_lo, "boot_ci_hi": boot_hi,
                    "std": s["std"], "min": s["min"], "max": s["max"],
                    "per_seed": ";".join(f"{x}:{_fmt(v)}" for x, v in zip(seeds, d)),
                    "note": ci_note(len(seeds), n_distinct) if seeds
                            else "no seed where both recovered"})
    return rows


# ---------- writing ----------

def _fmt(value):
    """CSV cell: None -> '', floats with 10 significant digits (stable across reruns)."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def write_csv(path, rows):
    """Write dict rows (all with the same keys) to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        if not rows:
            return
        w = csv.writer(f, lineterminator="\n")
        w.writerow(rows[0].keys())
        for row in rows:
            w.writerow(_fmt(v) for v in row.values())
