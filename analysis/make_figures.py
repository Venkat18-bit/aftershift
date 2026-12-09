"""Build every table and figure of one experiment's analysis with one command.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Usage (from the repository root):
    python -m analysis.make_figures --experiment core_eval [--results results]
Reads results/<experiment>/ (never changes it) and writes into results/<experiment>/analysis/:
    table_stats.csv            mean, 95% CI, spread and n_distinct per agent x scenario x metric
    table_paired_vs_plain.csv  per-seed differences against plain ADP, t and bootstrap CIs
    families.csv               each family (analysis/families.py): its agents, base, status
    table_paired_vs_family_base.csv  the same paired statistics, each method vs its own base
                               (e.g. every ADP version vs Q-learning); skipped families printed
    table_family_summary.csv   per family, scenario and agent: key metrics (mean, CI, d, NR) next to
                               the paired difference to the family's base
    hypotheses_h1.csv          H1a (each LSS-LRTA* size vs LRTA*) and H1c (grid vs zero start)
    hypotheses_h1_k.csv        H1b: trips and time per decision against the search-space size k
    hypotheses_h3.csv          H3 per blocked-route scenario (+ recency ADP, Q-learning)
    hypotheses_h4.csv          H4 per new-shortcut scenario and ADP/Q-learning agent
    hypotheses.md              the verdicts in words, generated from the CSVs
    door_visibility.csv        new-shortcut runs: door seen/bumped before the change, closest
                               approach after it (why no agent finds the shortcut)
    fig1_change_window_main.png / _all.png + fig1_change_window.csv   cost around the change
    fig2_relative_excess.png + .csv       Phase-2 relative excess cost
    fig3_first_episode_cost.png + .csv    first Phase-2 episode cost, with the oracle
    fig4_recovery.png + table_recovery.csv   recovery (a) steps and (b) episodes; NR shown as such
    fig5_tradeoff.png + .csv              Phase-1 learning cost vs Phase-2 relative excess
    fig6_latency_detailed.png + .csv      computation time per step, detailed-logging runs
With the timing runs results/<experiment>_timing/ (option --timing-experiment) also:
    timing_consistency.csv     per file kind: what was compared, and the number of differences
    timing_differences.csv     every difference (header only if there is none); any difference
                               stops the build, so latency never comes from runs that differ
    fig6_latency.png + .csv               computation time per step, from the timing runs
    table_latency_timing_vs_detailed.csv  the same statistics from both, with ratios
Excluded runs (failed or not levelled off in Phase 1) are printed, and never used.
"""

import argparse
from pathlib import Path

from analysis.door_check import door_rows
from analysis.families import (agents_outside_families, family_paired_rows, family_rows,
                               family_summary_rows, member_labels, resolve_families)
from analysis.hypotheses import h1_k_rows, h1_rows, h3_rows, h4_rows, summary_markdown
from analysis.plots import (check_registry_names, fig1_change_window, fig2_relative_excess, fig3_first_episode_cost,
                            fig4_recovery, fig5_tradeoff, fig6_latency, fig6_latency_detailed)
from analysis.load import agent_order, load_experiment, scenario_order
from analysis.tables import paired_rows, stats_rows, write_csv
from analysis.timing import comparison_rows, compare_experiments, latency_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = "analysis"
DIFF_COLUMNS = ["run_dir", "file", "row", "column", "detailed", "timing"]


def build_timing(runs, agents, scenarios, exp_dir, timing_dir, out):
    """Consistency check against the timing runs, then figure 6 and the comparison table.
    Returns (written paths, excluded timing runs)."""
    checks, diffs = compare_experiments(exp_dir, timing_dir)
    written = [out / "timing_consistency.csv", out / "timing_differences.csv"]
    write_csv(written[0], checks)
    if diffs:
        write_csv(written[1], diffs)
    else:
        written[1].write_text(",".join(DIFF_COLUMNS) + "\n", encoding="utf-8", newline="\n")
    if diffs:
        raise ValueError(f"{len(diffs)} differences between {exp_dir} and {timing_dir} "
                         f"outside the timing columns; see {written[1]}")
    _, timing_runs, excluded = load_experiment(timing_dir)
    written += fig6_latency(timing_runs, agents, scenarios, out)
    timing_latency = latency_rows(timing_runs, agents, scenarios, "timing")
    path = out / "table_latency_timing_vs_detailed.csv"
    write_csv(path, comparison_rows(timing_latency,
                                    latency_rows(runs, agents, scenarios, "detailed")))
    written.append(path)
    return written, excluded, timing_latency


def build(exp_dir, timing_dir=None):
    """Load the experiment and write all outputs; timing outputs only if timing_dir exists.
    Returns (out_dir, written paths, excluded runs, number of runs used)."""
    exp_dir = Path(exp_dir)
    config, runs, excluded = load_experiment(exp_dir)
    agents, scenarios = agent_order(config), scenario_order(config)
    check_registry_names(config)      # colours/families are read from the labels: check them
    out = exp_dir / OUT_DIR
    written = []

    path = out / "table_stats.csv"
    stats = stats_rows(runs, agents, scenarios)
    write_csv(path, stats)
    written.append(path)

    path = out / "table_paired_vs_plain.csv"
    write_csv(path, paired_rows(runs, agents, scenarios))
    written.append(path)

    # Each method against its own base version (analysis/families.py).
    resolved = resolve_families(config)
    outside = agents_outside_families(config)
    path = out / "families.csv"
    write_csv(path, family_rows(resolved, outside))
    written.append(path)
    path = out / "table_paired_vs_family_base.csv"
    family_paired = family_paired_rows(runs, resolved, scenarios)
    write_csv(path, family_paired)
    written.append(path)
    path = out / "table_family_summary.csv"
    write_csv(path, family_summary_rows(stats, family_paired, resolved))
    written.append(path)
    for r in resolved:
        if r.status != "ok":
            print(f"family {r.family.key} ({r.family.member}): {r.status}, {r.note}")
    for label in outside:
        print(f"agent {label}: in no family")

    # H3/H4 are about the ADP versions: plain ADP, its variants and Q-learning only (the other
    # members' agents have their own hypotheses; door_visibility.csv covers every agent).
    adp = [a for a in agents if a in member_labels(resolved, "member3")] or agents
    h3, h4 = h3_rows(runs, adp, scenarios), h4_rows(runs, adp, scenarios)
    for name, rows in (("hypotheses_h3.csv", h3), ("hypotheses_h4.csv", h4)):
        write_csv(out / name, rows)
        written.append(out / name)

    timing_latency = None
    if timing_dir is not None and Path(timing_dir).exists():
        timing_written, timing_excluded, timing_latency = build_timing(
            runs, agents, scenarios, exp_dir, Path(timing_dir), out)
        written += timing_written
        print(f"timing runs {timing_dir}: 0 differences outside the timing columns, "
              f"{len(timing_excluded)} excluded")
        for run_dir, reason in timing_excluded:
            print(f"  excluded timing run {run_dir}: {reason}")
    else:
        print(f"no timing runs at {timing_dir}: figure 6 (timing) not written")

    h1 = h1_rows(runs, config, scenarios)
    h1k = h1_k_rows(runs, config, scenarios, timing_latency)
    if h1:
        for name, rows in (("hypotheses_h1.csv", h1), ("hypotheses_h1_k.csv", h1k)):
            write_csv(out / name, rows)
            written.append(out / name)
    path = out / "hypotheses.md"
    path.write_text(summary_markdown(h3, h4, h1, h1k), encoding="utf-8", newline="\n")
    written.append(path)

    path = out / "door_visibility.csv"
    write_csv(path, door_rows(runs))
    written.append(path)

    written += fig1_change_window(runs, agents, scenarios, out)
    written += fig2_relative_excess(runs, agents, scenarios, out)
    written += fig3_first_episode_cost(runs, agents, scenarios, out)
    written += fig4_recovery(runs, agents, scenarios, out)
    written += fig5_tradeoff(runs, agents, scenarios, out)
    written += fig6_latency_detailed(runs, agents, scenarios, out)
    return out, written, excluded, len(runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", default="core_eval", help="folder name under --results")
    parser.add_argument("--timing-experiment", default=None,
                        help="timing-run folder under --results (default: <experiment>_timing)")
    parser.add_argument("--results", default=str(REPO_ROOT / "results"), help="results root")
    args = parser.parse_args(argv)
    timing = args.timing_experiment or f"{args.experiment}_timing"
    out, written, excluded, n_runs = build(Path(args.results) / args.experiment,
                                           Path(args.results) / timing)
    print(f"{n_runs} runs used, {len(excluded)} excluded")
    for run_dir, reason in excluded:
        print(f"  excluded {run_dir}: {reason}")
    for path in written:
        print(f"wrote {path}")
    return written


if __name__ == "__main__":
    main()
