"""Build every table and figure of one experiment's analysis with one command.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Usage (from the repository root):
    python -m analysis.make_figures --experiment core_eval [--results results]
Reads results/<experiment>/ (never changes it) and writes into results/<experiment>/analysis/:
    table_stats.csv            mean, 95% CI, spread and n_distinct per agent x scenario x metric
    table_paired_vs_plain.csv  per-seed differences against plain ADP, t and bootstrap CIs
    hypotheses_h3.csv          H3 per blocked-route scenario (+ recency ADP, Q-learning)
    hypotheses_h4.csv          H4 per new-shortcut scenario and agent
    hypotheses.md              both verdicts in words, generated from the two CSVs
    door_visibility.csv        new-shortcut runs: door seen/bumped before the change, closest
                               approach after it (why no agent finds the shortcut)
    fig1_change_window_main.png / _all.png + fig1_change_window.csv   cost around the change
    fig2_relative_excess.png + .csv       Phase-2 relative excess cost
    fig3_first_episode_cost.png + .csv    first Phase-2 episode cost, with the oracle
    fig4_recovery.png + table_recovery.csv   recovery (a) steps and (b) episodes; NR shown as such
    fig5_tradeoff.png + .csv              Phase-1 learning cost vs Phase-2 relative excess
    fig6_latency.png + .csv               computation time per step (detailed-logging runs)
Excluded runs (failed or not levelled off in Phase 1) are printed, and never used.
"""

import argparse
from pathlib import Path

from analysis.door_check import door_rows
from analysis.hypotheses import h3_rows, h4_rows, summary_markdown
from analysis.plots import (fig1_change_window, fig2_relative_excess, fig3_first_episode_cost,
                            fig4_recovery, fig5_tradeoff, fig6_latency)
from analysis.load import agent_order, load_experiment, scenario_order
from analysis.tables import paired_rows, stats_rows, write_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = "analysis"


def build(exp_dir):
    """Load the experiment and write all outputs.
    Returns (out_dir, written paths, excluded runs, number of runs used)."""
    exp_dir = Path(exp_dir)
    config, runs, excluded = load_experiment(exp_dir)
    agents, scenarios = agent_order(config), scenario_order(config)
    out = exp_dir / OUT_DIR
    written = []

    path = out / "table_stats.csv"
    write_csv(path, stats_rows(runs, agents, scenarios))
    written.append(path)

    path = out / "table_paired_vs_plain.csv"
    write_csv(path, paired_rows(runs, agents, scenarios))
    written.append(path)

    h3, h4 = h3_rows(runs, agents, scenarios), h4_rows(runs, agents, scenarios)
    for name, rows in (("hypotheses_h3.csv", h3), ("hypotheses_h4.csv", h4)):
        write_csv(out / name, rows)
        written.append(out / name)
    path = out / "hypotheses.md"
    path.write_text(summary_markdown(h3, h4), encoding="utf-8", newline="\n")
    written.append(path)

    path = out / "door_visibility.csv"
    write_csv(path, door_rows(runs))
    written.append(path)

    written += fig1_change_window(runs, agents, scenarios, out)
    written += fig2_relative_excess(runs, agents, scenarios, out)
    written += fig3_first_episode_cost(runs, agents, scenarios, out)
    written += fig4_recovery(runs, agents, scenarios, out)
    written += fig5_tradeoff(runs, agents, scenarios, out)
    written += fig6_latency(runs, agents, scenarios, out)

    return out, written, excluded, len(runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", default="core_eval", help="folder name under --results")
    parser.add_argument("--results", default=str(REPO_ROOT / "results"), help="results root")
    args = parser.parse_args(argv)
    out, written, excluded, n_runs = build(Path(args.results) / args.experiment)
    print(f"{n_runs} runs used, {len(excluded)} excluded")
    for run_dir, reason in excluded:
        print(f"  excluded {run_dir}: {reason}")
    for path in written:
        print(f"wrote {path}")
    return written


if __name__ == "__main__":
    main()
