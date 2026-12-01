"""Build every table and figure of one experiment's analysis with one command.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Usage (from the repository root):
    python -m analysis.make_figures --experiment core_eval [--results results]
Reads results/<experiment>/ (never changes it) and writes into results/<experiment>/analysis/:
    table_stats.csv            mean, 95% CI, spread and n_distinct per agent x scenario x metric
    table_paired_vs_plain.csv  per-seed differences against plain ADP, t and bootstrap CIs
(Hypotheses and figures are added in later steps.)
Excluded runs (failed or not levelled off in Phase 1) are printed, and never used.
"""

import argparse
from pathlib import Path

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
