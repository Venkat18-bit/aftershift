"""Choose MCTS's exploration constant C from the tune_dev_mcts runs (development seeds only).

Applies the team's tuning rule unchanged (analysis/select_tuning.py, rule in
paper/notes/member3_experiments_notes.md, 'Tuning'); only the group differs: MCTS, tuned C in
{1, 10, 100}, fixed 1000 simulations per move. Usage:
    python -m experiments.select_mcts_tuning [--results results]
"""

import argparse
from pathlib import Path

from analysis.select_tuning import REPO_ROOT, expected_runs, format_results, load_experiment, run_selection

MCTS_SELECTION = [
    {"name": "MCTS", "agent": "mcts", "vary": "c", "values": [1.0, 10.0, 100.0],
     "fixed": {"n_simulations": 1000}},
    {"name": "Pure Monte Carlo (reference, nothing tuned)", "agent": "pure_mc", "vary": "n_simulations",
     "values": [1000], "fixed": {}},
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=str(REPO_ROOT / "results"), help="results root")
    args = parser.parse_args(argv)
    config, runs = load_experiment(Path(args.results) / "tune_dev_mcts")
    results = run_selection(config, runs, MCTS_SELECTION)
    print(format_results(results, expected_runs(config)))
    return results


if __name__ == "__main__":
    main()
