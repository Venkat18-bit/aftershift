"""Tuning selection: read results/<experiment>/summary.csv and print, for each method, the table of
its tuned values and the value chosen by the rule fixed in advance.

Owner: Vaenkatakrishnan Srinivasan (Member 3)
Rule (paper/notes/member3_experiments_notes.md, section "Tuning", written before any tuning run):
  1. Reject a value if any of its runs did not converge in Phase 1 (phase1.converged false),
     failed (status error), or is missing (fewer than schedules x seeds runs).
  2. Among the values left, choose the lowest mean RELATIVE Phase-2 excess, where for one run
         rel = phase2.excess_cost_total / (oracle cost after the change x phase2.episodes)
     and the mean is over all runs of that value. Dividing by the oracle cost makes every
     scenario count equally (oracle costs after the change range from 6 to 36).
  3. Ties (means within 1e-9) go to the smaller value.
  4. If every value is rejected, nothing is chosen.
  5. Recency-weighted ADP: N_e is chosen first at decay 0.95; then decay 0.95 vs 0.99 is
     compared at that N_e with the same rule.
Reported for reference only: std of rel, mean raw Phase-2 excess, mean Phase-1 total cost,
converged runs k/n.

Development seeds only: the script stops with an error if summary.csv or config.json contains any
seed outside DEV_SEEDS, so it can never be used to tune on evaluation seeds.

Oracle cost after the change: summary.csv has no oracle column, but excess = cost - oracle for
every episode, so oracle = first_phase2_episode.cost - first_phase2_episode.excess_cost. This is
exact. It is the oracle for the whole of Phase 2 only when the doors change once, so only the
single-change core tests (blocked_route, new_shortcut) are accepted.

Usage (from the repository root):
    python -m analysis.select_tuning --experiment tune_dev [--results results]
Only the Python standard library is used (csv, json, statistics, pathlib).
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from sim.schedules import DEV_SEEDS, SEED_SETS

REPO_ROOT = Path(__file__).resolve().parents[1]
SINGLE_CHANGE_TESTS = {"blocked_route", "new_shortcut"}
TIE_TOL = 1e-9

# The groups compared, fixed in advance (same order as the grid in the notes).
#   agent   -- registry name of the method (column "agent" / config "agent")
#   vary    -- the tuned parameter
#   values  -- the grid of that parameter (smaller first; ties go to the earlier one)
#   fixed   -- parameters every run of the group must have
#   fixed_from -- parameter whose value is the CHOICE of an earlier group (stage 2 of recency)
SELECTIONS = [
    {"name": "ADP plain", "agent": "adp_plain", "vary": "n_e", "values": [1, 3, 5],
     "fixed": {}},
    {"name": "ADP door-memory", "agent": "adp_door_memory", "vary": "n_e", "values": [1, 3, 5],
     "fixed": {}},
    {"name": "ADP recency, N_e", "agent": "adp_recency", "vary": "n_e", "values": [1, 3, 5],
     "fixed": {"decay": 0.95}},
    {"name": "ADP recency, decay", "agent": "adp_recency", "vary": "decay",
     "values": [0.95, 0.99], "fixed": {}, "fixed_from": {"n_e": "ADP recency, N_e"}},
    {"name": "Q-learning plain", "agent": "qlearning_plain", "vary": "alpha",
     "values": [0.2, 0.5, 1.0], "fixed": {"n_e": 1}},
]


# ---------- reading ----------

def _to_bool(text):
    """summary.csv writes Python booleans as 'True'/'False' and None as ''."""
    return text.strip().lower() in ("true", "1")


def load_experiment(exp_dir):
    """Read config.json and summary.csv of one experiment folder.

    Returns (config, runs): runs is a list of dicts, one per summary.csv row, with the run's agent
    params attached (looked up by label in config.json; summary.csv has no params).
    Stops with ValueError on any seed outside DEV_SEEDS (rows or config)."""
    exp_dir = Path(exp_dir)
    with (exp_dir / "config.json").open(encoding="utf-8") as f:
        config = json.load(f)
    with (exp_dir / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    # Guard: development seeds only, checked before anything else is read from the rows.
    config_seeds = config.get("seeds", [])
    if config.get("seed_set", "dev") != "dev":
        raise ValueError(f"config seed_set is {config['seed_set']!r}; tuning uses dev seeds only")
    bad = sorted({int(s) for s in config_seeds} - set(DEV_SEEDS)
                 | {int(r["seed"]) for r in rows} - set(DEV_SEEDS))
    if bad:
        raise ValueError(f"seeds {bad} are not development seeds; tuning uses DEV_SEEDS only")

    params_by_label = {a.get("label", a["agent"]): a.get("params", {}) for a in config["agents"]}
    runs = []
    for r in rows:
        run = dict(r)
        run["params"] = params_by_label.get(r["agent_label"])
        runs.append(run)
    return config, runs


def expected_runs(config):
    """Runs per tuned value: every schedule x every seed of the config."""
    seeds = config["seeds"] if "seeds" in config else SEED_SETS[config["seed_set"]]
    return len(config["schedules"]) * len(seeds)


# ---------- one run ----------

def relative_excess(run):
    """rel = Phase-2 total excess / (oracle cost after the change x Phase-2 episodes).

    oracle after the change = cost - excess of the first Phase-2 episode (excess = cost - oracle).
    With one door change the oracle is the same for every Phase-2 episode, so the denominator is
    the oracle's total cost over Phase 2 and rel is "extra cost as a fraction of the best possible"."""
    if run.get("test") not in SINGLE_CHANGE_TESTS:
        raise ValueError(f"test {run.get('test')!r} has more than one door change; relative excess "
                         f"needs one of {sorted(SINGLE_CHANGE_TESTS)}")
    oracle = float(run["first_phase2_episode.cost"]) - float(run["first_phase2_episode.excess_cost"])
    if oracle <= 0:
        raise ValueError(f"oracle cost {oracle} <= 0 in run {run.get('run_dir')}")
    return float(run["phase2.excess_cost_total"]) / (oracle * int(run["phase2.episodes"]))


# ---------- one group ----------

def _matches(params, fixed):
    return params is not None and all(params.get(k) == v for k, v in fixed.items())


def summarise_value(runs, n_expected):
    """Row of the table for one tuned value. `runs` = all summary rows of that value."""
    ok = [r for r in runs if r["status"] == "ok"]
    failed = len(runs) - len(ok)
    not_converged = sum(1 for r in ok if not _to_bool(r.get("phase1.converged", "")))
    missing = max(0, n_expected - len(runs))
    rel = [relative_excess(r) for r in ok]
    raw = [float(r["phase2.excess_cost_total"]) for r in ok]
    p1 = [float(r["phase1.total_cost"]) for r in ok]
    reasons = []                                   # rule 1
    if not_converged:
        reasons.append(f"{not_converged} not converged")
    if failed:
        reasons.append(f"{failed} failed")
    if missing:
        reasons.append(f"{missing} missing")
    return {
        "runs": len(ok),
        "converged": len(ok) - not_converged,
        "rel_mean": statistics.mean(rel) if rel else None,
        "rel_std": statistics.stdev(rel) if len(rel) > 1 else None,
        "raw_mean": statistics.mean(raw) if raw else None,
        "p1_cost_mean": statistics.mean(p1) if p1 else None,
        "rejected": reasons,
    }


def select(table):
    """Rules 2-4. `table` = [(value, summary row)] in grid order (smaller value first).
    Returns the chosen value, or None if every value is rejected."""
    best_value, best_mean = None, None
    for value, row in table:
        if row["rejected"]:
            continue
        # Strictly lower by more than the tolerance: an (almost) equal mean keeps the earlier,
        # smaller value (rule 3).
        if best_mean is None or row["rel_mean"] < best_mean - TIE_TOL:
            best_value, best_mean = value, row["rel_mean"]
    return best_value


def run_selection(config, runs, selections=SELECTIONS):
    """Apply the rule to every group. Returns a list of results, one per group:
    {"name", "vary", "fixed", "table": [(value, row)], "chosen", "skipped": reason or None}."""
    n_expected = expected_runs(config)
    chosen = {}
    results = []
    for sel in selections:
        fixed = dict(sel["fixed"])
        skipped = None
        for param, group_name in sel.get("fixed_from", {}).items():
            if chosen.get(group_name) is None:
                skipped = f"needs the choice of '{group_name}', which has none"
            fixed[param] = chosen.get(group_name)
        group = [r for r in runs if r["agent"] == sel["agent"] and _matches(r["params"], fixed)]
        table = []
        if skipped is None:
            not_run = []
            for v in sel["values"]:
                value_runs = [r for r in group if r["params"].get(sel["vary"]) == v]
                if not value_runs:          # no row at all, ok or failed: never started
                    not_run.append(v)
                table.append((v, summarise_value(value_runs, n_expected)))
            if not_run:
                # A value with NO rows has not been run (e.g. stage 2 before it is started);
                # choosing among the others would silently shrink the grid. Partly missing runs
                # are rule 1 (rejected) instead.
                skipped = f"{sel['vary']} = {not_run} not run yet"
        result = {"name": sel["name"], "vary": sel["vary"], "fixed": fixed, "table": table,
                  "chosen": None if skipped else select(table), "skipped": skipped}
        chosen[sel["name"]] = result["chosen"]
        results.append(result)
    return results


# ---------- printing ----------

def _fmt(x, spec):
    return "" if x is None else format(x, spec)


def format_results(results, n_expected):
    """Markdown tables (paste straight into the notes)."""
    lines = []
    for res in results:
        fixed = ", ".join(f"{k} = {v}" for k, v in res["fixed"].items())
        lines.append(f"### {res['name']}: {res['vary']}" + (f" ({fixed})" if fixed else ""))
        lines.append("")
        if res["skipped"]:
            lines.append(f"Skipped: {res['skipped']}.")
            lines.append("")
            continue
        lines.append(f"| {res['vary']} | runs | converged | mean rel. excess | std rel. excess "
                     "| mean raw Phase-2 excess | mean Phase-1 cost | decision |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for value, row in res["table"]:
            if row["rejected"]:
                decision = "rejected: " + ", ".join(row["rejected"])
            elif value == res["chosen"]:
                decision = "**chosen**"
            else:
                decision = ""
            lines.append(f"| {value} | {row['runs']}/{n_expected} | {row['converged']}/{n_expected} "
                         f"| {_fmt(row['rel_mean'], '.4f')} | {_fmt(row['rel_std'], '.4f')} "
                         f"| {_fmt(row['raw_mean'], '.1f')} | {_fmt(row['p1_cost_mean'], '.0f')} "
                         f"| {decision} |")
        lines.append("")
        lines.append(f"Chosen: {res['vary']} = {res['chosen']}" if res["chosen"] is not None
                     else "Chosen: none (every value rejected; keep the placeholder and raise it "
                          "with the team)")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", default="tune_dev", help="folder name under --results")
    parser.add_argument("--results", default=str(REPO_ROOT / "results"), help="results root")
    args = parser.parse_args(argv)
    exp_dir = Path(args.results) / args.experiment
    config, runs = load_experiment(exp_dir)
    results = run_selection(config, runs)
    print(f"Tuning selection for {exp_dir} (development seeds only)\n")
    print(format_results(results, expected_runs(config)))
    return results


if __name__ == "__main__":
    main()
