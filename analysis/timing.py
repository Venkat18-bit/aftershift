"""Timing runs (`runner --timing`, results/<experiment>_timing/): check that they behaved exactly
like the detailed runs, and summarise their per-step computation time (latency).

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Why two experiments. Detailed logging (steps.csv.gz, agent_log.npz) adds about 15% wall time, so
latency for the paper comes from the timing runs, and everything else from the detailed runs. That
split is valid only if both ran the same episodes. At p = 0 the runs are deterministic, so the
same seed must give the same costs, steps, successes and recovery values in both:
compare_experiments checks that, comparing the raw CSV text (exact, not within a tolerance). Only
measured times may differ, and the metadata that names the experiment.

What a timing run keeps about latency (no per-step file): in summary.csv, per run, the Phase-2
latency_phase2.n (steps), .mean, .median, .p95 and .max of total_step_time (time in act() +
observe()). Over the seeds of one agent and scenario, therefore:
  mean    pooled exactly:  sum_i n_i * mean_i / sum_i n_i   (= total time / total steps)
  max     pooled exactly:  max_i max_i
  median  NOT poolable from per-run medians: reported as the median over the seeds of each run's
          median, with the min and max across seeds
  p95     the same: median over the seeds of each run's p95, with min and max
"""

import csv
import json
from pathlib import Path

import numpy as np

from analysis.load import read_summary_csv, run_path
from analysis.tables import group_runs
from logging_utils.run_logger import EPISODES_FILE, SETTINGS_FILE

LATENCY_STATS = ("mean", "median", "p95", "max")
# summary.csv columns that hold measured time; latency_*.n (a step count) is still compared
TIMING_SUMMARY_COLUMNS = ({f"latency_{p}.{s}" for p in ("phase1", "phase2") for s in LATENCY_STATS}
                          | {f"learning_cost.wall_time.{p}" for p in ("phase1", "prechange", "phase2")})
TIMING_EPISODE_COLUMNS = {"step_time_sum", "step_time_max"}     # as TIMING_COLUMNS in test_cli.py
SETTINGS_METADATA = {"experiment", "git", "detailed_logging"}   # name the run, not its behaviour
# Where a run was made (OS, Python and NumPy versions). Not behaviour: any effect of the machine
# would show in the compared summary, segment and episode values. Differences are still counted,
# in their own row of timing_consistency.csv, but do not stop the build. (Needed since the MCTS /
# pure MC detailed runs were made on macOS and their timing runs on Windows; member2_notes.md.)
SETTINGS_ENVIRONMENT = {"environment"}
SEGMENT_KEY = ("agent_label", "schedule", "seed", "segment")


def _read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _compare_row(diffs, run_dir, file, row, a, b, skip):
    """Append one difference per column (outside `skip`) whose text differs between a and b."""
    for col in sorted((set(a) | set(b)) - skip):
        if a.get(col) != b.get(col):
            diffs.append({"run_dir": run_dir, "file": file, "row": row, "column": col,
                          "detailed": a.get(col), "timing": b.get(col)})


def compare_experiments(detailed_dir, timing_dir):
    """Compare every run of two experiments made from the same config.
    Returns (checks, differences):
      checks       one row per file kind: items compared, columns compared, n_differences
      differences  one row per mismatch: run_dir, file, row, column, detailed, timing
    Timing columns and settings metadata are left out; everything else must match exactly."""
    detailed_dir, timing_dir = Path(detailed_dir), Path(timing_dir)
    checks, diffs = [], []

    def check(file, items, columns, before):
        checks.append({"file": file, "items_compared": items, "columns_compared": columns,
                       "n_differences": len(diffs) - before})

    # summary.csv: one row per run, matched by run_dir
    sa = {r["run_dir"]: r for r in read_summary_csv(detailed_dir)}
    sb = {r["run_dir"]: r for r in read_summary_csv(timing_dir)}
    before = len(diffs)
    for run_dir in sorted(set(sa) ^ set(sb)):
        diffs.append({"run_dir": run_dir, "file": "summary.csv", "row": "", "column": "(run)",
                      "detailed": "present" if run_dir in sa else "missing",
                      "timing": "present" if run_dir in sb else "missing"})
    common = sorted(set(sa) & set(sb))
    for run_dir in common:
        _compare_row(diffs, run_dir, "summary.csv", "", sa[run_dir], sb[run_dir],
                     TIMING_SUMMARY_COLUMNS)
    n_cols = len(set(next(iter(sa.values()), {})) - TIMING_SUMMARY_COLUMNS)
    check("summary.csv", len(common), n_cols, before)

    # segments.csv: one row per run and segment
    key = lambda r: tuple(r[k] for k in SEGMENT_KEY)      # noqa: E731
    ga = {key(r): r for r in _read_rows(detailed_dir / "segments.csv")}
    gb = {key(r): r for r in _read_rows(timing_dir / "segments.csv")}
    before = len(diffs)
    for k in sorted(set(ga) ^ set(gb)):
        diffs.append({"run_dir": "/".join(k), "file": "segments.csv", "row": "",
                      "column": "(segment)", "detailed": "present" if k in ga else "missing",
                      "timing": "present" if k in gb else "missing"})
    for k in sorted(set(ga) & set(gb)):
        _compare_row(diffs, "/".join(k), "segments.csv", k[-1], ga[k], gb[k], set())
    check("segments.csv", len(set(ga) & set(gb)), len(next(iter(ga.values()), {})), before)

    # each run's episodes.csv, row by row, and settings.json
    before, n_rows, ep_cols = len(diffs), 0, 0
    commits = {"detailed": set(), "timing": set()}
    settings_diffs = []          # kept apart so they are counted under settings.json
    environments = {"detailed": set(), "timing": set()}
    n_environment_diffs = 0
    for run_dir in common:
        da, db = run_path(detailed_dir, run_dir), run_path(timing_dir, run_dir)
        ea, eb = _read_rows(da / EPISODES_FILE), _read_rows(db / EPISODES_FILE)
        if len(ea) != len(eb):
            diffs.append({"run_dir": run_dir, "file": EPISODES_FILE, "row": "",
                          "column": "(rows)", "detailed": len(ea), "timing": len(eb)})
        for i, (a, b) in enumerate(zip(ea, eb)):
            _compare_row(diffs, run_dir, EPISODES_FILE, i, a, b, TIMING_EPISODE_COLUMNS)
        n_rows += min(len(ea), len(eb))
        if ea and not ep_cols:
            ep_cols = len(set(ea[0]) - TIMING_EPISODE_COLUMNS)
        ta = json.loads((da / SETTINGS_FILE).read_text(encoding="utf-8"))
        tb = json.loads((db / SETTINGS_FILE).read_text(encoding="utf-8"))
        for side, t in (("detailed", ta), ("timing", tb)):
            git = t.get("git") or {}
            commits[side].add(f"{git.get('commit', '?')[:7]}{' (dirty)' if git.get('dirty') else ''}")
        for side, t in (("detailed", ta), ("timing", tb)):
            environments[side].add((t.get("environment") or {}).get("platform", "?"))
        n_environment_diffs += any(ta.get(k) != tb.get(k) for k in SETTINGS_ENVIRONMENT)
        for k in sorted((set(ta) | set(tb)) - SETTINGS_METADATA - SETTINGS_ENVIRONMENT):
            if ta.get(k) != tb.get(k):
                settings_diffs.append({"run_dir": run_dir, "file": SETTINGS_FILE, "row": "",
                                       "column": k, "detailed": json.dumps(ta.get(k)),
                                       "timing": json.dumps(tb.get(k))})
    check(f"{EPISODES_FILE} (rows of all runs)", n_rows, ep_cols, before)
    settings_before = len(diffs)
    diffs.extend(settings_diffs)
    check(SETTINGS_FILE, len(common), "all keys except " + ", ".join(
        sorted(SETTINGS_METADATA | SETTINGS_ENVIRONMENT)), settings_before)
    checks.append({"file": f"{SETTINGS_FILE} environment (where the run was made; reported, "
                           "not a behaviour difference)", "items_compared": len(common),
                   "columns_compared": "environment",
                   "n_differences": f"{n_environment_diffs} (not an error)"})
    for side in ("detailed", "timing"):
        checks.append({"file": f"git commit ({side})", "items_compared": "",
                       "columns_compared": ";".join(sorted(commits[side])), "n_differences": ""})
        checks.append({"file": f"platform ({side})", "items_compared": "",
                       "columns_compared": ";".join(sorted(environments[side])),
                       "n_differences": ""})
    return checks, diffs


def latency_rows(runs, agents, scenarios, source):
    """Phase-2 latency per scenario and agent from each run's summary (see the module docstring
    for which statistics are pooled exactly and which are medians over the seeds)."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        for label in agents:
            group = groups.get((scenario, label))
            if not group:
                continue
            s = [r.summary for r in group]
            n = np.array([x["latency_phase2.n"] for x in s], dtype=float)
            mean = np.array([x["latency_phase2.mean"] for x in s], dtype=float)
            med = np.array([x["latency_phase2.median"] for x in s], dtype=float)
            p95 = np.array([x["latency_phase2.p95"] for x in s], dtype=float)
            mx = np.array([x["latency_phase2.max"] for x in s], dtype=float)
            rows.append({"source": source, "scenario": scenario, "map": group[0].map,
                         "test": group[0].test, "agent": label, "n_runs": len(group),
                         "n_steps": int(n.sum()),
                         "mean": float((n * mean).sum() / n.sum()),
                         "median_of_run_medians": float(np.median(med)),
                         "run_median_min": float(med.min()), "run_median_max": float(med.max()),
                         "median_of_run_p95": float(np.median(p95)),
                         "run_p95_min": float(p95.min()), "run_p95_max": float(p95.max()),
                         "max": float(mx.max())})
    return rows


def comparison_rows(timing, detailed):
    """table_latency_timing_vs_detailed.csv: the same statistics from both experiments side by
    side, with the ratio detailed / timing (above 1: detailed logging made the step slower)."""
    by_key = {(r["scenario"], r["agent"]): r for r in detailed}
    rows = []
    for t in timing:
        d = by_key.get((t["scenario"], t["agent"]))
        if d is None:
            continue
        row = {"scenario": t["scenario"], "map": t["map"], "test": t["test"], "agent": t["agent"]}
        for stat in ("mean", "median_of_run_medians", "median_of_run_p95", "max"):
            row[f"{stat}_timing"] = t[stat]
            row[f"{stat}_detailed"] = d[stat]
            row[f"{stat}_ratio"] = d[stat] / t[stat] if t[stat] else None
        rows.append(row)
    return rows
