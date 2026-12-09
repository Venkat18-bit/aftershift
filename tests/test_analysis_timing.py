"""Tests for analysis/timing.py: the detailed-vs-timing consistency check and the latency rows."""

import csv
import json
from pathlib import Path

import pytest

from analysis.load import RunRecord
from analysis.timing import comparison_rows, compare_experiments, latency_rows

RUN = "map2_offices/blocked_route/adp_plain/seed_{}"
SUMMARY = ["agent_label", "schedule", "seed", "run_dir", "recovery_episodes.0.10",
           "latency_phase2.n", "latency_phase2.mean", "learning_cost.wall_time.phase2"]
SEGMENTS = ["agent_label", "schedule", "seed", "segment", "excess_cost_total"]
EPISODES = ["episode", "phase", "total_cost", "steps", "success", "step_time_sum", "step_time_max"]


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_experiment(exp, name, time=0.01, seeds=(0, 1), cost_of=None, recovery="5"):
    """Two runs; `time` sets every timing column, `cost_of(seed, episode)` the episode costs."""
    summary, segments = [], []
    for seed in seeds:
        rd = RUN.format(seed)
        summary.append({"agent_label": "adp_plain", "schedule": "map2_offices_blocked_route",
                        "seed": seed, "run_dir": rd, "recovery_episodes.0.10": recovery,
                        "latency_phase2.n": 3, "latency_phase2.mean": time,
                        "learning_cost.wall_time.phase2": time * 3})
        segments.append({"agent_label": "adp_plain", "schedule": "map2_offices_blocked_route",
                         "seed": seed, "segment": 0, "excess_cost_total": 12.0})
        run_dir = exp.joinpath(*rd.split("/"))
        write_csv(run_dir / "episodes.csv", EPISODES,
                  [{"episode": e, "phase": "phase2", "total_cost": (cost_of or (lambda s, e: 18.0))(seed, e),
                    "steps": 18, "success": 1, "step_time_sum": time * 18, "step_time_max": time}
                   for e in range(3)])
        (run_dir / "settings.json").write_text(json.dumps(
            {"experiment": name, "seed": seed, "tau": 200, "detailed_logging": name == "a",
             "git": {"commit": "abc1234def" if name == "a" else "fff0000aaa", "dirty": False}}))
    write_csv(exp / "summary.csv", SUMMARY, summary)
    write_csv(exp / "segments.csv", SEGMENTS, segments)


def test_identical_apart_from_timing_and_metadata(tmp_path):
    write_experiment(tmp_path / "a", "a", time=0.01)
    write_experiment(tmp_path / "b", "b", time=0.5)          # all timing columns differ
    checks, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    assert diffs == []
    by_file = {c["file"]: c for c in checks}
    assert by_file["summary.csv"]["items_compared"] == 2
    assert by_file["summary.csv"]["columns_compared"] == 6      # 8 minus 2 timing columns
    assert by_file["episodes.csv (rows of all runs)"]["items_compared"] == 6
    assert by_file["git commit (detailed)"]["columns_compared"] == "abc1234"
    assert by_file["git commit (timing)"]["columns_compared"] == "fff0000"


def test_changed_episode_cost_is_reported(tmp_path):
    write_experiment(tmp_path / "a", "a")
    write_experiment(tmp_path / "b", "b",
                     cost_of=lambda s, e: 19.0 if (s, e) == (1, 2) else 18.0)
    _, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    assert diffs == [{"run_dir": RUN.format(1), "file": "episodes.csv", "row": 2,
                      "column": "total_cost", "detailed": "18.0", "timing": "19.0"}]


def test_changed_recovery_is_reported(tmp_path):
    write_experiment(tmp_path / "a", "a")
    write_experiment(tmp_path / "b", "b", recovery="")
    _, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    assert {(d["file"], d["column"]) for d in diffs} == {("summary.csv", "recovery_episodes.0.10")}
    assert len(diffs) == 2                                      # both runs


def _edit_settings(exp, seed, **changes):
    path = exp.joinpath(*RUN.format(seed).split("/")) / "settings.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def test_other_platform_is_counted_but_is_not_a_difference(tmp_path):
    """MCTS/pure MC: detailed runs on macOS, timing runs on Windows; everything else identical."""
    write_experiment(tmp_path / "a", "a")
    write_experiment(tmp_path / "b", "b")
    for seed in (0, 1):
        _edit_settings(tmp_path / "a", seed, environment={"platform": "macOS-27"})
        _edit_settings(tmp_path / "b", seed, environment={"platform": "Windows-11"})
    checks, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    assert diffs == []
    by_file = {c["file"]: c for c in checks}
    env = next(c for f, c in by_file.items() if f.startswith("settings.json environment"))
    assert env["n_differences"] == "2 (not an error)"
    assert by_file["platform (detailed)"]["columns_compared"] == "macOS-27"
    assert by_file["platform (timing)"]["columns_compared"] == "Windows-11"


def test_any_other_settings_difference_still_stops_the_build(tmp_path):
    write_experiment(tmp_path / "a", "a")
    write_experiment(tmp_path / "b", "b")
    _edit_settings(tmp_path / "b", 1, tau=201)
    _, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    assert [(d["file"], d["column"]) for d in diffs] == [("settings.json", "tau")]


def test_missing_run_is_reported(tmp_path):
    write_experiment(tmp_path / "a", "a")
    write_experiment(tmp_path / "b", "b", seeds=(0,))
    _, diffs = compare_experiments(tmp_path / "a", tmp_path / "b")
    runs = [d for d in diffs if d["column"] == "(run)"]
    assert runs == [{"run_dir": RUN.format(1), "file": "summary.csv", "row": "", "column": "(run)",
                     "detailed": "present", "timing": "missing"}]
    assert any(d["column"] == "(segment)" for d in diffs)


def run(seed, n, mean, median, p95, mx):
    summary = {"latency_phase2.n": n, "latency_phase2.mean": mean,
               "latency_phase2.median": median, "latency_phase2.p95": p95,
               "latency_phase2.max": mx}
    return RunRecord(label="adp_plain", agent="adp_plain", map="map2_offices",
                     test="blocked_route", scenario="map2_offices_blocked_route", seed=seed,
                     tau=200, run_dir=Path("x"), summary=summary, rel_excess=0.0,
                     window_costs=None, window_oracle=None, signature=str(seed), detailed=False)


def test_latency_rows_pool_mean_and_max_and_take_seed_medians():
    runs = [run(0, 1, 1.0, 0.1, 0.5, 4.0), run(1, 3, 2.0, 0.3, 0.9, 2.0),
            run(2, 2, 1.5, 0.2, 0.6, 3.0)]
    (row,) = latency_rows(runs, ["adp_plain"], ["map2_offices_blocked_route"], "timing")
    assert row["n_steps"] == 6 and row["n_runs"] == 3
    assert row["mean"] == pytest.approx((1 * 1.0 + 3 * 2.0 + 2 * 1.5) / 6)    # 10/6, not 1.5
    assert row["max"] == 4.0
    assert (row["median_of_run_medians"], row["run_median_min"], row["run_median_max"]) == \
        (0.2, 0.1, 0.3)
    assert (row["median_of_run_p95"], row["run_p95_min"], row["run_p95_max"]) == (0.6, 0.5, 0.9)


def test_comparison_rows_ratio_detailed_over_timing():
    t = latency_rows([run(0, 2, 1.0, 0.1, 0.5, 4.0)], ["adp_plain"],
                     ["map2_offices_blocked_route"], "timing")
    d = latency_rows([run(0, 2, 1.5, 0.1, 1.0, 4.0)], ["adp_plain"],
                     ["map2_offices_blocked_route"], "detailed")
    (row,) = comparison_rows(t, d)
    assert row["mean_ratio"] == 1.5 and row["median_of_run_p95_ratio"] == 2.0
    assert row["max_ratio"] == 1.0
