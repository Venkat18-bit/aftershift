"""Tests for the sweep / command line of experiments/runner.py, and reproducibility:
the same config and seed give identical logs (timing columns aside), also across processes with
different Python hash seeds and with parallel workers."""

import csv
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.runner import load_config, main, make_jobs
from logging_utils.run_logger import STEPS_FILE, read_episodes, read_settings, read_steps
from sim.schedules import DEV_SEEDS, EVAL_SEEDS, SCHEDULES_DIR

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "experiments" / "configs"
TIMING_COLUMNS = {"total_step_time", "step_time_sum", "step_time_max"}


def write_config(tmp_path, **overrides):
    """A tiny config: two seeds, ADP and Q-learning, no slips. Seeds outside EVAL_SEEDS/DEV_SEEDS,
    so a short max_extra is allowed (a seed set needs max_extra >= 9 for distinct tau values).
    SLIPS (below) is the variant with slips, where the simulator's seed matters; it runs
    Q-learning only, because ADP plain with slips timed out in every episode in a check run
    (900 steps each, ~28 s per episode) -- far too slow for a unit test."""
    cfg = {
        "name": "tiny",
        "seeds": [1000, 1001],
        "slip_prob": 0.0,
        "phase1": {"mode": "fixed", "episodes": 4},
        "phase2_episodes": 3,
        "max_extra": 3,
        "schedules": [str(SCHEDULES_DIR / "map3_deadends_new_shortcut.json")],
        "agents": [
            {"label": "adp_plain", "agent": "adp_plain", "params": {"n_e": 1}},
            {"label": "q", "agent": "qlearning_plain", "params": {"n_e": 1}},
        ],
    }
    cfg.update(overrides)
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


SLIPS = {"slip_prob": 0.1, "agents": [{"label": "q", "agent": "qlearning_plain", "params": {"n_e": 1}}]}


def run_dirs(out):
    return sorted(p.parent for p in Path(out).rglob("settings.json"))


def without_timing(rows):
    return [{k: v for k, v in r.items() if k not in TIMING_COLUMNS} for r in rows]


def assert_same_runs(out_a, out_b):
    dirs_a, dirs_b = run_dirs(out_a), run_dirs(out_b)
    assert [d.relative_to(out_a) for d in dirs_a] == [d.relative_to(out_b) for d in dirs_b]
    assert dirs_a
    for a, b in zip(dirs_a, dirs_b):
        assert without_timing(read_episodes(a)) == without_timing(read_episodes(b)), a
        assert without_timing(read_steps(a)) == without_timing(read_steps(b)), a
        sa, sb = read_settings(a), read_settings(b)
        assert sa["tau"] == sb["tau"] and sa["derived_seeds"] == sb["derived_seeds"]


# ---------- the shipped configs ----------

def test_core_configs_have_the_agreed_agents_and_seeds():
    ev, dev = load_config(CONFIGS / "core_eval.json"), load_config(CONFIGS / "core_dev.json")
    member1 = ["astar_replan", "lrta_manhattan", "lrta_zero",
               "lss_lrta_k10", "lss_lrta_k30", "lss_lrta_k100"]
    member2 = ["mcts", "pure_mc"]
    assert [a["label"] for a in ev["agents"]] == ["adp_plain", "adp_door_memory",
                                                  "adp_recency_0.95", "qlearning_plain"] + member1 + member2
    assert [a["label"] for a in dev["agents"]] == ["adp_plain", "adp_door_memory",
                                                   "adp_recency_0.95", "adp_recency_0.99",
                                                   "qlearning_plain"] + member1 + member2
    assert ev["schedules"] == dev["schedules"] and len(ev["schedules"]) == 6
    jobs_ev, jobs_dev = make_jobs(ev, "out"), make_jobs(dev, "out")
    assert len(jobs_ev) == 12 * 6 * 10 and len(jobs_dev) == 13 * 6 * 10
    assert {j["seed"] for j in jobs_ev} == set(EVAL_SEEDS)
    assert {j["seed"] for j in jobs_dev} == set(DEV_SEEDS)
    for name in ("smoke.json", "repeated_eval.json"):
        assert make_jobs(load_config(CONFIGS / name), "out")


def test_config_validation(tmp_path):
    bad = [
        {"seed_set": "eval"},                                     # both seeds and seed_set
        {"agents": [{"agent": "adp_plain"}, {"agent": "adp_plain"}]},   # duplicate labels
        {"phase_one": {}},                                        # unknown key
    ]
    for override in bad:
        with pytest.raises(ValueError):
            load_config(write_config(tmp_path, **override))


def test_only_filter_and_list(tmp_path, capsys):
    cfg = load_config(write_config(tmp_path))
    jobs = make_jobs(cfg, "out", only={"agent": "q", "seed": "1001"})
    assert [(j["label"], j["seed"]) for j in jobs] == [("q", 1001)]
    assert main(["--config", str(write_config(tmp_path)), "--list"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 4


# ---------- end to end ----------

def test_cli_end_to_end_with_workers(tmp_path):
    out = tmp_path / "res"
    assert main(["--config", str(write_config(tmp_path)), "--out", str(out), "--workers", "2"]) == 0
    exp = out / "tiny"
    with (exp / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["agent_label"], r["seed"]) for r in rows] == [("adp_plain", "1000"), ("adp_plain", "1001"),
                                                            ("q", "1000"), ("q", "1001")]   # job order
    assert all(r["status"] == "ok" for r in rows)
    assert (exp / "segments.csv").exists() and (exp / "config.json").exists()
    d = exp / "map3_deadends" / "new_shortcut" / "adp_plain" / "seed_1001"
    for name in ("settings.json", "episodes.csv", "steps.csv.gz", "agent_log.npz", "summary.json"):
        assert (d / name).exists(), name
    s = read_settings(d)
    assert s["experiment"] == "tiny" and s["agent_label"] == "adp_plain" and s["seed_set"] == "custom"
    assert s["status"] == "complete" and s["tau"] == 4 + s["tau_extra"]


def test_partial_rerun_keeps_other_runs_in_tables(tmp_path):
    """Rerunning one run with --only (or a teammate adding an agent later) must not drop the
    other runs from summary.csv: the tables are rebuilt from every run folder."""
    path, out = write_config(tmp_path, **SLIPS), tmp_path / "res"
    main(["--config", str(path), "--out", str(out)])
    main(["--config", str(path), "--out", str(out), "--only", "seed=1001"])
    with (out / "tiny" / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["agent_label"], r["seed"], r["status"]) for r in rows] == [("q", "1000", "ok"),
                                                                       ("q", "1001", "ok")]
    assert rows[1]["run_dir"] == "map3_deadends/new_shortcut/q/seed_1001"


def test_timing_mode_goes_to_separate_folder_without_detail(tmp_path):
    out = tmp_path / "res"
    assert main(["--config", str(write_config(tmp_path)), "--out", str(out), "--timing",
                 "--only", "agent=q"]) == 0
    dirs = run_dirs(out / "tiny_timing")
    assert len(dirs) == 2 and not (out / "tiny").exists()
    assert all(not (d / STEPS_FILE).exists() for d in dirs)
    assert all(read_settings(d)["detailed_logging"] is False for d in dirs)


def test_failed_run_is_recorded_and_others_continue(tmp_path, capsys):
    path = write_config(tmp_path, agents=[
        {"label": "broken", "agent": "adp_recency", "params": {"n_e": 1}},     # no decay -> error
        {"label": "q", "agent": "qlearning_plain", "params": {"n_e": 1}},
    ])
    out = tmp_path / "res"
    assert main(["--config", str(path), "--out", str(out)]) == 1
    with (out / "tiny" / "summary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["error", "error", "ok", "ok"]
    assert "decay" in rows[0]["error"]
    assert "failed" in capsys.readouterr().out


# ---------- reproducibility ----------

@pytest.mark.parametrize("variant", [{}, SLIPS], ids=["no_slips_adp_q", "slips_q"])
def test_same_seed_gives_identical_logs_sequential_vs_parallel(tmp_path, variant):
    path = write_config(tmp_path, **variant)
    main(["--config", str(path), "--out", str(tmp_path / "a")])
    main(["--config", str(path), "--out", str(tmp_path / "b"), "--workers", "2"])
    assert_same_runs(tmp_path / "a" / "tiny", tmp_path / "b" / "tiny")


@pytest.mark.parametrize("variant", [{}, SLIPS], ids=["no_slips_adp_q", "slips_q"])
def test_same_seed_gives_identical_logs_across_processes_and_hash_seeds(tmp_path, variant):
    """Two separate Python processes with different string-hash seeds (PYTHONHASHSEED), the way
    a teammate's machine would differ: identical episodes and steps."""
    path = write_config(tmp_path, **variant)
    for name, hash_seed in (("a", "1"), ("b", "2")):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        subprocess.run([sys.executable, "-m", "experiments.runner", "--config", str(path),
                        "--out", str(tmp_path / name)], cwd=REPO, env=env, check=True,
                       capture_output=True)
    assert_same_runs(tmp_path / "a" / "tiny", tmp_path / "b" / "tiny")


def test_different_seeds_give_different_runs(tmp_path):
    main(["--config", str(write_config(tmp_path, **SLIPS)), "--out", str(tmp_path / "r")])
    d0, d1 = run_dirs(tmp_path / "r" / "tiny")
    assert read_settings(d0)["derived_seeds"] != read_settings(d1)["derived_seeds"]
    with gzip.open(d0 / STEPS_FILE, "rt") as f0, gzip.open(d1 / STEPS_FILE, "rt") as f1:
        assert f0.read() != f1.read()
