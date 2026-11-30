"""Tests for logging_utils/run_logger.py: every file is written and reads back exactly."""

import gzip
import json
import shutil
import subprocess

import numpy as np
import pytest

from logging_utils.run_logger import (
    AGENT_LOG_FILE, EPISODE_COLUMNS, STEP_COLUMNS, STEPS_FILE, RunLogger, _git_info, decode_doors,
    encode_doors, read_agent_log, read_episodes, read_settings, read_steps, read_summary,
    run_dir_for,
)

STEP = {
    "episode": 0, "phase": "phase1", "step": 0, "row": 7, "col": 1, "action": "right",
    "new_row": 7, "new_col": 2, "blocked": "", "slipped": False,
    "observation": {"B": False, "A": True}, "at_goal": False, "cost": 1.0,
    "total_step_time": 1.2345678901234567e-05,
}
BLOCKED_STEP = dict(STEP, step=1, row=7, col=2, new_row=7, new_col=2, blocked="door",
                    observation={}, cost=2.0, total_step_time=3.0e-06)
EPISODES = [
    {"episode": 0, "phase": "phase1", "phase2_episode": None, "doors": {"A": True, "B": False},
     "success": True, "total_cost": 20.0, "steps": 19, "blocked_wall": 0, "blocked_door": 1,
     "oracle_cost": 18.0, "excess_cost": 2.0, "step_time_sum": 0.001, "step_time_max": 0.0002},
    {"episode": 1, "phase": "phase2", "phase2_episode": 0, "doors": {"A": False, "B": False},
     "success": False, "total_cost": 906.0, "steps": 900, "blocked_wall": 3, "blocked_door": 3,
     "oracle_cost": 36.0, "excess_cost": 870.0, "step_time_sum": 0.5, "step_time_max": 0.01},
]
AGENT_LOG = {"vi_runs": 12, "total_sweeps": 340, "n_sa_mean": 2.5,
             "total_step_time": np.array([1e-5, 2e-5, 3e-5])}


def write_run(run_dir, detailed=True):
    with RunLogger(run_dir, detailed=detailed) as log:
        log.write_settings({"map": "map2_offices", "seed": 3, "tau": 15, "start": (7, 1),
                            "agent": {"name": "fake", "params": {"n_e": np.int64(1)}}})
        log.log_step(STEP)
        log.log_step(BLOCKED_STEP)
        for ep in EPISODES:
            log.log_episode(ep)
            log.add_episode_snapshot(AGENT_LOG)
        log.add_agent_log("p1", AGENT_LOG)
        log.add_agent_log("end", dict(AGENT_LOG, vi_runs=20))
        log.write_summary({"first_phase2_cost": 906.0, "recovery_episodes": {"0.1": None}})


def test_door_encoding_round_trip():
    assert encode_doors({"B": False, "A": True}) == "A=1;B=0"
    assert decode_doors("A=1;B=0") == {"A": True, "B": False}
    assert encode_doors({}) == "" and decode_doors("") == {}


def test_run_dir_layout(tmp_path):
    d = run_dir_for(tmp_path, "core", "map2_offices", "blocked_route", "adp_plain", 3)
    assert d == tmp_path / "core" / "map2_offices" / "blocked_route" / "adp_plain" / "seed_3"


def test_all_files_written_and_reload_exactly(tmp_path):
    write_run(tmp_path)

    settings = read_settings(tmp_path)
    assert settings["map"] == "map2_offices" and settings["tau"] == 15
    assert settings["start"] == [7, 1]                     # tuples become JSON lists
    assert settings["agent"]["params"]["n_e"] == 1         # numpy ints are written as ints
    assert settings["detailed_logging"] is True
    assert set(settings["git"]) == {"commit", "dirty"}
    assert "python" in settings["environment"]

    steps = read_steps(tmp_path)
    assert len(steps) == 2 and list(steps[0]) == list(STEP_COLUMNS)
    assert steps[0]["observation"] == "A=1;B=0"
    assert steps[0]["total_step_time"] == STEP["total_step_time"]   # exact float round trip
    assert steps[1]["blocked"] == "door" and steps[1]["observation"] == ""
    assert steps[1]["cost"] == 2.0 and steps[1]["slipped"] is False

    episodes = read_episodes(tmp_path)
    assert list(episodes[0]) == list(EPISODE_COLUMNS)
    for got, want in zip(episodes, EPISODES):
        assert got == dict(want, doors=encode_doors(want["doors"]))
    assert episodes[0]["phase2_episode"] is None and episodes[1]["phase2_episode"] == 0

    agent = read_agent_log(tmp_path)
    assert agent["p1_vi_runs"] == 12 and agent["end_vi_runs"] == 20
    np.testing.assert_array_equal(agent["p1_total_step_time"], AGENT_LOG["total_step_time"])
    np.testing.assert_array_equal(agent["ep_total_sweeps"], [340, 340])
    assert "ep_total_step_time" not in agent              # arrays are not per-episode snapshots

    assert read_summary(tmp_path) == {"first_phase2_cost": 906.0, "recovery_episodes": {"0.1": None}}


def test_timing_mode_writes_no_steps_or_agent_log(tmp_path):
    write_run(tmp_path, detailed=False)
    assert not (tmp_path / STEPS_FILE).exists()
    assert not (tmp_path / AGENT_LOG_FILE).exists()
    assert len(read_episodes(tmp_path)) == 2
    assert read_settings(tmp_path)["detailed_logging"] is False
    assert read_summary(tmp_path)["first_phase2_cost"] == 906.0


def test_identical_runs_give_identical_bytes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_run(a)
    write_run(b)
    for name in ("episodes.csv", "steps.csv.gz", "summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_rerun_in_same_folder_replaces_old_files(tmp_path):
    write_run(tmp_path)
    write_run(tmp_path, detailed=False)                    # a timing rerun into the same folder
    assert not (tmp_path / STEPS_FILE).exists()            # stale detailed files are removed


def test_non_numeric_agent_log_is_rejected(tmp_path):
    with RunLogger(tmp_path) as log:
        with pytest.raises(TypeError, match="not numeric"):
            log.add_agent_log("p1", {"policy": "go right"})
        with pytest.raises(TypeError, match="not numeric"):
            log.add_episode_snapshot({"policy": "go right"})


def test_steps_file_is_plain_gzip_csv(tmp_path):
    """The professor can open steps.csv.gz with any gzip tool; first line is the header."""
    write_run(tmp_path)
    with gzip.open(tmp_path / STEPS_FILE, "rt", encoding="utf-8") as f:
        assert f.readline().strip() == ",".join(STEP_COLUMNS)
    json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_dirty_flag_ignores_results_folder_but_not_code(tmp_path):
    """Bug fix: run outputs under results/ made every sweep 'dirty' (the runner creates the
    experiment folder before the first run). Only code/config changes may count."""
    def git(*args):
        subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                        "-c", "core.autocrlf=false", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "code.py")
    git("commit", "-q", "-m", "init")
    assert _git_info(tmp_path)["dirty"] is False                      # clean commit

    run_dir = tmp_path / "results" / "tune_dev" / "map1" / "blocked_route" / "adp" / "seed_103"
    run_dir.mkdir(parents=True)
    (tmp_path / "results" / "tune_dev" / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "settings.json").write_text("{}", encoding="utf-8")
    info = _git_info(tmp_path)
    assert info["dirty"] is False                                    # untracked results: not dirty
    assert len(info["commit"]) == 40

    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert _git_info(tmp_path)["dirty"] is True                       # changed code: dirty

    git("checkout", "--", "code.py")
    (tmp_path / "new_agent.py").write_text("", encoding="utf-8")
    assert _git_info(tmp_path)["dirty"] is True                       # untracked code: dirty


def test_git_info_unknown_outside_a_repository(tmp_path):
    """No repository (or no git): results must still be writable, with 'unknown'."""
    info = _git_info(tmp_path / "missing_dir")
    assert info == {"commit": "unknown", "dirty": None}
