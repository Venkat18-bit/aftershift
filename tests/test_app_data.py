"""Tests for app/data.py: experiment discovery and loading one run for the replay."""

import gzip

import numpy as np
import pytest

from app.data import (BLOCKED_CODES, default_choice, index_experiment, list_experiments,
                      load_agent_log, load_replay_run, scenario_label)
from tests.app_fakes import DEFAULT_EPISODE, MAP, write_experiment, write_run

SCEN = f"{MAP}_blocked_route"
GOAL_EPISODE = [(4, 10, "down", 5, 10, "", "", False, 1.0),
                (5, 10, "down", 6, 10, "", "B=1", True, 1.0)]


@pytest.fixture
def exp(tmp_path):
    """Two agents (config order: plain, then q), seeds 0 and 1, tau 2, 4 episodes each."""
    exp = tmp_path / "results" / "fake_eval"
    eps = [DEFAULT_EPISODE, DEFAULT_EPISODE, GOAL_EPISODE, DEFAULT_EPISODE]
    rows = [write_run(exp, label, seed, tau=2, episodes=eps)
            for seed in (1, 0) for label in ("q_learn", "adp_plain")]
    return write_experiment(exp, rows, labels=["adp_plain", "q_learn"])


def test_list_experiments_needs_config_and_summary(exp, tmp_path):
    root = tmp_path / "results"
    (root / "half_written").mkdir()
    (root / "half_written" / "config.json").write_text("{}")
    assert list_experiments(root) == ["fake_eval"]
    assert list_experiments(tmp_path / "missing") == []


def test_index_orders_agents_by_config_and_seeds_ascending(exp):
    idx = index_experiment(exp)
    assert idx.agents == ["adp_plain", "q_learn"]          # config order, not summary order
    assert idx.scenarios == [SCEN]                        # new_shortcut has no runs: left out
    assert idx.seeds(SCEN) == [0, 1]
    assert idx.agents_with_runs(SCEN, 0) == ["adp_plain", "q_learn"]
    info = idx.run(SCEN, "q_learn", 1)
    assert info.run_dir == exp / MAP / "blocked_route" / "q_learn" / "seed_1"
    assert info.problem is None and info.detailed and idx.detailed
    assert idx.run(SCEN, "q_learn", 7) is None


def test_new_agent_in_results_appears_without_code_change(exp):
    eps = [DEFAULT_EPISODE] * 3
    rows = [write_run(exp, "adp_plain", 0, tau=2, episodes=eps),
            write_run(exp, "lss_10", 0, tau=2, episodes=eps, agent="lss_lrta")]
    write_experiment(exp, rows, labels=["adp_plain", "lss_10"], agents={"lss_10": "lss_lrta"})
    idx = index_experiment(exp)
    assert idx.agents == ["adp_plain", "lss_10"] and idx.run(SCEN, "lss_10", 0).agent == "lss_lrta"


def test_unusable_runs_are_flagged_not_hidden(exp):
    rows = [write_run(exp, "adp_plain", 0, tau=2, episodes=[DEFAULT_EPISODE] * 3)]
    rows[0]["phase1.converged"] = "False"
    write_experiment(exp, rows, labels=["adp_plain"])
    info = index_experiment(exp).run(SCEN, "adp_plain", 0)
    assert info.problem.startswith("phase1 not converged")


def test_timing_experiment_has_no_replay(tmp_path):
    exp = tmp_path / "fake_timing"
    rows = [write_run(exp, "adp_plain", 0, tau=1, episodes=[DEFAULT_EPISODE] * 2, detailed=False)]
    idx = index_experiment(write_experiment(exp, rows, labels=["adp_plain"]))
    assert not idx.detailed and not idx.run(SCEN, "adp_plain", 0).detailed
    with pytest.raises(FileNotFoundError, match="cannot be replayed"):
        load_replay_run(idx.run(SCEN, "adp_plain", 0).run_dir)
    assert load_agent_log(idx.run(SCEN, "adp_plain", 0).run_dir) is None


def test_replay_run_columns_and_episode_slices(exp):
    run = load_replay_run(index_experiment(exp).run(SCEN, "adp_plain", 0).run_dir)
    assert run.tau == 2 and run.n_episodes == 4 and run.map.name == MAP
    assert len(run.episode) == 3 + 3 + 2 + 3
    # Episode 2 (the change episode) is the 2-step GOAL_EPISODE: rows 6 and 7.
    sl = run.episode_slice(2)
    assert (sl.start, sl.stop) == (6, 8)
    assert list(run.step[sl]) == [0, 1] and run.at_goal[sl][-1]
    assert run.observation[7] == "B=1"
    # The door bump of episode 0 is coded as "door" and stays in place.
    assert run.blocked[2] == BLOCKED_CODES["door"]
    assert (run.new_row[2], run.new_col[2]) == (6, 10)
    assert run.cost[:3].sum() == run.episodes[0]["total_cost"] == 4.0
    assert run.episode_slice(99) == slice(0, 0)


def test_episode_for_offset_aligns_on_the_change(exp):
    run = load_replay_run(index_experiment(exp).run(SCEN, "adp_plain", 0).run_dir)
    assert run.episode_for_offset(0) == 2           # Phase-2 episode 0 = tau
    assert run.episode_for_offset(-2) == 0
    assert run.episode_for_offset(2) is None and run.episode_for_offset(-3) is None


def test_step_count_mismatch_is_refused(exp):
    run_dir = index_experiment(exp).run(SCEN, "adp_plain", 0).run_dir
    path = run_dir / "steps.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.writelines(lines[:-1])                    # drop the last step of episode 3
    with pytest.raises(ValueError, match="episode 3 has 2 logged steps"):
        load_replay_run(run_dir)


def test_default_choice():
    assert default_choice(["a", "core_eval", "b"], "core_eval") == "core_eval"
    assert default_choice([3, 1], 0) == 3                 # preferred missing: the first option
    assert default_choice([], 0) is None


def test_scenario_label():
    assert scenario_label("map2_offices_blocked_route") == "Map 2 (offices), blocked route"
    assert scenario_label("map3_deadends_new_shortcut") == "Map 3 (dead ends), new shortcut"
    assert scenario_label("map9_x_new_shortcut") == "map9_x, new shortcut"   # unknown map kept
    assert scenario_label("something_else") == "something_else"


def test_agent_log_is_read(exp):
    log = load_agent_log(index_experiment(exp).run(SCEN, "adp_plain", 0).run_dir)
    assert np.array_equal(log["ep_vi_runs"], [1, 2, 3, 4])
