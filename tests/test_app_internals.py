"""Tests for app/internals.py and the behind-the-scenes views' plain parts (app/views/)."""

import numpy as np
import pytest

from app.data import index_experiment, load_replay_run
from app.internals import (ViewContext, describe_keys, episode_counters, episode_series,
                           episode_value, flagged_steps, increments, per_step_flag,
                           snapshot_rows)
from app.views import VIEWS, adp, generic, view_for
from tests.app_fakes import DEFAULT_EPISODE, MAP, write_experiment, write_run

SCEN = f"{MAP}_blocked_route"


@pytest.fixture
def run(tmp_path):
    """4 episodes of 3 steps (12 logged steps), tau = 2."""
    exp = tmp_path / "exp"
    rows = [write_run(exp, "a", 0, tau=2, episodes=[DEFAULT_EPISODE] * 4)]
    idx = index_experiment(write_experiment(exp, rows, labels=["a"]))
    return load_replay_run(idx.run(SCEN, "a", 0).run_dir)


def adp_log():
    """A hand-made ADP-style log for 4 episodes / 12 steps."""
    return {
        "p1_vi_runs": np.int64(3), "pre_vi_runs": np.int64(5), "end_vi_runs": np.int64(9),
        "p1_n_sa_mean": np.float64(1.5),
        "end_vi_time_step": np.array([0, .1, 0, 0, 0, .2, .3, 0, 0, 0, 0, .1]),
        "ep_vi_runs": np.array([1.0, 2.0, 4.0, 9.0]),            # cumulative
        "ep_vi_runs_triggered": np.array([0.0, 0.0, 1.0, 1.0]),
        "ep_total_sweeps": np.array([10.0, 20.0, 50.0, 60.0]),
        "ep_model_states": np.array([5.0, 6.0, 6.0, 8.0]),       # a level
        "ep_pairs_under_n_e": np.array([3.0, 1.0, 0.0, 0.0]),
        "ep_n_sa_mean": np.array([1.0, 1.5, 2.0, 2.5]),
        "ep_n_sa_min": np.array([1.0, 1.0, 1.0, 1.0]),
        "ep_n_sa_max": np.array([1.0, 2.0, 3.0, 4.0]),
    }


def test_increments_of_a_cumulative_counter():
    assert list(increments([1, 2, 4, 9])) == [1, 1, 2, 5]
    assert list(increments([])) == []


def test_episode_value_increment_or_level():
    log = adp_log()
    assert episode_value(log, "vi_runs", 3) == 5.0           # 9 - 4: runs IN episode 3
    assert episode_value(log, "vi_runs", 0) == 1.0
    assert episode_value(log, "model_states", 3) == 8.0      # level after episode 3
    assert episode_value(log, "missing", 0) is None and episode_value(log, "vi_runs", 4) is None
    assert episode_counters(log)[:2] == ["vi_runs", "vi_runs_triggered"]
    assert episode_series(log, "nope") is None


def test_snapshots_and_key_list():
    rows = snapshot_rows(adp_log())
    vi = next(r for r in rows if r["counter"] == "vi_runs")
    assert (vi["end of Phase 1"], vi["just before the change"], vi["end of the run"]) == (3, 5, 9)
    n_sa = next(r for r in rows if r["counter"] == "n_sa_mean")
    assert n_sa["end of the run"] is None                    # not logged: None, never invented
    keys = {r["key"]: r for r in describe_keys(adp_log())}
    assert keys["end_vi_time_step"]["shape"] == "12"
    assert "one value per step" in keys["end_vi_time_step"]["kind"]
    assert keys["ep_vi_runs"]["kind"] == "one value per episode"
    assert keys["p1_vi_runs"]["shape"] == "scalar"


def test_per_step_flags_and_their_length_check(run):
    flags = per_step_flag(run, adp_log())
    assert flags.sum() == 4
    assert list(flagged_steps(run, flags, 0)) == [1]         # steps 0-2: only step 1 ran
    assert list(flagged_steps(run, flags, 2)) == [0]         # rows 6-8: row 6 = step 0
    bad = {**adp_log(), "end_vi_time_step": np.ones(11)}
    with pytest.raises(ValueError, match="cannot be matched"):
        per_step_flag(run, bad)
    with pytest.raises(ValueError, match="not logged"):
        per_step_flag(run, {})


def context(run, log, k=0, k_from=-2, k_to=1):
    return ViewContext(run=run, log=log, label="a", name="plain ADP", color="#257de0", k=k,
                       k_from=k_from, k_to=k_to)


def test_view_context_window(run):
    ctx = context(run, adp_log(), k_from=-1, k_to=1)
    ks, values = ctx.window(adp_log()["ep_model_states"])
    assert list(ks) == [-1, 0, 1] and list(values) == [6.0, 6.0, 8.0]   # episodes 1..3
    assert ctx.episode == 2


def test_view_registry_falls_back_to_the_generic_view():
    assert view_for("ADPAgent") is adp.view
    assert view_for("LRTAAgent") is generic.view and view_for(None) is generic.view
    assert set(VIEWS) == {"ADPAgent"}


def test_generic_panels_use_increments_only_for_cumulative_counters(run):
    ks, panels = generic.counter_panels(context(run, adp_log()), ["vi_runs", "model_states"])
    assert list(ks) == [-2, -1, 0, 1]
    assert panels[0]["kind"] == "bar" and list(panels[0]["values"]) == [1, 1, 2, 5]
    assert panels[1]["kind"] == "line" and list(panels[1]["values"]) == [5, 6, 6, 8]


def test_adp_panels(run):
    ks, panels = adp.panels(context(run, adp_log()))
    titles = [p["title"] for p in panels]
    assert titles[0] == "Value-iteration runs per episode"
    assert list(panels[0]["part"]) == [0, 0, 1, 0]           # triggered per episode
    n_sa = panels[-1]
    assert list(n_sa["lo"]) == [1, 1, 1, 1] and list(n_sa["hi"]) == [1, 2, 3, 4]
    assert n_sa["log"] is True
    assert not any("always 0" in t for t in titles)          # fake settings log no N_e
    run.settings["agent"] = {"params": {"n_e": 1}}
    titles = [p["title"] for p in adp.panels(context(run, adp_log()))[1]]
    assert any("always 0 at N_e = 1" in t for t in titles)


def test_variant_notes():
    assert adp.variant_note({"agent": {"name": "adp_recency",
                                       "params": {"decay": 0.95}}}).count("= 20") == 1
    assert "Door-memory" in adp.variant_note({"agent": {"name": "adp_door_memory", "params": {}}})
    assert adp.variant_note({"agent": {"name": "adp_plain", "params": {}}}).startswith("Plain")
    assert adp.where(0) == "Phase-2 episode 0" and adp.where(-1) == "1 episode before the change"
