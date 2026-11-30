"""Tests for experiments/runner.py and experiments/registry.py (single runs; CLI is tested later)."""

import pytest

from experiments.registry import AGENTS, make_agent
from experiments.runner import check_phase1, levelled_off, phase1_levelling, run_single
from logging_utils.run_logger import (
    RunLogger, read_agent_log, read_episodes, read_settings, read_steps,
)
from sim.grid import GridWorld
from sim.maps.loader import load_map
from sim.schedules import EVAL_SEEDS, blocked_route, new_shortcut, repeated, tau_extra
from tests.fakes import FAKE_AGENTS

FIXED3 = {"mode": "fixed", "episodes": 3}


# ---------- the Phase-1 rule ----------

def test_levelled_off_needs_two_full_windows():
    assert not levelled_off([18.0] * 19, [True] * 19, window=10)
    assert levelled_off([18.0] * 20, [True] * 20, window=10)


def test_levelled_off_needs_all_recent_successes():
    succ = [True] * 20
    succ[-3] = False
    assert not levelled_off([18.0] * 20, succ, window=10)
    succ = [True] * 20
    succ[5] = False                       # a failure in the OLDER window does not matter
    assert levelled_off([18.0] * 20, succ, window=10)


def test_levelled_off_tolerance_on_window_means():
    prev = [20.0] * 10
    assert levelled_off(prev + [19.0] * 10, [True] * 20, window=10, tolerance=0.05)      # 5% drop
    assert not levelled_off(prev + [18.9] * 10, [True] * 20, window=10, tolerance=0.05)  # 5.5% drop
    noisy = [18.0, 22.0] * 10             # mildly noisy, flat: CV = 2/20 = 0.1 -> levelled off
    assert levelled_off(noisy, [True] * 20, window=10)


def test_levelled_off_rejects_equally_chaotic_windows():
    """The case found in a check run: Q-learning still exploring, both windows similarly wild."""
    wild = [40.0, 350.0, 50.0, 540.0, 56.0] * 4          # same mean in both windows, CV ~ 1
    assert not levelled_off(wild, [True] * 20, window=10)
    assert levelled_off(wild, [True] * 20, window=10, max_cv=2.0)   # only (3) rejects it


def test_check_phase1():
    default = check_phase1(None)
    assert default == {"mode": "fixed", "episodes": 200, "window": 10, "tolerance": 0.05, "max_cv": 0.25}
    assert check_phase1({"mode": "fixed", "episodes": 4})["episodes"] == 4
    assert check_phase1({"mode": "plateau"})["max_episodes"] == 300
    for bad in ({"mode": "fixed"}, {"mode": "other"}, {"mode": "plateau", "window": 10, "max_episodes": 5}):
        with pytest.raises(ValueError):
            check_phase1(bad)


def test_phase1_levelling_measurement_handles_flicker():
    """W = 2, tolerance 0, max_cv 0: L(n) is true when, among the last 2W = 4 costs (episodes
    n-4 .. n-1), the last two are equal (CV 0) and the two windows have equal means.
    costs (index 0..9): 9 9 9 9 5 9 9 9 9 9
      L(4): 9 9 | 9 9 -> true          L(5): 9 9 | 9 5 -> false (CV > 0)
      L(6): 9 9 | 5 9 -> false (CV)    L(7): 9 5 | 9 9 -> false (means 7 vs 9)
      L(8): 5 9 | 9 9 -> false (means) L(9), L(10): 9 9 | 9 9 -> true
    So first_levelled = 4 (temporary), levelled_after = 9, converged = True,
    steps_to_level = 9 episodes * 3 steps = 27."""
    costs = [9, 9, 9, 9, 5, 9, 9, 9, 9, 9]
    steps = [3] * 10
    m = phase1_levelling(costs, [True] * 10, steps, window=2, tolerance=0.0, max_cv=0.0)
    assert m == {"first_levelled": 4, "levelled_after": 9, "converged": True, "steps_to_level": 27}


def test_phase1_levelling_not_converged():
    m = phase1_levelling([9, 9, 9, 9, 5], [True] * 5, [1] * 5, window=2, tolerance=0.0, max_cv=0.0)
    assert m == {"first_levelled": 4, "levelled_after": None, "converged": False, "steps_to_level": None}


# ---------- registry ----------

def test_registry_creates_real_agents_and_checks_names():
    assert make_agent("adp_plain", {"n_e": 1}).name == "adp_plain"
    assert make_agent("adp_door_memory", {"n_e": 1}).name == "adp_door_memory"
    assert make_agent("adp_recency", {"n_e": 1, "decay": 0.95}).name == "adp_recency"
    assert make_agent("qlearning_plain", {"n_e": 1}).name == "qlearning_plain"
    assert make_agent("qlearning_door_memory", {"n_e": 1}).name == "qlearning_door_memory"
    with pytest.raises(ValueError, match="decay"):
        make_agent("adp_recency", {"n_e": 1})
    with pytest.raises(KeyError):
        make_agent("no_such_agent")
    with pytest.raises(TypeError):
        make_agent("not_an_agent", registry=FAKE_AGENTS)


def test_registry_creates_member1_agents_with_the_map():
    m = load_map("map2_offices")
    assert make_agent("astar_replan", {}, map_data=m).name == "astar_replan"
    lrta = make_agent("lrta", {"h0": "zero"}, map_data=m)
    assert lrta.name == "lrta" and lrta.h0_name == "zero" and lrta.goal == m.goal
    lss = make_agent("lss_lrta", {"lookahead": 30}, map_data=m)
    assert lss.name == "lss_lrta" and lss.k == 30


def test_any_agent_subclass_can_be_registered_with_one_line():
    registry = dict(AGENTS)
    registry["my_new_agent"] = FAKE_AGENTS["map_replanner"]      # the one line
    res = run_single(blocked_route("map2_offices", "A"), "my_new_agent", {},
                     seed=0, phase1=FIXED3, phase2_episodes=2, max_extra=0, registry=registry)
    assert res.settings["agent"]["class"] == "MapReplanner"


def test_runner_gives_each_agent_the_map_of_its_schedule():
    """Factories are called as factory(seed, map_data, **params): a map-aware agent gets the
    layout of the run's map, so one config entry works on every map of a sweep."""
    for map_name in ("map1_corridors", "map2_offices", "map3_deadends"):
        res = run_single(blocked_route(map_name, "A"), "map_recorder", {}, seed=0, phase1=FIXED3,
                         phase2_episodes=1, max_extra=0, registry=FAKE_AGENTS)
        assert res.agent_scalars["end"]["map_rows"] == len(load_map(map_name).grid)
    agent = make_agent("map_recorder", seed=0, registry=FAKE_AGENTS,
                       map_data=load_map("map2_offices"))
    assert agent.map_data.name == "map2_offices"


def test_map_data_holds_the_layout_not_the_live_doors():
    """The map handed to agents is the file's layout: closing a door in the simulator (as a
    schedule does) does not change what the agent was given."""
    m = load_map("map2_offices")
    agent = make_agent("map_recorder", registry=FAKE_AGENTS, map_data=m)
    env = GridWorld("map2_offices")
    env.set_door("A", False)
    assert agent.map_data.doors["A"].initially_open is True


def test_make_agent_without_a_map_passes_none():
    assert make_agent("map_recorder", registry=FAKE_AGENTS).map_data is None


# ---------- phases and the change time ----------

def test_doors_change_exactly_at_tau():
    seed = EVAL_SEEDS[0]
    res = run_single(blocked_route("map2_offices", "A"), "map_replanner", {},
                     seed=seed, phase1=FIXED3, phase2_episodes=5, registry=FAKE_AGENTS)
    tau = res.settings["tau"]
    assert tau == 3 + tau_extra(seed)
    eps = res.episodes
    assert len(eps) == tau + 5
    for e in eps[:tau]:                            # before the change: A open, optimal 18
        assert e["doors"] == {"A": True, "B": False}
        assert e["oracle_cost"] == 18 and e["total_cost"] == 18
        assert e["phase2_episode"] is None
    assert [e["phase"] for e in eps[:tau]] == ["phase1"] * 3 + ["prechange"] * (tau - 3)
    first = eps[tau]                               # first Phase-2 episode: A closed
    assert first["phase"] == "phase2" and first["phase2_episode"] == 0
    assert first["doors"] == {"A": False, "B": False} and first["oracle_cost"] == 36
    assert first["total_cost"] > 36                # discovers the closed door on the way
    assert all(e["total_cost"] == 36 for e in eps[tau + 1:])   # then it knows
    assert [p.phase2_episode for p in res.phase2] == [0, 1, 2, 3, 4]
    assert res.phase2[0].cells[0] == (4, 10)       # map2 start cell


def test_tau_differs_across_seeds():
    taus = set()
    for seed in EVAL_SEEDS[:4]:
        res = run_single(blocked_route("map2_offices", "A"), "map_replanner",
                         {}, seed=seed, phase1=FIXED3,
                         phase2_episodes=1, registry=FAKE_AGENTS)
        taus.add(res.settings["tau"])
    assert len(taus) == 4


def test_map1_shortcut_override_in_phase1():
    res = run_single(new_shortcut("map1_corridors", "A", initial_doors={"A": False}),
                     "map_replanner", {}, seed=0, phase1=FIXED3,
                     phase2_episodes=2, max_extra=0, registry=FAKE_AGENTS)
    assert [e["oracle_cost"] for e in res.episodes] == [18, 18, 18, 12, 12]
    assert res.episodes[0]["doors"]["A"] is False and res.episodes[3]["doors"]["A"] is True


def test_default_phase1_is_fixed_200_with_levelling_measured():
    res = run_single(blocked_route("map2_offices", "A"), "map_replanner", {},
                     seed=0, phase2_episodes=1, max_extra=0, registry=FAKE_AGENTS)
    s = res.settings
    assert s["phase1_episodes"] == 200 and s["tau"] == 200
    # Constant cost 18 from the first episode: the rule first holds after 2W = 20 episodes
    # and then stays true.
    assert s["phase1_first_levelled"] == 20 and s["phase1_levelled_after"] == 20
    assert s["phase1_converged"] is True and s["phase1_steps_to_level"] == 20 * 18


def test_never_levelled_run_is_flagged():
    res = run_single(blocked_route("map2_offices", "A"), "scripted", {}, seed=0, max_steps=5,
                     phase1={"mode": "fixed", "episodes": 25}, phase2_episodes=1, max_extra=0,
                     registry=FAKE_AGENTS)
    assert res.settings["phase1_converged"] is False
    assert res.settings["phase1_levelled_after"] is None


def test_plateau_mode_stops_a_stable_agent_at_two_windows():
    res = run_single(blocked_route("map2_offices", "A"), "map_replanner", {},
                     seed=0, phase1={"mode": "plateau"}, phase2_episodes=1, max_extra=0,
                     registry=FAKE_AGENTS)
    assert res.settings["phase1_episodes"] == 20 and res.settings["phase1_capped"] is False


def test_plateau_rule_cap():
    res = run_single(blocked_route("map2_offices", "A"), "scripted", {}, seed=0, max_steps=5,
                     phase1={"mode": "plateau", "window": 2, "tolerance": 0.05, "max_episodes": 6},
                     phase2_episodes=1, max_extra=0, registry=FAKE_AGENTS)
    assert res.settings["phase1_episodes"] == 6 and res.settings["phase1_capped"] is True
    assert not any(e["success"] for e in res.episodes)


def test_phase2_longer_than_repeated_horizon_is_rejected():
    with pytest.raises(ValueError, match="horizon|only up to"):
        run_single(repeated("map2_offices", "A", 10, 30), "scripted", {}, phase1=FIXED3,
                   phase2_episodes=31, registry=FAKE_AGENTS)


# ---------- interface calls, timing and files ----------

def test_interface_calls_timing_and_logged_files(tmp_path):
    with RunLogger(tmp_path) as log:
        res = run_single(blocked_route("map2_offices", "A"), "counting", {}, seed=0, max_steps=4,
                         phase1=FIXED3, phase2_episodes=2, max_extra=0, logger=log,
                         registry=FAKE_AGENTS, settings_extra={"experiment": "unit"})
    n_steps = 5 * 4                                  # 5 episodes, each times out after 4 steps
    assert res.env_steps == {"phase1": 12, "prechange": 0, "phase2": 8}
    assert len(res.step_times["phase2"]) == 8 and (res.step_times["phase2"] >= 0).all()
    assert res.agent_scalars["end"]["observes"] == n_steps

    settings = read_settings(tmp_path)
    assert settings["status"] == "complete" and settings["experiment"] == "unit"
    assert settings["tau"] == 3 and settings["phase1_episodes"] == 3
    assert settings["doors_phase1"] == "A=1;B=0" and settings["doors_after_change"] == "A=0;B=0"
    assert read_episodes(tmp_path) == [dict(e, doors="A=1;B=0" if e["doors"]["A"] else "A=0;B=0")
                                       for e in res.episodes]
    steps = read_steps(tmp_path)
    assert len(steps) == n_steps
    # "up" from map2's start (4,10): 3 free cells, then the wall; per-episode counts match the steps
    assert [s["blocked"] for s in steps[:4]] == ["", "", "", "wall"]
    for e in res.episodes:
        ep_steps = [s for s in steps if s["episode"] == e["episode"]]
        assert e["blocked_wall"] == sum(s["blocked"] == "wall" for s in ep_steps)
        assert e["total_cost"] == sum(s["cost"] for s in ep_steps)
    agent_log = read_agent_log(tmp_path)
    assert agent_log["p1_observes"] == 12 and agent_log["end_observes"] == n_steps
    assert list(agent_log["ep_observes"]) == [4, 8, 12, 16, 20]


def test_real_agents_run_end_to_end():
    """ADP and Q-learning go through the runner unchanged (short run on map2's shortcut test)."""
    for name, params in (("adp_plain", {"n_e": 1}), ("qlearning_plain", {"n_e": 1})):
        res = run_single(new_shortcut("map2_offices", "B"), name, params, seed=0,
                         phase1=FIXED3, phase2_episodes=2, max_extra=0)
        assert len(res.episodes) == 5
        assert res.agent_scalars["end"]["pairs_tried"] > 0
