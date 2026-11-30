"""Tests for sim/schedules.py: building, validating, saving/loading schedules; seeds and tau."""

import json

import pytest

from sim.grid import GridWorld
from sim.maps.loader import load_map
from sim.schedules import (
    DEV_SEEDS, EVAL_SEEDS, MAX_EXTRA_STABLE, DoorChange, Schedule, blocked_route,
    default_schedules, derive_seeds, load_schedule, new_shortcut, repeated, route_cost,
    tau_extra, write_defaults,
)


# ---------- door states over time ----------

def test_blocked_route_applies_at_phase2_episode_0():
    s = blocked_route("map2_offices", "A")
    m = load_map("map2_offices")
    assert s.door_states(m, None) == {"A": True, "B": False}      # Phase 1: map file defaults
    assert s.door_states(m, 0) == {"A": False, "B": False}        # first Phase-2 episode
    assert s.door_states(m, 99) == {"A": False, "B": False}       # stays closed
    assert route_cost(m, s.door_states(m, None)) == 18
    assert route_cost(m, s.door_states(m, 0)) == 36


def test_new_shortcut_on_map2_and_map3():
    for map_name, before, after in (("map2_offices", 18, 6), ("map3_deadends", 22, 18)):
        s = new_shortcut(map_name, "B")
        m = load_map(map_name)
        assert s.door_states(m, None)["B"] is False
        assert s.door_states(m, 0)["B"] is True
        assert route_cost(m, s.door_states(m, None)) == before
        assert route_cost(m, s.door_states(m, 0)) == after


def test_map1_shortcut_closes_A_in_phase1_via_override():
    s = new_shortcut("map1_corridors", "A", initial_doors={"A": False})
    m = load_map("map1_corridors")
    assert m.doors["A"].initially_open is True                    # the map file is unchanged
    assert s.door_states(m, None) == {"A": False, "B": True, "C": True}
    assert s.door_states(m, 0) == {"A": True, "B": True, "C": True}
    assert route_cost(m, s.door_states(m, None)) == 18
    assert route_cost(m, s.door_states(m, 0)) == 12


def test_overrides_apply_to_gridworld():
    """The overrides are meant for GridWorld.set_door; check they produce the intended doors."""
    s = new_shortcut("map1_corridors", "A", initial_doors={"A": False})
    env = GridWorld("map1_corridors")
    for d, is_open in s.overrides_for(None).items():
        env.set_door(d, is_open)
    assert env.door_states() == s.door_states(env.map_data, None)
    for d, is_open in s.overrides_for(0).items():
        env.set_door(d, is_open)
    assert env.door_states() == s.door_states(env.map_data, 0)


def test_repeated_toggles_at_multiples_of_period():
    s = repeated("map2_offices", "A", period=25, horizon=100)
    m = load_map("map2_offices")
    assert s.change_episodes() == [0, 25, 50, 75]
    assert [ch.doors["A"] for ch in s.changes] == [False, True, False, True]
    # Episodes between changes keep the last change's state.
    assert s.door_states(m, 24)["A"] is False
    assert s.door_states(m, 25)["A"] is True
    assert s.door_states(m, 49)["A"] is True
    assert s.door_states(m, 50)["A"] is False


# ---------- validation ----------

def test_validate_rejects_bad_schedules():
    m = load_map("map2_offices")
    bad = [
        Schedule("x", "map2_offices", "blocked_route", (DoorChange(0, {"Z": False}),)),   # no door Z
        Schedule("x", "map2_offices", "blocked_route", (DoorChange(3, {"A": False}),)),   # first != 0
        Schedule("x", "map2_offices", "blocked_route", (DoorChange(0, {"A": True}),)),    # no change
        Schedule("x", "map2_offices", "nonsense", (DoorChange(0, {"A": False}),)),        # bad test
        Schedule("x", "map2_offices", "repeated",
                 (DoorChange(0, {"A": False}), DoorChange(0, {"A": True}))),               # not increasing
        Schedule("x", "map1_corridors", "blocked_route", (DoorChange(0, {"A": False}),)), # wrong map
    ]
    for s in bad:
        with pytest.raises(ValueError):
            s.validate(m)


def test_validate_rejects_change_that_leaves_route_cost_equal():
    # map1: closing B alone does not change the best route (A is still open, cost 12).
    s = Schedule("x", "map1_corridors", "blocked_route", (DoorChange(0, {"B": False}),))
    with pytest.raises(ValueError, match="does not change the best route cost"):
        s.validate()


# ---------- JSON ----------

def test_save_load_round_trip(tmp_path):
    for s in default_schedules():
        path = s.save(tmp_path / f"{s.name}.json")
        assert load_schedule(path) == s


def test_write_defaults_writes_valid_json(tmp_path):
    paths = write_defaults(tmp_path)
    assert len(paths) == 6 + 9               # 3 maps x 2 core tests + 3 maps x 3 periods
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["name"] == p.stem
        load_schedule(p).validate()


def test_committed_schedule_files_match_the_builders():
    """experiments/configs/schedules/ must be what --write-defaults produces (no hand edits)."""
    from sim.schedules import SCHEDULES_DIR
    for s in default_schedules():
        assert load_schedule(SCHEDULES_DIR / f"{s.name}.json") == s


# ---------- seeds and tau ----------

def test_seed_sets_are_separate():
    assert len(EVAL_SEEDS) == 10 and len(DEV_SEEDS) == 10
    assert not set(EVAL_SEEDS) & set(DEV_SEEDS)


def test_derive_seeds_is_deterministic_and_streams_differ():
    a, b = derive_seeds(3), derive_seeds(3)
    assert a == b
    assert len({a["env"], a["agent"], a["tau"]}) == 3
    assert derive_seeds(3) != derive_seeds(4)


def test_tau_extra_deterministic_in_range_and_varies_across_seeds():
    values = [tau_extra(s) for s in EVAL_SEEDS]
    assert values == [tau_extra(s) for s in EVAL_SEEDS]
    assert all(0 <= v <= MAX_EXTRA_STABLE for v in values)
    assert len(set(values)) > 1              # the seeds really give different change times
    assert tau_extra(12345, max_extra=0) == 0  # seed outside the sets: per-seed draw


def test_tau_extra_distinct_within_each_seed_set():
    """At p = 0 equal tau means identical runs, so every seed in a set needs its own tau."""
    for seed_set in (EVAL_SEEDS, DEV_SEEDS):
        values = [tau_extra(s) for s in seed_set]
        assert len(set(values)) == len(seed_set), values


def test_tau_extra_outside_sets_is_deterministic():
    assert tau_extra(12345) == tau_extra(12345)
    assert 0 <= tau_extra(12345) <= MAX_EXTRA_STABLE


def test_tau_extra_rejects_too_small_range_for_a_set():
    with pytest.raises(ValueError):
        tau_extra(EVAL_SEEDS[0], max_extra=5)  # 6 values cannot be distinct over 10 seeds
