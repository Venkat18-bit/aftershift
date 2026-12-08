"""Tests for analysis/load.py on tiny fake experiments written with the real RunLogger."""

import csv
import json

import numpy as np
import pytest

from analysis.load import (WINDOW_AFTER, WINDOW_BEFORE, agent_order, change_window,
                           change_window_success,
                           load_experiment, parse_value, scenario_order)
from logging_utils.run_logger import RunLogger
from sim.maps.loader import load_map

MAP = "map2_offices"
DOOR_B = tuple(load_map(MAP).doors["B"].cell)
SUMMARY_COLUMNS = ["agent_label", "agent", "schedule", "seed", "status", "run_dir", "map", "test",
                   "tau", "phase1.converged", "first_phase2_episode.cost",
                   "first_phase2_episode.excess_cost", "phase2.excess_cost_total",
                   "phase2.episodes", "recovery_episodes.0.10"]


def schedule(test):
    door_open = test == "new_shortcut"
    return {"name": f"{MAP}_{test}", "map": MAP, "test": test, "initial_doors": {},
            "changes": [{"phase2_episode": 0, "doors": {"B" if door_open else "A": door_open}}]}


def write_run(exp, label, test, seed, tau, n_phase2=35, actions=None, seen_ep=None, used_ep=None,
              detailed=True):
    """A run with tau stable episodes (cost = episode index, oracle 18) and n_phase2 Phase-2
    episodes (cost 100 + phase-2 index, oracle 6). One step per episode; the robot observes door B
    open in Phase-2 episode seen_ep and steps into its cell in used_ep."""
    run_dir = exp / MAP / test / label / f"seed_{seed}"
    rel = f"{MAP}/{test}/{label}/seed_{seed}"
    with RunLogger(run_dir, detailed=detailed) as log:
        for ep in range(tau + n_phase2):
            k = ep - tau
            phase = "phase2" if k >= 0 else "phase1"
            cost, oracle = (100.0 + k, 6.0) if k >= 0 else (float(ep), 18.0)
            log.log_episode({"episode": ep, "phase": phase, "phase2_episode": k if k >= 0 else None,
                             "doors": "A=1;B=0", "success": True, "total_cost": cost, "steps": 1,
                             "blocked_wall": 0, "blocked_door": 0, "oracle_cost": oracle,
                             "excess_cost": cost - oracle, "step_time_sum": 0.01,
                             "step_time_max": 0.01})
            action = (actions or {}).get(k, "up")
            new_cell = DOOR_B if k == used_ep else (0, 0)
            log.log_step({"episode": ep, "phase": phase, "step": 0, "row": 0, "col": 0,
                          "action": action, "new_row": new_cell[0], "new_col": new_cell[1],
                          "blocked": "", "slipped": False,
                          "observation": "B=1" if k == seen_ep else "", "at_goal": True,
                          "cost": cost, "total_step_time": 0.01 * (k + 1) if k >= 0 else 0.5})
    (run_dir / "settings.json").write_text(json.dumps({"map": MAP, "tau": tau,
                                                       "schedule": schedule(test)}))
    return {"agent_label": label, "agent": label, "schedule": f"{MAP}_{test}", "seed": str(seed),
            "status": "ok", "run_dir": rel, "map": MAP, "test": test, "tau": str(tau),
            "phase1.converged": "True", "first_phase2_episode.cost": "100.0",
            "first_phase2_episode.excess_cost": "94.0",
            "phase2.excess_cost_total": str(sum(100.0 + k - 6.0 for k in range(n_phase2))),
            "phase2.episodes": str(n_phase2), "recovery_episodes.0.10": ""}


def write_experiment(exp, rows, labels=("adp_plain",)):
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "config.json").write_text(json.dumps({
        "agents": [{"label": l, "agent": l} for l in labels],
        "schedules": [f"schedules/{MAP}_blocked_route.json", f"schedules/{MAP}_new_shortcut.json"]}))
    with (exp / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_parse_value():
    assert parse_value("") is None
    assert parse_value("True") is True and parse_value("False") is False
    assert parse_value("3") == 3.0 and parse_value("0.25") == 0.25
    assert parse_value("adp_plain") == "adp_plain"


def test_change_window_alignment(tmp_path):
    exp = tmp_path / "exp"
    write_experiment(exp, [write_run(exp, "adp_plain", "blocked_route", 0, tau=25)])
    _, runs, excluded = load_experiment(exp)
    assert excluded == []
    r = runs[0]
    assert r.window_costs.shape == (WINDOW_BEFORE + WINDOW_AFTER,)
    # index 0 = episode tau-20 = episode 5 (cost 5); index 19 = episode 24 (last stable)
    assert r.window_costs[0] == 5.0 and r.window_costs[WINDOW_BEFORE - 1] == 24.0
    # index 20 = Phase-2 episode 0 (cost 100), last index = Phase-2 episode 29 (cost 129)
    assert r.window_costs[WINDOW_BEFORE] == 100.0 and r.window_costs[-1] == 129.0
    assert r.window_oracle[WINDOW_BEFORE - 1] == 18.0 and r.window_oracle[WINDOW_BEFORE] == 6.0
    assert (r.window_success == 1.0).all()


def test_change_window_success_marks_timeouts():
    eps = [{"episode": e, "success": e != 6} for e in range(10)]
    s = change_window_success(eps, tau=5)
    assert s[WINDOW_BEFORE + 1] == 0.0 and s[WINDOW_BEFORE] == 1.0      # episode 6 timed out
    assert np.isnan(s[0]) and np.isnan(s[-1])


def test_change_window_pads_with_nan_when_run_is_short():
    eps = [{"episode": e, "phase2_episode": e - 5 if e >= 5 else None, "total_cost": 1.0,
            "oracle_cost": 1.0} for e in range(10)]
    costs, _ = change_window(eps, tau=5)
    assert np.isnan(costs[:WINDOW_BEFORE - 5]).all()       # no episodes before episode 0
    assert np.isnan(costs[WINDOW_BEFORE + 5:]).all()       # only 5 Phase-2 episodes
    assert not np.isnan(costs[WINDOW_BEFORE - 5:WINDOW_BEFORE + 5]).any()


def test_change_window_refuses_wrong_tau():
    eps = [{"episode": 0, "phase2_episode": None, "total_cost": 1.0, "oracle_cost": 1.0}]
    with pytest.raises(ValueError):
        change_window(eps, tau=0)


def test_relative_excess_and_typed_summary(tmp_path):
    exp = tmp_path / "exp"
    write_experiment(exp, [write_run(exp, "adp_plain", "blocked_route", 0, tau=25)])
    r = load_experiment(exp)[1][0]
    # excess per Phase-2 episode = 94 + k, k = 0..34: total 94*35 + 595 = 3885; / (6 * 35)
    assert r.rel_excess == pytest.approx(3885 / 210)
    assert r.summary["recovery_episodes.0.10"] is None and r.summary["phase1.converged"] is True


def test_signature_ignores_tau_but_sees_behaviour(tmp_path):
    exp = tmp_path / "exp"
    rows = [write_run(exp, "adp_plain", "blocked_route", 0, tau=25),
            write_run(exp, "adp_plain", "blocked_route", 1, tau=30),          # same behaviour
            write_run(exp, "adp_plain", "blocked_route", 2, tau=25, actions={7: "left"})]
    write_experiment(exp, rows)
    s0, s1, s2 = (r.signature for r in load_experiment(exp)[1])
    assert s0 == s1 and s0 != s2
    assert s0.startswith("steps:")


def test_signature_without_step_file_uses_episodes(tmp_path):
    exp = tmp_path / "exp"
    write_experiment(exp, [write_run(exp, "adp_plain", "blocked_route", 0, tau=25,
                                     detailed=False)])
    r = load_experiment(exp)[1][0]
    assert not r.detailed and r.signature.startswith("episodes:") and r.step_times.size == 0


def test_step_times_are_phase2_only(tmp_path):
    exp = tmp_path / "exp"
    write_experiment(exp, [write_run(exp, "adp_plain", "blocked_route", 0, tau=25, n_phase2=3)])
    r = load_experiment(exp)[1][0]
    assert r.step_times.tolist() == pytest.approx([0.01, 0.02, 0.03])   # Phase 1 had 0.5


def test_opened_door_seen_and_used(tmp_path):
    exp = tmp_path / "exp"
    rows = [write_run(exp, "adp_plain", "new_shortcut", 0, tau=25, seen_ep=3, used_ep=5),
            write_run(exp, "adp_plain", "new_shortcut", 1, tau=25),
            write_run(exp, "adp_plain", "blocked_route", 2, tau=25, seen_ep=3)]
    write_experiment(exp, rows)
    used, never, blocked = load_experiment(exp)[1]
    assert used.opened_door == {"door": "B", "cell": DOOR_B, "first_seen": 3, "first_used": 5}
    assert never.opened_door["first_seen"] is None and never.opened_door["first_used"] is None
    assert blocked.opened_door is None                # nothing opened in a blocked-route test


def test_failed_and_non_converged_runs_are_excluded(tmp_path):
    exp = tmp_path / "exp"
    good = write_run(exp, "adp_plain", "blocked_route", 0, tau=25)
    bad = dict(write_run(exp, "adp_plain", "blocked_route", 1, tau=25), status="error")
    slow = dict(write_run(exp, "adp_plain", "blocked_route", 2, tau=25),
                **{"phase1.converged": "False"})
    write_experiment(exp, [good, bad, slow])
    _, runs, excluded = load_experiment(exp)
    assert [r.seed for r in runs] == [0]
    assert [reason.split()[0] for _, reason in excluded] == ["status", "phase1"]


def test_orders_follow_config(tmp_path):
    exp = tmp_path / "exp"
    write_experiment(exp, [], labels=("adp_plain", "qlearning_plain"))
    config = load_experiment(exp)[0]
    assert agent_order(config) == ["adp_plain", "qlearning_plain"]
    assert scenario_order(config) == [f"{MAP}_blocked_route", f"{MAP}_new_shortcut"]
