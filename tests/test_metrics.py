"""Tests for experiments/metrics.py, with hand-worked examples."""

import json

import pytest

from experiments.metrics import (
    first_qualifying_step, latency_stats, recovery_episodes, recovery_steps, segment_bounds,
)
from experiments.oracle import oracle_cost_to_go
from experiments.runner import run_single
from logging_utils.run_logger import RunLogger, read_summary
from sim.maps.loader import load_map
from sim.schedules import blocked_route, new_shortcut, repeated
from tests.fakes import FAKE_AGENTS

FIXED = {"mode": "fixed", "episodes": 3}


# ---------- recovery (b): episodes ----------

def test_recovery_episodes_hand_worked():
    """Oracle 10, costs for Phase-2 episodes 0..8: 30 12 10 11 10 10 10 10 10, all successful.
      20% (<= 12):   episode 0 (30) fails; episodes 1-5 = 12 10 11 10 10 pass   -> k = 1
      10% (<= 11):   episode 1 (12) fails; episodes 2-6 = 10 11 10 10 10 pass   -> k = 2
       5% (<= 10.5): episode 3 (11) fails; episodes 4-8 = 10 10 10 10 10 pass   -> k = 4"""
    costs = [30, 12, 10, 11, 10, 10, 10, 10, 10]
    oracles, succ = [10] * 9, [True] * 9
    assert recovery_episodes(costs, oracles, succ, 0.20) == 1
    assert recovery_episodes(costs, oracles, succ, 0.10) == 2
    assert recovery_episodes(costs, oracles, succ, 0.05) == 4
    # Without episode 8, 5% has only 4 good episodes (4-7) after episode 3: censored.
    assert recovery_episodes(costs[:8], oracles[:8], succ[:8], 0.05) is None


def test_recovery_episodes_needs_success_and_zero_when_never_lost():
    succ = [True] * 6
    succ[2] = False                                     # cost 10 but timed out: not good
    assert recovery_episodes([10] * 6, [10] * 6, succ, 0.10) is None
    assert recovery_episodes([10] * 5, [10] * 5, [True] * 5, 0.10) == 0


# ---------- recovery (a): steps ----------

# A one-row corridor: cells (0,0) .. (0,3), goal (0,3); h* = 3 - col.
CTG = {(0, 0): 3.0, (0, 1): 2.0, (0, 2): 1.0, (0, 3): 0.0}
# Episode W ("wobble"): 0 -> 1 -> 0 -> 1 -> 2 -> 3, 5 steps of cost 1 (oracle 3).
W_CELLS = [(0, 0), (0, 1), (0, 0), (0, 1), (0, 2)]
W_COSTS = [1.0] * 5
GOOD = ([(0, 0), (0, 1), (0, 2)], [1.0] * 3, True)     # optimal episode
FAIL = ([(0, 0)] * 6, [2.0] * 6, False)                # bumps a wall 6 times, times out


def test_first_qualifying_step_hand_worked():
    """Remaining cost from t vs (1+theta) * h*(cell_t), theta = 10%:
       t=0: 5 vs 3.3 no;  t=1: 4 vs 2.2 no;  t=2: 3 vs 3.3 YES  -> 2.
     theta = 70%: t=0: 5 vs 5.1 yes -> 0.   A failed episode -> None."""
    assert first_qualifying_step(W_CELLS, W_COSTS, True, CTG, 0.10) == 2
    assert first_qualifying_step(W_CELLS, W_COSTS, True, CTG, 0.70) == 0
    assert first_qualifying_step(*FAIL, CTG, 0.10) is None


def test_recovery_steps_hand_worked():
    # Segment: FAIL (6 steps), W (5 steps, cost 5 > 3.3: bad), then 5 optimal episodes.
    eps = [FAIL, (W_CELLS, W_COSTS, True)] + [GOOD] * 5
    ctg = [CTG] * len(eps)
    costs = [12.0, 5.0] + [3.0] * 5
    k = recovery_episodes(costs, [3.0] * 7, [e[2] for e in eps], 0.10)
    assert k == 2
    # anchor = episode k-1 = W: 6 steps of FAIL before it, then t = 2 inside W -> 8
    assert recovery_steps(eps, ctg, k, 0.10) == 8

    # Anchor episode failed: recovery starts at episode k=1, after FAIL's 6 steps.
    eps2 = [FAIL] + [GOOD] * 5
    assert recovery_steps(eps2, [CTG] * 6, 1, 0.10) == 6
    # Never lost (k = 0, episode 0 optimal) -> 0;  never recovered -> None.
    assert recovery_steps([GOOD] * 5, [CTG] * 5, 0, 0.10) == 0
    assert recovery_steps(eps, ctg, None, 0.10) is None


def test_segment_bounds():
    assert segment_bounds([0], 100) == [(0, 100)]
    assert segment_bounds([0, 25, 50], 60) == [(0, 25), (25, 50), (50, 60)]
    assert segment_bounds([0, 25, 50], 40) == [(0, 25), (25, 40)]     # change after the end dropped


def test_latency_stats():
    st = latency_stats([1.0, 2.0, 3.0, 4.0])
    assert st["n"] == 4 and st["mean"] == 2.5 and st["median"] == 2.5 and st["max"] == 4.0
    assert st["p95"] == pytest.approx(3.85)
    assert latency_stats([])["mean"] is None


# ---------- whole runs ----------

def test_summary_of_blocked_route_run(tmp_path):
    """MapReplanner on map2, door A closes: episode 0 of Phase 2 costs more than 36 (it finds A
    closed on the way), every later episode is optimal (36)."""
    with RunLogger(tmp_path) as log:
        res = run_single(blocked_route("map2_offices", "A"), "map_replanner",
                         {"map_name": "map2_offices"}, seed=0, phase1=FIXED, phase2_episodes=8,
                         max_extra=0, logger=log, registry=FAKE_AGENTS)
    s = res.summary
    first = s["first_phase2_episode"]
    assert first["cost"] > 36 and first["success"] is True
    assert s["recovery_episodes"] == {"0.05": 1, "0.10": 1, "0.20": 1}
    # (a): anchored in episode 0 -- the first step from which its remaining path is near-optimal,
    # checked independently with the oracle's cost-to-go.
    ep0 = res.phase2[0]
    ctg = oracle_cost_to_go(load_map("map2_offices"), ep0.doors)
    t = first_qualifying_step(ep0.cells, ep0.costs, True, ctg, 0.10)
    assert s["recovery_steps"]["0.10"] == t and 0 < t < first["steps"]
    assert s["phase2"]["excess_cost_total"] == first["excess_cost"] == first["cost"] - 36
    assert s["phase2"]["success_rate"] == 1.0 and s["phase2"]["blocked_total"] == 0
    assert s["tau"] == 3 and s["phase1"]["episodes"] == 3 and s["phase1"]["excess_cost_total"] == 0
    assert s["latency_phase2"]["n"] == s["phase2"]["env_steps"]
    assert len(s["segments"]) == 1
    # summary.json is written and equals the in-memory summary (after the JSON round trip)
    assert read_summary(tmp_path) == json.loads(json.dumps(s))


def test_missed_shortcut_is_not_recovered():
    """MapReplanner on map3 believes B closed and never walks next to it, so it never uses the
    shortcut (22 instead of 18). Recovery must be None. A step metric NOT anchored to (b) would
    call this 'recovered' within the first episode: the end of the old route is optimal."""
    res = run_single(new_shortcut("map3_deadends", "B"), "map_replanner",
                     {"map_name": "map3_deadends"}, seed=0, phase1=FIXED, phase2_episodes=10,
                     max_extra=0, registry=FAKE_AGENTS)
    s = res.summary
    assert all(p.total_cost == 22 for p in res.phase2)
    # 22 > (1 + theta) * 18 for every threshold (19.8, 18.9, 21.6): never recovered.
    assert s["recovery_episodes"] == {"0.05": None, "0.10": None, "0.20": None}
    assert s["recovery_steps"] == {"0.05": None, "0.10": None, "0.20": None}
    # The trap the anchoring avoids: taken alone, the first step of episode 0 from which the rest
    # is near-optimal comes early (the old route's last part is optimal on the new map too).
    ep0 = res.phase2[0]
    ctg = oracle_cost_to_go(load_map("map3_deadends"), ep0.doors)
    assert first_qualifying_step(ep0.cells, ep0.costs, True, ctg, 0.10) < len(ep0.cells)


def test_repeated_changes_give_one_segment_per_toggle():
    res = run_single(repeated("map2_offices", "A", 10, 30), "map_replanner",
                     {"map_name": "map2_offices"}, seed=0, phase1=FIXED, phase2_episodes=30,
                     max_extra=0, registry=FAKE_AGENTS)
    segs = res.summary["segments"]
    assert [g["start_phase2_episode"] for g in segs] == [0, 10, 20]
    assert [g["episodes"] for g in segs] == [10, 10, 10]
    assert [g["oracle_cost"] for g in segs] == [36, 18, 36]
