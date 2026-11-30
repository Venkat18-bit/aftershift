"""Metrics (team plan section 5), computed for every run from what the runner keeps in memory,
so they are also available in timing runs (detailed logging off).

All measurements are taken after the change (Phase 2). Phase 2 is split into SEGMENTS, one per
door change: a segment runs from a change up to the next change (or the end of Phase 2). The
core tests have one change, so one segment; repeated-change runs have one per toggle, and a
recovery that has not happened by the end of its segment is None (censored).

Thresholds theta = 5%, 10% (the plan's main one) and 20%. An episode is "theta-good" if it
reached the goal and   cost <= (1 + theta) * oracle_cost   (oracle = best route on the true map,
experiments/oracle.py). A tolerance of 1e-9 absorbs floating-point rounding in (1 + theta) * cost.

Recovery (b), episodes -- recovery_episodes:
    the smallest k >= 0 such that segment episodes k, k+1, ..., k+4 are all theta-good
    (CONSECUTIVE = 5). k = number of episodes before sustained recovery; 0 = never lost
    performance; None = no such run of 5 inside the segment.

Recovery (a), steps -- recovery_steps:
    Phase-2 environment steps from the change until the agent starts the final good stretch that
    leads straight into the sustained recovery of (b).
      - k is None             -> None
      - k == 0                -> first qualifying step t of episode 0 (0 if episode 0 is good)
      - k >= 1                -> steps of episodes 0..k-2  +  first qualifying step t of episode k-1,
                                 or all steps before episode k if episode k-1 has none
    A step t of an episode qualifies if the episode reached the goal and the cost actually paid
    from t to the goal is <= (1 + theta) * h*(cell at t), with h* the oracle cost-to-go.
    Why anchored to (b): near the goal every path is optimal (the last step always qualifies), so
    "first step from which the rest is near-optimal", taken alone, would call an agent that never
    takes a new shortcut "recovered" after a few steps. Anchoring to (b) requires the near-optimal
    stretch to be followed by sustained good episodes.

Also per segment: excess cost (sum and mean of cost - oracle_cost), success rate, blocked moves
(wall / door), and the FIRST episode after the change (cost, steps, excess, success) -- in the
scratch runs most of the adaptation cost was in that one episode.
Per run: latency over Phase-2 steps (time in act() + observe()), learning/planning cost
(environment steps and wall time per phase; change of every scalar in the agent's log() during
Phase 2, and its Phase-1 values), Phase-1 cost and levelling measurement.
"""

import numpy as np

from experiments.oracle import oracle_cost_to_go
from sim.maps.loader import load_map

THRESHOLDS = (0.05, 0.10, 0.20)
CONSECUTIVE = 5
_EPS = 1e-9


def _key(theta):
    """JSON-friendly threshold key: 0.1 -> "0.10"."""
    return f"{theta:.2f}"


def is_good(cost, oracle, success, theta):
    return bool(success) and cost <= (1 + theta) * oracle + _EPS


# ---------- recovery ----------

def recovery_episodes(costs, oracles, successes, theta, consecutive=CONSECUTIVE):
    """Recovery (b): smallest k with episodes k..k+consecutive-1 all theta-good, or None."""
    good = [is_good(c, o, s, theta) for c, o, s in zip(costs, oracles, successes)]
    run = 0
    for i, g in enumerate(good):
        run = run + 1 if g else 0
        if run == consecutive:
            return i - consecutive + 1
    return None


def first_qualifying_step(cells, step_costs, success, cost_to_go, theta):
    """First step t whose remaining cost (paid from t to the goal) is <= (1+theta) * h*(cell_t);
    None if the episode did not reach the goal."""
    if not success:
        return None
    remaining = float(sum(step_costs))
    for t, (cell, c) in enumerate(zip(cells, step_costs)):
        if remaining <= (1 + theta) * cost_to_go[cell] + _EPS:
            return t
        remaining -= c
    return len(cells)          # not reached for a successful episode: its last step always qualifies


def recovery_steps(episodes, cost_to_go, k, theta):
    """Recovery (a), see the module docstring.
    episodes   -- list of (cells, step_costs, success) for the segment's episodes
    cost_to_go -- list of h* dicts, one per episode (oracle_cost_to_go for that episode's doors)
    k          -- recovery_episodes for the same theta (None -> None)"""
    if k is None:
        return None
    anchor = 0 if k == 0 else k - 1
    before = sum(len(cells) for cells, _, _ in episodes[:anchor])
    cells, step_costs, success = episodes[anchor]
    t = first_qualifying_step(cells, step_costs, success, cost_to_go[anchor], theta)
    if t is None:                       # anchor episode failed: recovery starts with episode k
        return before + len(cells)
    return before + t


# ---------- segments and the run summary ----------

def segment_bounds(change_episodes, n_phase2):
    """[(start, end), ...] Phase-2 episode ranges, one per change, end exclusive."""
    starts = [c for c in change_episodes if c < n_phase2]
    return [(s, starts[i + 1] if i + 1 < len(starts) else n_phase2) for i, s in enumerate(starts)]


def segment_metrics(rows, episodes, cost_to_go, thresholds=THRESHOLDS):
    """Metrics for one segment.
    rows       -- the segment's episode rows (episodes.csv dicts)
    episodes   -- (cells, step_costs, success) per episode, same order
    cost_to_go -- h* dict per episode"""
    costs = [r["total_cost"] for r in rows]
    oracles = [r["oracle_cost"] for r in rows]
    successes = [r["success"] for r in rows]
    excess = [r["excess_cost"] for r in rows]
    rec_ep, rec_st = {}, {}
    for theta in thresholds:
        k = recovery_episodes(costs, oracles, successes, theta)
        rec_ep[_key(theta)] = k
        rec_st[_key(theta)] = recovery_steps(episodes, cost_to_go, k, theta)
    first = rows[0]
    return {
        "start_phase2_episode": first["phase2_episode"],
        "episodes": len(rows),
        "doors": first["doors"],
        "oracle_cost": first["oracle_cost"],
        "recovery_episodes": rec_ep,
        "recovery_steps": rec_st,
        "excess_cost_total": float(sum(excess)),
        "excess_cost_mean": float(np.mean(excess)),
        "success_rate": float(np.mean(successes)),
        "blocked_wall": int(sum(r["blocked_wall"] for r in rows)),
        "blocked_door": int(sum(r["blocked_door"] for r in rows)),
        "blocked_total": int(sum(r["blocked_wall"] + r["blocked_door"] for r in rows)),
        "env_steps": int(sum(r["steps"] for r in rows)),
        "first_episode": {"cost": first["total_cost"], "steps": first["steps"],
                          "excess_cost": first["excess_cost"], "success": first["success"]},
    }


def latency_stats(times):
    """Mean, median, 95th percentile and max of per-step computation time (seconds)."""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"n": int(t.size), "mean": float(t.mean()), "median": float(np.median(t)),
            "p95": float(np.percentile(t, 95)), "max": float(t.max())}


def summarize(result, thresholds=THRESHOLDS):
    """The summary.json of one run, from a RunResult (experiments/runner.py)."""
    s = result.settings
    map_data = load_map(s["map"])
    cost = s["env"]["cost"]
    p2_rows = [r for r in result.episodes if r["phase"] == "phase2"]
    p1_rows = [r for r in result.episodes if r["phase"] == "phase1"]
    trace = result.phase2
    ctg = [oracle_cost_to_go(map_data, ep.doors, cost) for ep in trace]
    eps = [(ep.cells, ep.costs, ep.success) for ep in trace]

    changes = [ch["phase2_episode"] for ch in s["schedule"]["changes"]]
    segments = [segment_metrics(p2_rows[a:b], eps[a:b], ctg[a:b], thresholds)
                for a, b in segment_bounds(changes, len(p2_rows))]

    pre, end = result.agent_scalars.get("pre", {}), result.agent_scalars.get("end", {})
    first = segments[0]
    return {
        "map": s["map"], "test": s["schedule"]["test"], "schedule": s["schedule"]["name"],
        "agent": s["agent"]["name"], "seed": s["seed"], "tau": s["tau"],
        "thresholds": [_key(t) for t in thresholds],
        # The first (for core tests: only) change, at the top level for easy tables.
        "recovery_episodes": first["recovery_episodes"],
        "recovery_steps": first["recovery_steps"],
        "first_phase2_episode": first["first_episode"],
        "phase2": {
            "episodes": len(p2_rows),
            "env_steps": int(sum(r["steps"] for r in p2_rows)),
            "success_rate": float(np.mean([r["success"] for r in p2_rows])),
            "excess_cost_total": float(sum(r["excess_cost"] for r in p2_rows)),
            "excess_cost_mean": float(np.mean([r["excess_cost"] for r in p2_rows])),
            "blocked_wall": int(sum(r["blocked_wall"] for r in p2_rows)),
            "blocked_door": int(sum(r["blocked_door"] for r in p2_rows)),
            "blocked_total": int(sum(r["blocked_wall"] + r["blocked_door"] for r in p2_rows)),
        },
        "segments": segments,
        "latency_phase2": latency_stats(result.step_times.get("phase2", [])),
        "latency_phase1": latency_stats(result.step_times.get("phase1", [])),
        "phase1": {
            "episodes": len(p1_rows),
            "total_cost": float(sum(r["total_cost"] for r in p1_rows)),
            "excess_cost_total": float(sum(r["excess_cost"] for r in p1_rows)),
            "first_levelled": s.get("phase1_first_levelled"),
            "levelled_after": s.get("phase1_levelled_after"),
            "converged": s.get("phase1_converged"),
            "steps_to_level": s.get("phase1_steps_to_level"),
        },
        "learning_cost": {
            "env_steps": dict(result.env_steps),
            "wall_time": dict(result.wall_time),
            "agent_phase1": dict(result.agent_scalars.get("p1", {})),
            "agent_phase2_delta": {k: end[k] - pre.get(k, 0.0) for k in end},
        },
    }
