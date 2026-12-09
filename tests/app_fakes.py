"""Tiny fake experiments for the dashboard tests (app/), written with the real RunLogger so the
tests read exactly the runner's file formats.

The default episode is a real walk on map2_offices: from S (4, 10) down to (6, 10), then a bump
into door B at (7, 10), which is closed in Phase 1 (cost 1 per move + penalty 1 for the bump).
"""

import csv
import json

from logging_utils.run_logger import RunLogger

MAP = "map2_offices"

# (row, col, action, new_row, new_col, blocked, observation, at_goal, cost)
DEFAULT_EPISODE = [
    (4, 10, "down", 5, 10, "", "", False, 1.0),
    (5, 10, "down", 6, 10, "", "B=0", False, 1.0),
    (6, 10, "down", 6, 10, "door", "B=0", False, 2.0),
]

SUMMARY_COLUMNS = ["agent_label", "agent", "schedule", "seed", "status", "run_dir", "map", "test",
                   "phase1.converged"]


def write_run(exp, label, seed, tau, episodes, test="blocked_route", agent=None,
              agent_class="ADPAgent", detailed=True, doors_before="A=1;B=0",
              doors_after="A=0;B=0"):
    """One run folder. `episodes` = list of step lists (tuples as in DEFAULT_EPISODE); episodes
    from index tau on are Phase 2. Returns the summary.csv row."""
    agent = agent or label
    run_dir = exp / MAP / test / label / f"seed_{seed}"
    with RunLogger(run_dir, detailed=detailed) as log:
        for ep, steps in enumerate(episodes):
            k = ep - tau
            phase = "phase2" if k >= 0 else "phase1"
            for i, (r, c, a, nr, nc, blocked, obs, goal, cost) in enumerate(steps):
                log.log_step({"episode": ep, "phase": phase, "step": i, "row": r, "col": c,
                              "action": a, "new_row": nr, "new_col": nc, "blocked": blocked,
                              "slipped": False, "observation": obs, "at_goal": goal,
                              "cost": cost, "total_step_time": 0.001})
            total = sum(s[8] for s in steps)
            log.log_episode({
                "episode": ep, "phase": phase, "phase2_episode": k if k >= 0 else None,
                "doors": doors_after if k >= 0 else doors_before,
                "success": bool(steps and steps[-1][7]), "total_cost": total,
                "steps": len(steps),
                "blocked_wall": sum(s[5] == "wall" for s in steps),
                "blocked_door": sum(s[5] == "door" for s in steps),
                "oracle_cost": 6.0, "excess_cost": total - 6.0,
                "step_time_sum": 0.001 * len(steps), "step_time_max": 0.001})
            log.add_episode_snapshot({"vi_runs": ep + 1, "model_states": 10 + ep})
    (run_dir / "settings.json").write_text(json.dumps({
        "map": MAP, "tau": tau, "agent": {"name": agent, "class": agent_class, "params": {}},
        "schedule": {"name": f"{MAP}_{test}", "map": MAP, "test": test, "changes": []}}),
        encoding="utf-8")
    return {"agent_label": label, "agent": agent, "schedule": f"{MAP}_{test}", "seed": str(seed),
            "status": "ok", "run_dir": f"{MAP}/{test}/{label}/seed_{seed}", "map": MAP,
            "test": test, "phase1.converged": "True"}


def write_experiment(exp, rows, labels, tests=("blocked_route", "new_shortcut"), agents=None):
    """config.json (agents in the order of `labels`) and summary.csv from write_run rows."""
    exp.mkdir(parents=True, exist_ok=True)
    agents = agents or {}
    (exp / "config.json").write_text(json.dumps({
        "agents": [{"label": l, "agent": agents.get(l, l)} for l in labels],
        "schedules": [f"schedules/{MAP}_{t}.json" for t in tests]}), encoding="utf-8")
    with (exp / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return exp
