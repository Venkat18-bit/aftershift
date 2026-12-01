"""Tests for analysis/door_check.py on a fake new-shortcut run on map 2 (door B at (7, 10),
start S at (4, 10))."""

import json

from analysis.door_check import door_visibility
from logging_utils.run_logger import RunLogger


def step(ep, phase, cell, action, blocked="", observation="", new=None):
    new = new or cell
    return {"episode": ep, "phase": phase, "step": 0, "row": cell[0], "col": cell[1],
            "action": action, "new_row": new[0], "new_col": new[1], "blocked": blocked,
            "slipped": False, "observation": observation, "at_goal": False, "cost": 1.0,
            "total_step_time": 0.0}


def write_run(run_dir, steps):
    with RunLogger(run_dir, detailed=True) as log:
        for s in steps:
            log.log_step(s)
    (run_dir / "settings.json").write_text(json.dumps({
        "map": "map2_offices", "agent_label": "adp_plain", "seed": 0,
        "doors_after_change": "A=1;B=1",
        "schedule": {"changes": [{"phase2_episode": 0, "doors": {"B": True}}]}}))


def test_door_seen_bumped_and_closest_approach(tmp_path):
    steps = [
        step(1, "phase1", (6, 10), "down", blocked="door", observation="B=0"),  # bump into B
        step(1, "phase1", (6, 10), "left", observation="B=0"),                  # sees B, no bump
        step(3, "prechange", (6, 10), "down", blocked="door", observation="B=0"),
        step(4, "phase1", (6, 10), "up", blocked="wall"),          # a wall bump: not counted
        step(5, "phase1", (6, 10), "up", blocked="door"),          # door bump pointing away: not B
        step(9, "phase2", (4, 10), "right", new=(4, 11)),          # S: 3 moves from B
    ]
    write_run(tmp_path, steps)
    r = door_visibility(tmp_path)
    assert (r["door"], r["door_cell"]) == ("B", "7,10")
    assert (r["seen_closed_steps"], r["seen_closed_episodes"]) == (3, 2)
    assert r["seen_closed_episode_list"] == "1;3"
    assert (r["bumps"], r["bump_episode_list"]) == (2, "1;3")
    assert r["phase2_cells_visited"] == 2
    assert r["min_walk_distance"] == 3 and r["closest_cell"] == "4,10"
    assert r["min_manhattan"] == 3          # (4,10) -> (7,10); (4,11) is 4


def test_never_near_door(tmp_path):
    write_run(tmp_path, [step(9, "phase2", (4, 10), "up")])
    r = door_visibility(tmp_path)
    assert r["seen_closed_steps"] == 0 and r["bumps"] == 0 and r["seen_closed_episode_list"] == ""
