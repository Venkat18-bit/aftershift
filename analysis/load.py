"""Read one experiment folder (results/<experiment>/) into one record per run, for the analysis.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Works for any seed set (unlike analysis/select_tuning.load_experiment, which is dev-seeds-only by
design). Nothing is written. What each record holds, and where it comes from:
  summary        -- the run's summary.csv row, typed ('' -> None, 'True' -> True, numbers -> float)
  rel_excess     -- Phase-2 excess / (oracle after the change x Phase-2 episodes), the tuning
                    rule's measure (analysis.select_tuning.relative_excess, reused)
  window_costs   -- episode costs from WINDOW_BEFORE episodes before the change to WINDOW_AFTER-1
                    after it (index 0 of Phase 2 = settings.tau), across phase1/prechange/phase2
  window_oracle  -- the oracle cost of the same episodes
  window_success -- 1 / 0 (timed out) for the same episodes
  signature      -- a fingerprint of the Phase-2 trajectory, to count distinct runs: the sequence
                    (phase-2 episode, row, col, action) of every Phase-2 step from steps.csv.gz;
                    the (cost, steps) of every Phase-2 episode if the run has no step file
  step_times     -- Phase-2 total_step_time values (seconds per step), detailed runs only
  opened_door    -- for a door OPENED at the change (new shortcut): its id and cell, the first
                    Phase-2 episode in which the robot observes it open, and the first Phase-2
                    episode in which it enters the door's cell (None = never)
Runs that failed (status != ok) or had not levelled off in Phase 1 (phase1.converged false) are
returned separately as `excluded`, with the reason, and never enter the statistics.
"""

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.select_tuning import relative_excess
from logging_utils.run_logger import (EPISODES_FILE, STEPS_FILE, decode_doors, read_episodes,
                                      read_settings, read_steps)
from sim.maps.loader import load_map

WINDOW_BEFORE = 20     # episodes shown before the change (figure 1)
WINDOW_AFTER = 30      # episodes shown from the change on: Phase-2 episodes 0..29


@dataclass
class RunRecord:
    label: str                 # agent label from the config, e.g. adp_recency_0.95
    agent: str                 # registry name
    map: str
    test: str
    scenario: str              # schedule name, e.g. map2_offices_blocked_route
    seed: int
    tau: int                   # index of the first Phase-2 episode
    run_dir: Path
    summary: dict
    rel_excess: float
    window_costs: np.ndarray
    window_oracle: np.ndarray
    signature: str
    detailed: bool
    step_times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    opened_door: dict | None = None
    window_success: np.ndarray = field(default_factory=lambda: np.zeros(0))   # 1/0/NaN


# ---------- summary.csv ----------

def parse_value(text):
    """summary.csv cell -> Python value: '' -> None, 'True'/'False' -> bool, number -> float,
    anything else stays a string."""
    if text == "":
        return None
    if text in ("True", "False"):
        return text == "True"
    try:
        return float(text)
    except ValueError:
        return text


def read_summary_csv(exp_dir):
    with (Path(exp_dir) / "summary.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_path(exp_dir, run_dir_text):
    """summary.csv stores run_dir with '/' separators; rebuild it with pathlib."""
    return Path(exp_dir).joinpath(*run_dir_text.split("/"))


def exclusion_reason(raw):
    """Why a summary row must not enter the statistics, or None if it is usable."""
    if raw.get("status") != "ok":
        return f"status {raw.get('status')!r}"
    if parse_value(raw.get("phase1.converged", "")) is not True:
        return "phase1 not converged (had not levelled off before the change)"
    return None


# ---------- one run's files ----------

def change_window(episodes, tau, before=WINDOW_BEFORE, after=WINDOW_AFTER):
    """(costs, oracle) for episodes tau-before .. tau+after-1; NaN where the run has no episode.
    Checks that episode tau really is Phase-2 episode 0."""
    by_index = {e["episode"]: e for e in episodes}
    first = by_index.get(tau)
    if first is None or first["phase2_episode"] != 0:
        raise ValueError(f"episode tau={tau} is not Phase-2 episode 0")
    costs = np.full(before + after, np.nan)
    oracle = np.full(before + after, np.nan)
    for i, ep in enumerate(range(tau - before, tau + after)):
        if ep in by_index:
            costs[i] = by_index[ep]["total_cost"]
            oracle[i] = by_index[ep]["oracle_cost"]
    return costs, oracle


def change_window_success(episodes, tau, before=WINDOW_BEFORE, after=WINDOW_AFTER):
    """Success (1 reached the goal, 0 timed out, NaN no episode) for the same window as
    change_window, so a figure can mark episodes whose cost is cut off by the step limit."""
    by_index = {e["episode"]: e for e in episodes}
    out = np.full(before + after, np.nan)
    for i, ep in enumerate(range(tau - before, tau + after)):
        if ep in by_index:
            out[i] = float(by_index[ep]["success"])
    return out


def _digest(items):
    return hashlib.sha1(repr(items).encode("utf-8")).hexdigest()


def steps_signature(phase2_steps, tau):
    """Fingerprint of a Phase-2 trajectory. Episodes are counted from the change (episode - tau),
    so two runs with different tau but the same behaviour after the change get the same one."""
    return "steps:" + _digest([(s["episode"] - tau, s["row"], s["col"], s["action"])
                               for s in phase2_steps])


def episodes_signature(phase2_episodes):
    """Coarser fingerprint for runs without a step file: (cost, steps) of every Phase-2 episode."""
    return "episodes:" + _digest([(e["total_cost"], e["steps"]) for e in phase2_episodes])


def opened_door_use(phase2_steps, tau, door, cell):
    """For a door opened at the change: the Phase-2 episodes in which the robot first observes it
    open and first enters its cell (None = never). Observation = doors adjacent after the step."""
    first_seen = first_used = None
    for s in phase2_steps:
        if first_seen is None and decode_doors(s["observation"]).get(door) is True:
            first_seen = s["episode"] - tau
        if first_used is None and (s["new_row"], s["new_col"]) == cell:
            first_used = s["episode"] - tau
        if first_seen is not None and first_used is not None:
            break
    return {"door": door, "cell": cell, "first_seen": first_seen, "first_used": first_used}


def opened_doors(settings):
    """Doors set OPEN by the (first) change of the schedule: [] for a blocked route."""
    changes = settings["schedule"]["changes"]
    return sorted(d for d, is_open in changes[0]["doors"].items() if is_open) if changes else []


def load_run(exp_dir, raw):
    """One RunRecord from a summary.csv row and the run's folder."""
    run_dir = run_path(exp_dir, raw["run_dir"])
    settings = read_settings(run_dir)
    tau = int(settings["tau"])
    episodes = read_episodes(run_dir)
    phase2_eps = [e for e in episodes if e["phase"] == "phase2"]
    costs, oracle = change_window(episodes, tau)

    detailed = (run_dir / STEPS_FILE).exists()
    step_times = np.zeros(0)
    door_info = None
    doors = opened_doors(settings)
    if len(doors) > 1:
        raise ValueError(f"{run_dir}: {len(doors)} doors opened at once; analysis expects one")
    if detailed:
        p2_steps = [s for s in read_steps(run_dir) if s["phase"] == "phase2"]
        signature = steps_signature(p2_steps, tau)
        step_times = np.array([s["total_step_time"] for s in p2_steps], dtype=float)
        if doors:
            cell = tuple(load_map(settings["map"]).doors[doors[0]].cell)
            door_info = opened_door_use(p2_steps, tau, doors[0], cell)
    else:
        signature = episodes_signature(phase2_eps)

    return RunRecord(
        label=raw["agent_label"], agent=raw["agent"], map=raw["map"], test=raw["test"],
        scenario=raw["schedule"], seed=int(raw["seed"]), tau=tau, run_dir=run_dir,
        summary={k: parse_value(v) for k, v in raw.items()},
        rel_excess=relative_excess(raw),
        window_costs=costs, window_oracle=oracle, signature=signature, detailed=detailed,
        step_times=step_times, opened_door=door_info,
        window_success=change_window_success(episodes, tau))


# ---------- the whole experiment ----------

def load_experiment(exp_dir):
    """Read results/<experiment>/: returns (config, runs, excluded).
    runs     -- RunRecord list, in summary.csv order
    excluded -- [(run_dir text, reason)] for failed or non-converged runs (or a run whose
                episodes.csv is missing)"""
    exp_dir = Path(exp_dir)
    with (exp_dir / "config.json").open(encoding="utf-8") as f:
        config = json.load(f)
    runs, excluded = [], []
    for raw in read_summary_csv(exp_dir):
        reason = exclusion_reason(raw)
        if reason is None and not (run_path(exp_dir, raw["run_dir"]) / EPISODES_FILE).exists():
            reason = "episodes.csv missing"
        if reason is not None:
            excluded.append((raw["run_dir"], reason))
            continue
        runs.append(load_run(exp_dir, raw))
    return config, runs, excluded


def agent_order(config):
    """Agent labels in config order (fixes the order and colours in every table and figure)."""
    return [a.get("label", a["agent"]) for a in config["agents"]]


def scenario_order(config):
    """Schedule names in config order, e.g. map1_corridors_blocked_route."""
    return [Path(p).stem for p in config["schedules"]]
