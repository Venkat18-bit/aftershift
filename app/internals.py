"""What a run's agent_log.npz holds, prepared for the "Behind the scenes" page.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

agent_log.npz (logging_utils/run_logger.py) holds, for every agent:
    p1_<key>, pre_<key>, end_<key>  the agent's log() at the end of Phase 1, just before the
                                    change, and at the end of the run (numbers or arrays)
    ep_<key>                        the agent's SCALAR log() entries after every episode
                                    (one value per episode; arrays are not kept per episode)
Plain functions only (no Streamlit), tested with pytest. They show what was logged and derive
nothing that was not: a per-episode increment is the difference of a cumulative counter between
two consecutive episodes, nothing more.
"""

from dataclasses import dataclass

import numpy as np

SNAPSHOTS =(("p1", "end of Phase 1"), ("pre", "just before the change"), ("end", "end of the run"))

# Counters that only grow over a run (totals so far). Their per-episode value is the increment.
CUMULATIVE = ("vi_runs", "vi_runs_triggered", "vi_capped", "total_sweeps", "q_updates")


@dataclass
class ViewContext:
    """What every behind-the-scenes view gets (app/views/)."""
    run: object                  # app.data.ReplayRun
    log: dict                    # agent_log.npz
    label: str                   # config label
    name: str                    # display name
    color: str                   # the agent's colour
    k: int                       # selected episode, counted from the change
    k_from: int                  # episode range shown in the per-episode charts
    k_to: int

    @property
    def episode(self):
        return self.run.episode_for_offset(self.k)

    def window(self, values):
        """(ks, values) of a per-episode array restricted to k_from..k_to."""
        tau = self.run.tau
        ks = np.arange(self.k_from, self.k_to + 1)
        return ks, np.asarray(values, dtype=float)[ks + tau]


def episode_counters(log):
    """Names of the per-episode counters (ep_<name>), in the order they were logged."""
    return [k[3:] for k in log if k.startswith("ep_")]


def episode_series(log, name):
    """ep_<name> as a float array (one value per episode), or None if not logged."""
    values = log.get(f"ep_{name}")
    return None if values is None else np.asarray(values, dtype=float)


def increments(cumulative):
    """Per-episode increments of a cumulative counter: episode 0 keeps its own value."""
    cumulative = np.asarray(cumulative, dtype=float)
    return np.diff(cumulative, prepend=0.0)


def episode_value(log, name, episode):
    """This episode's value of a counter: the increment for a cumulative counter, the level (after
    the episode) otherwise. None if not logged or out of range."""
    values = episode_series(log, name)
    if values is None or not 0 <= episode < len(values):
        return None
    return float(increments(values)[episode] if name in CUMULATIVE else values[episode])


def snapshot_rows(log):
    """One row per scalar counter with its p1 / pre / end snapshots (missing ones are None)."""
    names = list(dict.fromkeys(k.split("_", 1)[1] for k in log
                               if k.split("_", 1)[0] in dict(SNAPSHOTS)
                               and np.ndim(log[k]) == 0))
    rows = []
    for name in names:
        row = {"counter": name}
        for prefix, title in SNAPSHOTS:
            value = log.get(f"{prefix}_{name}")
            row[title] = None if value is None else float(value)
        rows.append(row)
    return rows


def describe_keys(log):
    """Every key of agent_log.npz with its shape and what kind of record it is."""
    kinds = {"p1": "snapshot: end of Phase 1", "pre": "snapshot: just before the change",
             "end": "snapshot: end of the run", "ep": "one value per episode"}
    rows = []
    for key, value in log.items():
        prefix = key.split("_", 1)[0]
        kind = kinds.get(prefix, "other")
        if prefix in ("p1", "pre", "end") and np.ndim(value) == 1:
            kind += " (one value per step up to then)"
        rows.append({"key": key, "shape": "×".join(map(str, np.shape(value))) or "scalar",
                     "dtype": str(np.asarray(value).dtype), "kind": kind})
    return rows


def per_step_flag(run, log, key="end_vi_time_step"):
    """Boolean per logged step: True where the per-step array `key` is > 0 (for ADP: value
    iteration ran in that step's observe()). Raises ValueError if its length is not the number
    of logged steps, so it can never be drawn against the wrong steps."""
    values = log.get(key)
    if values is None:
        raise ValueError(f"{key} is not logged")
    values = np.asarray(values)
    if len(values) != len(run.episode):
        raise ValueError(f"{key} has {len(values)} entries but the run has {len(run.episode)} "
                         "logged steps; they cannot be matched")
    return values > 0


def flagged_steps(run, flags, episode):
    """Step numbers (0-based, within `episode`) where `flags` is True."""
    sl = run.episode_slice(episode)
    return np.flatnonzero(flags[sl])
