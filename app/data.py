"""Dashboard data layer: find experiments and runs in results/, and load one run for the replay.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Plain functions only (no Streamlit), so they are tested with pytest; the pages wrap them in
st.cache_data. Nothing here writes a file: the dashboard only READS saved results.

Agents and scenarios come from the experiment's config.json (in config order) and its
summary.csv, so a teammate's agent appears on every page as soon as its runs are in the results.
File formats are those of logging_utils/run_logger.py (read with its shared readers).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.load import (agent_order, exclusion_reason, read_summary_csv, run_path,
                           scenario_order)
from logging_utils.run_logger import (AGENT_LOG_FILE, STEPS_FILE, read_agent_log, read_episodes,
                                      read_settings, read_steps)
from sim.maps.loader import MapData, load_map

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
CONFIG_FILE = "config.json"
SUMMARY_CSV = "summary.csv"

# blocked column of steps.csv.gz -> small integer code (kept as an int array for fast counting)
BLOCKED_CODES = {"": 0, "wall": 1, "door": 2}


# ---------- experiments and runs ----------

def list_experiments(results_root=RESULTS_ROOT):
    """Names of the experiment folders under results_root (those with config.json and
    summary.csv), sorted. Analysis-only or half-written folders are left out."""
    root = Path(results_root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if (p / CONFIG_FILE).is_file() and (p / SUMMARY_CSV).is_file())


@dataclass(frozen=True)
class RunInfo:
    """One row of summary.csv: where the run is and whether it is usable."""
    label: str                # agent label from the config, e.g. adp_recency_0.95
    agent: str                # registry name, e.g. adp_recency
    scenario: str             # schedule name, e.g. map2_offices_blocked_route
    seed: int
    run_dir: Path
    problem: str | None       # None, or why analysis.load would exclude the run
    detailed: bool            # has steps.csv.gz (False for --timing runs)


@dataclass
class ExperimentIndex:
    """What one experiment folder holds. Picklable, so st.cache_data can keep it."""
    exp_dir: Path
    config: dict
    agents: list[str]                     # labels, config order
    scenarios: list[str]                  # schedule names, config order (only those with runs)
    runs: dict = field(default_factory=dict)   # (scenario, label, seed) -> RunInfo

    def seeds(self, scenario):
        """Seeds that have at least one run of this scenario, ascending."""
        return sorted({s for (sc, _, s) in self.runs if sc == scenario})

    def agents_with_runs(self, scenario, seed):
        """Labels (config order) that have a run of this scenario and seed."""
        return [a for a in self.agents if (scenario, a, seed) in self.runs]

    def run(self, scenario, label, seed):
        """RunInfo, or None if that agent has no such run."""
        return self.runs.get((scenario, label, seed))

    @property
    def detailed(self):
        """True if any run has a step file (detailed logging); False for a timing experiment."""
        return any(r.detailed for r in self.runs.values())


def index_experiment(exp_dir):
    """Read config.json and summary.csv of results/<experiment>/ into an ExperimentIndex."""
    exp_dir = Path(exp_dir)
    with (exp_dir / CONFIG_FILE).open(encoding="utf-8") as f:
        config = json.load(f)
    runs = {}
    for raw in read_summary_csv(exp_dir):
        folder = run_path(exp_dir, raw["run_dir"])
        info = RunInfo(label=raw["agent_label"], agent=raw["agent"], scenario=raw["schedule"],
                       seed=int(raw["seed"]), run_dir=folder, problem=exclusion_reason(raw),
                       detailed=(folder / STEPS_FILE).is_file())
        runs[(info.scenario, info.label, info.seed)] = info
    present = {sc for (sc, _, _) in runs}
    # Config order first; a scenario that has runs but is not in the config goes at the end.
    scenarios = [s for s in scenario_order(config) if s in present]
    scenarios += sorted(present - set(scenarios))
    labels_present = {label for (_, label, _) in runs}
    agents = [a for a in agent_order(config) if a in labels_present]
    agents += sorted(labels_present - set(agents))
    return ExperimentIndex(exp_dir=exp_dir, config=config, agents=agents, scenarios=scenarios,
                           runs=runs)


# ---------- choices on the pages ----------

def default_choice(options, preferred):
    """`preferred` if it is among the options, else the first option (None if there is none).
    Used for the defaults: core_eval, map 2 blocked route, seed 0."""
    options = list(options)
    if preferred in options:
        return preferred
    return options[0] if options else None


def scenario_label(scenario):
    """Readable name of a schedule, e.g. map2_offices_blocked_route -> "Map 2 (offices), blocked
    route". Unknown maps or tests keep their file names, so new scenarios still show."""
    from analysis.plots import MAP_NAMES, TEST_NAMES   # local: keeps Matplotlib out of data tests
    for test in sorted(TEST_NAMES, key=len, reverse=True):
        suffix = f"_{test}"
        if scenario.endswith(suffix):
            map_name = scenario[: -len(suffix)]
            return f"{MAP_NAMES.get(map_name, map_name)}, {TEST_NAMES[test]}"
    return scenario


# ---------- one run, for the replay ----------

@dataclass
class ReplayRun:
    """Everything the replay needs from one run folder, as NumPy columns.

    Step arrays have one entry per logged step, in file order (episode by episode).
    Steps of episode e are rows ep_start[e] .. ep_end[e]-1 (episodes are numbered 0..n-1).
    """
    run_dir: Path
    settings: dict
    map: MapData
    tau: int                         # index of the first episode after the change
    episodes: list[dict]             # episodes.csv rows, typed (read_episodes)
    # per step
    episode: np.ndarray              # int
    step: np.ndarray                 # int, from 0 within the episode
    row: np.ndarray                  # int, robot cell BEFORE the step
    col: np.ndarray
    action: np.ndarray               # str
    new_row: np.ndarray              # int, robot cell AFTER the step
    new_col: np.ndarray
    blocked: np.ndarray              # int code, BLOCKED_CODES
    observation: list[str]           # doors seen after the step, "A=1;B=0" ("" = none)
    at_goal: np.ndarray              # bool
    cost: np.ndarray                 # float
    # per episode
    ep_start: np.ndarray             # int
    ep_end: np.ndarray               # int (exclusive)

    @property
    def n_episodes(self):
        return len(self.episodes)

    def episode_slice(self, episode):
        """Rows of the step arrays that belong to `episode` (empty if out of range)."""
        if not 0 <= episode < self.n_episodes:
            return slice(0, 0)
        return slice(int(self.ep_start[episode]), int(self.ep_end[episode]))

    def episode_for_offset(self, k):
        """Episode index of Phase-2 episode k (k < 0: before the change), or None if the run has
        no such episode. Aligning on the change keeps agents with different tau in step."""
        e = self.tau + k
        return e if 0 <= e < self.n_episodes else None


def load_replay_run(run_dir):
    """Load one detailed run for the replay. Raises FileNotFoundError for a run without
    steps.csv.gz (a --timing run), and ValueError if the step and episode files disagree."""
    run_dir = Path(run_dir)
    if not (run_dir / STEPS_FILE).is_file():
        raise FileNotFoundError(f"{run_dir}: no {STEPS_FILE} (timing run?); it cannot be replayed")
    settings = read_settings(run_dir)
    episodes = read_episodes(run_dir)
    steps = read_steps(run_dir)

    def column(name, dtype):
        return np.array([s[name] for s in steps], dtype=dtype)

    episode = column("episode", int)
    if len(episode) and np.any(np.diff(episode) < 0):
        raise ValueError(f"{run_dir}: steps are not in episode order")
    for i, ep in enumerate(episodes):
        if ep["episode"] != i:
            raise ValueError(f"{run_dir}: episodes.csv row {i} is episode {ep['episode']}")
    # First and one-past-last step row of every episode (binary search on the sorted column).
    numbers = np.arange(len(episodes))
    ep_start = np.searchsorted(episode, numbers, side="left")
    ep_end = np.searchsorted(episode, numbers, side="right")
    logged = ep_end - ep_start
    expected = np.array([ep["steps"] for ep in episodes], dtype=int)
    if len(episode) and episode[-1] >= len(episodes):
        raise ValueError(f"{run_dir}: steps of episode {episode[-1]} but only "
                         f"{len(episodes)} episodes")
    bad = np.flatnonzero(logged != expected)
    if len(bad):
        e = int(bad[0])
        raise ValueError(f"{run_dir}: episode {e} has {logged[e]} logged steps, "
                         f"episodes.csv says {expected[e]}")

    return ReplayRun(
        run_dir=run_dir, settings=settings, map=load_map(settings["map"]),
        tau=int(settings["tau"]), episodes=episodes,
        episode=episode, step=column("step", int), row=column("row", int),
        col=column("col", int), action=column("action", str),
        new_row=column("new_row", int), new_col=column("new_col", int),
        blocked=np.array([BLOCKED_CODES[s["blocked"]] for s in steps], dtype=int),
        observation=[s["observation"] for s in steps],
        at_goal=column("at_goal", bool), cost=column("cost", float),
        ep_start=ep_start, ep_end=ep_end)


def load_agent_log(run_dir):
    """agent_log.npz as {key: array}, or None if the run has none (timing run)."""
    run_dir = Path(run_dir)
    if not (run_dir / AGENT_LOG_FILE).is_file():
        return None
    return read_agent_log(run_dir)
