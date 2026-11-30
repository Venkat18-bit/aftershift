"""Run logging for all agents (team plan section 6): settings (JSON), steps and episodes (CSV),
algorithm internals (compressed NumPy), metric summary (JSON). Detailed logging can be switched off
for timing runs.

Owner: Shrishail Patil (Member 2) in the team plan; built by Vaenkatakrishnan Srinivasan (Member 3),
who took over the experiment infrastructure. The file formats are shared by every agent and the
dashboard: change them only with team agreement.

One run (one agent, one map, one schedule, one seed) is one folder:
    results/<experiment>/<map>/<test>/<agent>/seed_<n>/        (run_dir_for builds this path)
        settings.json    always   map, schedule, seed, tau, agent parameters, git commit, versions
        episodes.csv     always   one row per episode (EPISODE_COLUMNS)
        summary.json     always   the metrics (experiments/metrics.py)
        steps.csv.gz     detailed one row per step (STEP_COLUMNS), gzip-compressed CSV
        agent_log.npz    detailed the agent's log() at phase boundaries + per-episode scalars

This module only WRITES and READS files. The runner decides what goes in them; with
detailed=False it still keeps what the metrics need in memory, but nothing per step is written,
so file I/O does not distort the timing (team plan section 6).

Encoding (so every file reads back exactly, with the standard library alone):
    booleans -> 1/0;  floats -> repr() (Python's shortest exact round-trip form);
    door states / observations -> "A=1;B=0" in sorted door order ("" if no doors);
    blocked -> "", "wall" or "door";  phase2_episode -> "" before the change.
    gzip is written with mtime=0, so identical runs give byte-identical files.
"""

import csv
import gzip
import io
import json
import platform
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

SETTINGS_FILE = "settings.json"
EPISODES_FILE = "episodes.csv"
STEPS_FILE = "steps.csv.gz"
AGENT_LOG_FILE = "agent_log.npz"
SUMMARY_FILE = "summary.json"

PHASES = ("phase1", "prechange", "phase2")

# Column name -> type used when reading back. Order = column order in the file.
STEP_COLUMNS = {
    "episode": int,          # episode index over the whole run (0-based)
    "phase": str,            # phase1 | prechange | phase2
    "step": int,             # step index within the episode (0-based)
    "row": int, "col": int,  # robot cell BEFORE the step
    "action": str,           # action the agent chose
    "new_row": int, "new_col": int,   # robot cell after the step
    "blocked": str,          # "" (moved), "wall" or "door"
    "slipped": bool,
    "observation": str,      # adjacent doors after the step, "A=1;B=0"
    "at_goal": bool,
    "cost": float,
    "total_step_time": float,  # seconds in act() + observe(), measured by the runner
}

EPISODE_COLUMNS = {
    "episode": int,
    "phase": str,
    "phase2_episode": int,   # episodes since the change (0 = first Phase-2 episode); None before
    "doors": str,            # true door states during the episode, "A=1;B=0"
    "success": bool,         # reached the goal before the step limit
    "total_cost": float,
    "steps": int,
    "blocked_wall": int,     # failed moves into a wall
    "blocked_door": int,     # failed moves into a closed door
    "oracle_cost": float,    # best route cost on the true map this episode (experiments/oracle.py)
    "excess_cost": float,    # total_cost - oracle_cost
    "step_time_sum": float,  # sum of total_step_time over the episode (seconds)
    "step_time_max": float,
}


# ---------- small encoders ----------

def encode_doors(doors: dict[str, bool]) -> str:
    """{"B": False, "A": True} -> "A=1;B=0" (sorted door ids)."""
    return ";".join(f"{d}={int(bool(v))}" for d, v in sorted(doors.items()))


def decode_doors(text: str) -> dict[str, bool]:
    """"A=1;B=0" -> {"A": True, "B": False}; "" -> {}."""
    if not text:
        return {}
    return {d: v == "1" for d, v in (item.split("=") for item in text.split(";"))}


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    return str(value)


def _parse(text, typ):
    if text == "":
        return None if typ is not str else ""
    if typ is bool:
        return text == "1"
    return typ(text)


def _json_default(obj):
    """Let json.dump write NumPy numbers/arrays and tuples-as-lists."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"cannot write {type(obj).__name__} to JSON")


def _write_json(path: Path, data) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, default=_json_default)
        f.write("\n")


# ---------- provenance ----------

# Folder excluded from the "dirty" check: the runner writes its outputs there (the experiment
# folder and config.json are created before the first run starts), so counting it made EVERY sweep
# into a new results folder look dirty, even from a clean commit. Only code and config changes
# should count. Outputs written elsewhere with --out are outside the repo or should be ignored.
RESULTS_DIRNAME = "results"


def _git_info(repo_root: Path) -> dict:
    """Commit hash and whether code/config differ from it, for the repository at repo_root.

    dirty = any modified, staged, deleted or untracked path OUTSIDE results/ (git pathspec
    ":(exclude)results"). An uncommitted new agent file still counts; new run folders do not."""
    def run(*args):
        return subprocess.run(["git", *args], cwd=repo_root, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    try:
        status = run("status", "--porcelain", "--", ".", f":(exclude){RESULTS_DIRNAME}")
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}


@lru_cache(maxsize=1)
def git_info() -> dict:
    """Current git commit and whether code/config have uncommitted changes (results/ excluded,
    see _git_info). "unknown" if git is not available (results must still be writable)."""
    return _git_info(REPO_ROOT)


def environment_info() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform()}


def run_dir_for(out_root, experiment, map_name, test, agent, seed) -> Path:
    """results/<experiment>/<map>/<test>/<agent>/seed_<n>/ (pathlib: same on Windows and macOS)."""
    return Path(out_root) / experiment / map_name / test / agent / f"seed_{seed}"


# ---------- the logger ----------

class RunLogger:
    """Writes the files of one run. Use as a context manager, or call close() at the end.

        with RunLogger(run_dir, detailed=True) as log:
            log.write_settings({...})
            log.log_step({...})            # once per step (ignored when detailed=False)
            log.log_episode({...})         # once per episode
            log.add_agent_log("p1", agent.log())          # phase-boundary snapshots
            log.add_episode_snapshot(agent.log())         # per-episode scalars (detailed only)
            log.write_summary({...})

    detailed=False (timing runs): no steps.csv.gz and no agent_log.npz are written.
    """

    def __init__(self, run_dir, detailed=True):
        self.run_dir = Path(run_dir)
        self.detailed = bool(detailed)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Leftovers from an earlier run in the same folder would mix two runs: remove them.
        for name in (STEPS_FILE, AGENT_LOG_FILE, SUMMARY_FILE):
            (self.run_dir / name).unlink(missing_ok=True)

        self._episodes_file = (self.run_dir / EPISODES_FILE).open("w", encoding="utf-8", newline="")
        self._episodes = csv.writer(self._episodes_file, lineterminator="\n")
        self._episodes.writerow(EPISODE_COLUMNS)

        self._steps_file = None
        self._steps = None
        if self.detailed:
            raw = gzip.GzipFile(self.run_dir / STEPS_FILE, "wb", mtime=0)   # mtime=0: reproducible bytes
            self._steps_file = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            self._steps = csv.writer(self._steps_file, lineterminator="\n")
            self._steps.writerow(STEP_COLUMNS)

        self._agent_logs = {}        # "<prefix>_<key>" -> numeric array
        self._snapshots = []         # per-episode {scalar key: number}
        self._closed = False

    # ----- writers -----

    def write_settings(self, settings: dict) -> None:
        """settings.json: the caller's settings plus git commit, versions and the logging mode."""
        data = dict(settings)
        data["git"] = git_info()
        data["environment"] = environment_info()
        data["detailed_logging"] = self.detailed
        _write_json(self.run_dir / SETTINGS_FILE, data)

    def log_step(self, row: dict) -> None:
        """One step; keys = STEP_COLUMNS (observation may be a dict of door states)."""
        if not self.detailed:
            return
        self._steps.writerow(_fmt(_doors_or_value(row[c])) for c in STEP_COLUMNS)

    def log_episode(self, row: dict) -> None:
        """One episode; keys = EPISODE_COLUMNS (doors may be a dict of door states)."""
        self._episodes.writerow(_fmt(_doors_or_value(row[c])) for c in EPISODE_COLUMNS)

    def add_agent_log(self, prefix: str, log: dict) -> None:
        """Store an agent.log() snapshot under keys "<prefix>_<key>" (e.g. p1_vi_runs).
        Values must be numbers or numeric arrays, so the npz loads without pickle."""
        if not self.detailed:
            return
        for key, value in log.items():
            self._agent_logs[f"{prefix}_{key}"] = _numeric_array(key, value)

    def add_episode_snapshot(self, log: dict) -> None:
        """Keep the SCALAR entries of agent.log() after one episode (arrays are skipped).
        Saved as ep_<key> arrays, one value per episode, so learning/planning cost can be
        followed episode by episode."""
        if not self.detailed:
            return
        self._snapshots.append({k: float(_numeric_array(k, v)) for k, v in log.items()
                                if np.ndim(v) == 0})

    def write_summary(self, summary: dict) -> None:
        _write_json(self.run_dir / SUMMARY_FILE, summary)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._episodes_file.close()
        if self._steps_file is not None:
            self._steps_file.close()
        if self.detailed:
            arrays = dict(self._agent_logs)
            keys = list(dict.fromkeys(k for snap in self._snapshots for k in snap))
            for k in keys:   # a key missing in some episode is NaN there
                arrays[f"ep_{k}"] = np.array([snap.get(k, np.nan) for snap in self._snapshots])
            np.savez_compressed(self.run_dir / AGENT_LOG_FILE, **arrays)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def _doors_or_value(value):
    return encode_doors(value) if isinstance(value, dict) else value


def _numeric_array(key, value):
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"agent log entry {key!r} is {arr.dtype}, not numeric; log() must "
                        "return numbers or numeric arrays so the npz loads without pickle")
    return arr


# ---------- readers ----------

def _read_csv(f, columns):
    reader = csv.DictReader(f)
    if reader.fieldnames != list(columns):
        raise ValueError(f"unexpected columns {reader.fieldnames}")
    return [{c: _parse(row[c], typ) for c, typ in columns.items()} for row in reader]


def read_settings(run_dir) -> dict:
    with (Path(run_dir) / SETTINGS_FILE).open(encoding="utf-8") as f:
        return json.load(f)


def read_summary(run_dir) -> dict:
    with (Path(run_dir) / SUMMARY_FILE).open(encoding="utf-8") as f:
        return json.load(f)


def read_episodes(run_dir) -> list[dict]:
    """episodes.csv as a list of dicts with typed values (doors stay "A=1;B=0"; decode_doors)."""
    with (Path(run_dir) / EPISODES_FILE).open(encoding="utf-8", newline="") as f:
        return _read_csv(f, EPISODE_COLUMNS)


def read_steps(run_dir) -> list[dict]:
    """steps.csv.gz as a list of dicts with typed values."""
    with gzip.open(Path(run_dir) / STEPS_FILE, "rt", encoding="utf-8", newline="") as f:
        return _read_csv(f, STEP_COLUMNS)


def read_agent_log(run_dir) -> dict:
    """agent_log.npz as {key: numpy array} (loaded without pickle)."""
    with np.load(Path(run_dir) / AGENT_LOG_FILE, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
