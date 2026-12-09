"""Replay logic: the state of one logged run at a point of the synchronized timeline.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Plain functions on app.data.ReplayRun (no drawing, no Streamlit), tested with pytest.

The timeline is a pair (k, t), the same for every panel:
    k -- episode counted from the change: 0 = first episode after it (episode tau), -1 = the last
         episode before it. Aligning on the change keeps agents in step even if their tau differs.
    t -- steps taken so far in that episode: t = 0 shows the robot on its start cell, t = n after
         its n-th move. Episodes differ in length between agents, so the timeline runs to the
         longest one (sync_length); a finished agent stays on its last cell, marked "reached goal"
         or "timed out" exactly as episodes.csv records it.
Everything shown is read from the logs; nothing is simulated again.
"""

from dataclasses import dataclass, field

import numpy as np

from app.data import BLOCKED_CODES
from logging_utils.run_logger import decode_doors

# Status of a panel at (k, t)
MOVING, REACHED_GOAL, TIMED_OUT, NO_EPISODE = "moving", "reached goal", "timed out", "no episode"
BLOCKED_NAMES = {code: name for name, code in BLOCKED_CODES.items()}   # 1 -> "wall", ...


@dataclass(frozen=True)
class Frame:
    """One agent's state after t steps of episode tau + k."""
    k: int
    t: int                                  # requested step (the shared timeline)
    episode: int | None                     # run's episode index, None if it has none at k
    phase: str = ""                         # phase1 | prechange | phase2
    episode_length: int = 0                 # steps the agent took in this episode
    steps: int = 0                          # steps shown = min(t, episode_length)
    robot: tuple[int, int] | None = None    # cell after `steps` steps
    route: tuple = ()                       # cells visited so far, start cell first
    doors: dict = field(default_factory=dict)        # TRUE door states this episode (id -> open)
    doors_seen: dict = field(default_factory=dict)   # doors observed after the last shown step
    cost: float = 0.0                       # sum of step costs so far
    blocked_wall: int = 0                   # failed moves into a wall so far
    blocked_door: int = 0                   # failed moves into a closed door so far
    last_action: str = ""                   # action of the last shown step ("" at t = 0)
    last_blocked: str = ""                  # "", "wall" or "door" for that step
    status: str = NO_EPISODE

    @property
    def blocked_total(self):
        return self.blocked_wall + self.blocked_door


def frame(run, k, t):
    """State of `run` after t steps of Phase-2 episode k (k < 0: before the change)."""
    e = run.episode_for_offset(k)
    if e is None:
        return Frame(k=k, t=t, episode=None)
    ep = run.episodes[e]
    sl = run.episode_slice(e)
    length = sl.stop - sl.start
    n = max(0, min(t, length))                     # steps shown
    shown = slice(sl.start, sl.start + n)

    # Route: the cell before the first step, then the cell after every shown step (a failed move
    # repeats the cell, which is harmless for drawing).
    start = ((int(run.row[sl.start]), int(run.col[sl.start])) if length
             else tuple(run.map.start))
    route = (start,) + tuple(zip(run.new_row[shown].tolist(), run.new_col[shown].tolist()))
    blocked = run.blocked[shown]

    if n < length:
        status = MOVING
    else:
        status = REACHED_GOAL if ep["success"] else TIMED_OUT
    last = sl.start + n - 1
    return Frame(
        k=k, t=t, episode=e, phase=ep["phase"], episode_length=length, steps=n,
        robot=route[-1], route=route,
        doors=decode_doors(ep["doors"]),
        doors_seen=decode_doors(run.observation[last]) if n else {},
        cost=float(run.cost[shown].sum()),
        blocked_wall=int(np.sum(blocked == BLOCKED_CODES["wall"])),
        blocked_door=int(np.sum(blocked == BLOCKED_CODES["door"])),
        last_action=str(run.action[last]) if n else "",
        last_blocked=BLOCKED_NAMES[int(run.blocked[last])] if n else "",
        status=status)


# ---------- the shared timeline ----------

def sync_length(runs, k):
    """Longest episode at offset k among the runs: the step slider runs from 0 to this."""
    lengths = [r.episode_slice(e).stop - r.episode_slice(e).start
               for r in runs if (e := r.episode_for_offset(k)) is not None]
    return max(lengths, default=0)


def offset_range(runs):
    """(first k, last k) for which at least one run has an episode: -tau .. episodes-tau-1."""
    if not runs:
        return 0, 0
    return min(-r.tau for r in runs), max(r.n_episodes - r.tau - 1 for r in runs)


def clamp(value, low, high):
    return max(low, min(high, value))


def jump_to_change():
    """(k, t) of the first step of the first episode after the change."""
    return 0, 0


def play_tick(t, length, by=1):
    """Advance the step by `by` for playback. Returns (new t, finished); playback stops at the end
    of the episode (the longest agent's), so the viewer decides when to move on."""
    new = clamp(t + by, 0, length)
    return new, new >= length


def cost_window(k, k_min, k_max, before=10, after=20, margin=5):
    """(first k, last k) of the episode-cost graph: normally 10 episodes before the change to 20
    after it, widened so the episode shown (k) is always inside with a few neighbours, and cut to
    the episodes the runs have."""
    return max(k_min, min(-before, k - margin)), min(k_max, max(after, k + margin))


def episode_costs(run, k_from, k_to):
    """For the episode-cost graph: (ks, total cost, oracle cost, success) of episodes tau+k_from
    .. tau+k_to that the run has (episodes it lacks are left out)."""
    ks = [k for k in range(k_from, k_to + 1) if run.episode_for_offset(k) is not None]
    eps = [run.episodes[run.episode_for_offset(k)] for k in ks]
    return (np.array(ks, dtype=int),
            np.array([e["total_cost"] for e in eps], dtype=float),
            np.array([e["oracle_cost"] for e in eps], dtype=float),
            np.array([e["success"] for e in eps], dtype=bool))


# ---------- the race view: progress and finishing order ----------

def max_steps(run):
    """The episode step limit from settings.json (env.max_steps), or None if it is not logged."""
    value = run.settings.get("env", {}).get("max_steps")
    return int(value) if value is not None else None


def progress(f, limit):
    """Fraction of the step limit used so far in the frame's episode (0..1); 0 without a limit."""
    if not limit:
        return 0.0
    return min(f.steps / limit, 1.0)


def finishing_order(frames):
    """Who has finished the episode by the current step, from {label: Frame}.

    finished  -- [(place, label, steps)] for agents that REACHED THE GOAL by now, fewest steps
                 first; equal steps share a place (1, 1, 3: standard competition ranking)
    timed_out -- [(label, steps)] for agents whose episode ended at the step limit
    moving    -- labels still on their way at this step
    missing   -- labels with no episode at this point of the run
    Agents keep the given order inside each list (config order)."""
    reached = sorted(((f.episode_length, label) for label, f in frames.items()
                      if f.status == REACHED_GOAL), key=lambda x: x[0])
    finished = []
    for i, (steps, label) in enumerate(reached):
        place = finished[-1][0] if finished and finished[-1][2] == steps else i + 1
        finished.append((place, label, steps))
    return {
        "finished": finished,
        "timed_out": [(label, f.episode_length) for label, f in frames.items()
                      if f.status == TIMED_OUT],
        "moving": [label for label, f in frames.items() if f.status == MOVING],
        "missing": [label for label, f in frames.items() if f.status == NO_EPISODE],
    }


def card_rows(labels, per_row):
    """Agents split into rows of at most `per_row` cards, in order: 4 agents at 4 per row are one
    row; a 5th agent starts the next row."""
    return [list(labels[i:i + per_row]) for i in range(0, len(labels), per_row)]


# One representative per method for the default selection: the base and the middle LSS-LRTA*
# size of Member 1, MCTS, and the ADP family's extremes plus its base. Every agent stays selectable.
DEFAULT_REPLAY = ("astar_replan", "lss_lrta_k30", "mcts", "adp_plain", "adp_recency_0.95",
                  "qlearning_plain")
DEFAULT_COUNT = 6      # used only when an experiment has none of the preferred agents


def default_selection(available, preferred=DEFAULT_REPLAY, count=DEFAULT_COUNT):
    """The agents shown by default, in the experiment's config order (`available`): the preferred
    ones that have runs; if none has, the first `count` agents."""
    chosen = [a for a in available if a in preferred]
    return chosen if chosen else list(available[:count])


# ---------- the grid picture ----------

# Cell codes for the renderer (app/render.py colours them). Higher codes are drawn over lower:
# a route over the floor, the robot over everything.
WALL, FLOOR, DOOR_OPEN, ROUTE, START, GOAL, DOOR_CLOSED, ROBOT = range(8)


def grid_codes(map_data, doors, route=(), robot=None):
    """Integer picture of the grid (rows x cols) for one frame.

    doors -- TRUE door states (id -> open). A closed door is DOOR_CLOSED (drawn red), an open
             door DOOR_OPEN; a door missing from `doors` takes its map default.
    route -- cells visited so far; they cover floor and open doors, but S, G and closed doors
             stay visible (the renderer writes their letters on top).
    """
    rows, cols = map_data.size
    codes = np.full((rows, cols), FLOOR, dtype=int)
    for r, line in enumerate(map_data.grid):
        for c, ch in enumerate(line):
            if ch == "#":
                codes[r, c] = WALL
    for door_id, door in map_data.doors.items():
        is_open = doors.get(door_id, door.initially_open)
        codes[door.cell] = DOOR_OPEN if is_open else DOOR_CLOSED
    for cell in route:
        if codes[cell] in (FLOOR, DOOR_OPEN):
            codes[cell] = ROUTE
    codes[map_data.start] = START
    codes[map_data.goal] = GOAL
    if robot is not None:
        codes[robot] = ROBOT
    return codes
