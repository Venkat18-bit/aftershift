"""Simulator core: grid, four moves with cost c, slips with probability p, failed moves into
closed doors, and the observation rule (robot sees only doors adjacent to its cell).

Owner: Jimil Patel (Member 1). Written by Vaenkatakrishnan Srinivasan (Member 3) with the
team's agreement; reviewed by Jimil. Design: docs/AfterShift_Team_Context.md, section 3.

Usage:
    env = GridWorld("map1_corridors", slip_prob=0.1, seed=3)
    obs = env.reset()                 # Observation at the start cell
    tr = env.step("right")            # Transition: new cell, cost, blocked, slipped, ...
    env.set_door("A", False)          # schedules change doors BETWEEN episodes

Rules (one step):
  1. With probability slip_prob the move slips: it goes to one of the two perpendicular
     directions instead, each with probability 1/2. (Chosen "up" can become "left" or "right".)
  2. The (possibly slipped) move is then tried normally. Entering a wall, leaving the grid,
     or entering a closed door fails: the robot stays and pays cost + penalty.
     Otherwise the robot moves and pays cost.
  3. The episode is done when the robot is on the goal or after max_steps steps.

Randomness comes ONLY from numpy.random.default_rng(seed), so the same seed and the same
actions always give the same transitions, on Windows and macOS alike.
"""

import numpy as np

from agents.base import ACTIONS, Observation, Transition
from sim.maps.loader import WALL, load_map

Cell = tuple[int, int]  # (row, col); row 0 is the top row

# Row/column change for each action. Up decreases the row because row 0 is at the top.
_MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

# The two perpendicular directions a move can slip into (a tuple, so the order is fixed:
# rng.integers(2) == 0 picks the first, 1 picks the second).
_SIDEWAYS = {
    "up": ("left", "right"),
    "down": ("left", "right"),
    "left": ("up", "down"),
    "right": ("up", "down"),
}


class GridWorld:
    """One robot on a saved map with changeable doors.

    Parameters
        map_name   -- file name in sim/maps/ without .json, e.g. "map1_corridors"
        cost       -- cost c > 0 of every move (Team Context: "each move costs c > 0")
        penalty    -- extra cost added when a move fails (wall or closed door). Default 1.0:
                      a bump costs twice a normal move, so it is clearly worse than moving
                      but does not dominate the cost of an episode.
        slip_prob  -- probability p that a move goes sideways (experiments use 0 and 0.1)
        max_steps  -- step limit T; the episode fails after T steps. Default None means
                      4 * rows * cols (900 on 15x15, 2500 on 25x25): far above the longest
                      optimal route on our maps (36), but room for early exploring learners
                      to visit every cell several times. Scales with map size.
        seed       -- seed for numpy.random.default_rng, the only source of randomness
    """

    def __init__(self, map_name, cost=1.0, penalty=1.0, slip_prob=0.0, max_steps=None, seed=0):
        if cost <= 0:
            raise ValueError(f"cost must be > 0, got {cost}")
        if penalty < 0:
            raise ValueError(f"penalty must be >= 0, got {penalty}")
        if not 0.0 <= slip_prob <= 1.0:
            raise ValueError(f"slip_prob must be in [0, 1], got {slip_prob}")

        self._map = load_map(map_name)          # validated MapData (grid, start, goal, doors)
        rows, cols = self._map.size
        if max_steps is None:
            max_steps = 4 * rows * cols
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        self._cost = float(cost)
        self._penalty = float(penalty)
        self._slip_prob = float(slip_prob)
        self._max_steps = int(max_steps)
        self._rng = np.random.default_rng(seed)

        # Door state, door_id -> is_open. Built in SORTED door-id order (not file order), so
        # door_states() and every observation list doors in one canonical order.
        self._door_open = {d: self._map.doors[d].initially_open for d in sorted(self._map.doors)}
        # Reverse lookup, cell -> door_id, to check "is there a door here?" in one step.
        self._door_at = {self._map.doors[d].cell: d for d in self._door_open}

        # Episode state. Set here too, so step() works even if reset() was never called.
        self._cell = self._map.start
        self._steps = 0
        self._done = False

    # ---------- read-only attributes ----------

    @property
    def map_data(self):
        """The validated MapData from sim/maps/loader.py (grid, size, start, goal, doors)."""
        return self._map

    @property
    def start(self) -> Cell:
        return self._map.start

    @property
    def goal(self) -> Cell:
        return self._map.goal

    @property
    def steps(self) -> int:
        """Steps taken in the current episode."""
        return self._steps

    @property
    def max_steps(self) -> int:
        """The step limit T actually in use (after resolving the None default)."""
        return self._max_steps

    # ---------- episodes ----------

    def reset(self) -> Observation:
        """Start a new episode: robot back to the start, step counter to 0.

        Door states are NOT reset: the disruption schedules control doors across episodes.
        """
        self._cell = self._map.start
        self._steps = 0
        self._done = False
        return self._observe()

    def step(self, action: str) -> Transition:
        """Try one move and return what happened (see the rules in the module docstring)."""
        if action not in _MOVES:
            raise ValueError(f"unknown action {action!r}; use one of {ACTIONS}")
        if self._done:
            raise RuntimeError("episode is done; call reset() before stepping again")

        prev = self._cell

        # 1. Slip. One uniform number is drawn every step (even when slip_prob is 0), so the
        #    random stream advances the same way regardless of what happens on the move.
        direction = action
        slipped = bool(self._rng.random() < self._slip_prob)
        if slipped:
            direction = _SIDEWAYS[action][int(self._rng.integers(2))]

        # 2. Try the (possibly sideways) move.
        dr, dc = _MOVES[direction]
        target = (prev[0] + dr, prev[1] + dc)
        blocked = self._blocked_by(target)
        if blocked is None:
            self._cell = target
            cost = self._cost
        else:
            cost = self._cost + self._penalty  # robot stays in prev

        # 3. Count the step and check for the end of the episode.
        self._steps += 1
        self._done = self._cell == self._map.goal or self._steps >= self._max_steps

        return Transition(
            prev_cell=prev,
            action=action,              # the action the agent chose, even if it slipped
            new_cell=self._cell,
            cost=cost,
            blocked=blocked,
            slipped=slipped,
            observation=self._observe(),
            done=self._done,
        )

    # ---------- doors (for the schedules) ----------

    def set_door(self, door_id: str, is_open: bool) -> None:
        """Open or close one door. Meant to be called between episodes by the schedules."""
        if door_id not in self._door_open:
            raise KeyError(f"unknown door {door_id!r}; this map has {list(self._door_open)}")
        self._door_open[door_id] = bool(is_open)

    def door_states(self) -> dict[str, bool]:
        """All doors, door_id -> is_open, sorted by door id. A copy: editing it changes nothing."""
        return dict(self._door_open)

    # ---------- helpers ----------

    def _blocked_by(self, cell: Cell) -> str | None:
        """Why the robot cannot enter `cell`: "wall", "door", or None if it can."""
        r, c = cell
        grid = self._map.grid
        if not (0 <= r < len(grid) and 0 <= c < len(grid[r])) or grid[r][c] == WALL:
            return "wall"  # leaving the grid counts as a wall (our maps have a wall border anyway)
        door = self._door_at.get(cell)
        if door is not None and not self._door_open[door]:
            return "door"
        return None

    def _observe(self) -> Observation:
        """The robot's percept: its cell, whether it is at the goal, and the current state of
        ONLY the doors in its own cell or its 4 neighbouring cells.

        adjacent_doors is a NEW dict every call, in sorted door-id order, so
        (obs.cell, tuple(obs.adjacent_doors.items())) is a canonical state key, and an agent
        that edits the dict cannot change the simulator.
        """
        r, c = self._cell
        visible = {self._cell, (r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)}  # membership only
        adjacent = {d: self._door_open[d]                 # iterates sorted door ids
                    for d in self._door_open if self._map.doors[d].cell in visible}
        return Observation(cell=self._cell, adjacent_doors=adjacent,
                           at_goal=self._cell == self._map.goal)
