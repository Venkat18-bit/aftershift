"""Shared agent interface. PROPOSED: the team must agree on this before anyone builds on it.

Every agent (LRTA*, LSS-LRTA*, A*, MCTS, pure Monte Carlo, ADP, Q-learning) subclasses
Agent, so the simulator, logger, runner and dashboard can treat all of them the same way.
Change this file only with team agreement.

This file also defines the two records the simulator (sim/grid.py) hands to agents:
    Observation -- what the robot can see right now
    Transition  -- the full result of one step(action) call
Both are frozen dataclasses: once created they cannot be changed, so an agent cannot
accidentally edit what the simulator reported (and the logger records exactly what happened).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

# The four moves, in a fixed order. Agents should loop over ACTIONS (not a set) so that
# tie-breaking between equally good actions is the same on every run and every machine.
ACTIONS = ("up", "down", "left", "right")


@dataclass(frozen=True)
class Observation:
    """What the robot sees in its current cell (Team Context §3, observation rule).

    The robot only sees doors next to it; it never sees doors further away or future changes.
    Note: frozen but NOT hashable (it holds a dict). An agent that needs a dictionary key for
    its state should build one, e.g. (obs.cell, tuple(obs.adjacent_doors.items())).
    """
    cell: tuple[int, int]            # (row, col) of the robot; row 0 is the top row
    adjacent_doors: dict[str, bool]  # door_id -> is_open, ONLY doors in the 4 neighbouring
                                     # cells or the robot's own cell (empty dict if none)
    at_goal: bool                    # True if the robot stands on the goal G


@dataclass(frozen=True)
class Transition:
    """The result of one step(action): everything an agent and the logger need about that move."""
    prev_cell: tuple[int, int]       # robot cell before the move
    action: str                      # the action the agent CHOSE: "up", "down", "left" or "right"
                                     # (after a slip the robot may have moved another way)
    new_cell: tuple[int, int]        # robot cell after the move (== prev_cell if blocked)
    cost: float                      # cost paid for this step: cost, or cost + penalty if blocked
    blocked: str | None              # None (moved), "wall" or "door" (move failed, robot stayed)
    slipped: bool                    # True if the move went sideways instead of the chosen way
    observation: Observation         # what the robot sees after the move
    done: bool                       # True at the goal or when max_steps is reached


class Agent(ABC):
    """Common interface for all AfterShift agents."""

    name = "base"

    @abstractmethod
    def reset(self, observation):
        """Called at the start of each episode with the first observation."""

    @abstractmethod
    def act(self, observation):
        """Return one action: 'up', 'down', 'left' or 'right'."""

    @abstractmethod
    def observe(self, transition):
        """Receive the result of the last action (new cell, cost, blocked or not, observation)."""

    def log(self):
        """Return a dict of algorithm internals for the logger (estimate updates,
        visit counts, model and values, ...). Default: nothing."""
        return {}
