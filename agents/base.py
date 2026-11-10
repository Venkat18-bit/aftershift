"""Shared agent interface. PROPOSED: the team must agree on this before anyone builds on it.

Every agent (LRTA*, LSS-LRTA*, A*, MCTS, pure Monte Carlo, ADP, Q-learning) subclasses
Agent, so the simulator, logger, runner and dashboard can treat all of them the same way.
Change this file only with team agreement.
"""

from abc import ABC, abstractmethod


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
