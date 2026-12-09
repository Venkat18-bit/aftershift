"""Tiny fake agents for testing the runner, logger and metrics. Not used in experiments.

MapReplanner  -- gets the run's map LAYOUT from the runner (map_data, not the current doors); believes the map file's starting
                 door states, updates its belief from the adjacent doors it observes, and always
                 moves to the neighbour with the lowest shortest-path cost-to-go under its belief.
                 Doors in neighbouring cells are visible, so it never bumps into a closed door;
                 when its belief is right its episode cost equals the oracle cost exactly.
MapRecorder   -- keeps the map_data it was created with (tests that the runner passes the map).
EnvRecorder   -- ScriptedAgent that keeps the RunEnv it was created with (Phase-1 doors, move model).
ScriptedAgent -- always the same action (e.g. into a wall): never reaches the goal.
CountingAgent -- ScriptedAgent that counts interface calls and returns a log() with a scalar
                 and an array, to check what the runner calls and logs.
"""

import numpy as np

from agents.base import ACTIONS, Agent
from experiments.oracle import oracle_cost_to_go

_MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


class MapReplanner(Agent):
    name = "map_replanner"

    def __init__(self, map_data):
        self.map_data = map_data
        self.belief = {d: door.initially_open for d, door in self.map_data.doors.items()}

    def _see(self, obs):
        self.belief.update(obs.adjacent_doors)

    def reset(self, observation):
        self._see(observation)

    def act(self, observation):
        ctg = oracle_cost_to_go(self.map_data, self.belief)
        r, c = observation.cell
        best_a, best_h = ACTIONS[0], None
        for a in ACTIONS:                              # ties: first in ACTIONS
            dr, dc = _MOVES[a]
            h = ctg.get((r + dr, c + dc))
            if h is not None and (best_h is None or h < best_h):
                best_a, best_h = a, h
        return best_a

    def observe(self, transition):
        self._see(transition.observation)


class MapRecorder(Agent):
    """Remembers the map_data the runner gave it (to test that every run gets its own map)."""
    name = "map_recorder"

    def __init__(self, map_data):
        self.map_data = map_data

    def reset(self, observation):
        pass

    def act(self, observation):
        return "up"

    def observe(self, transition):
        pass

    def log(self):
        return {"map_rows": len(self.map_data.grid)}


class ScriptedAgent(Agent):
    name = "scripted"

    def __init__(self, action="up"):
        self.action = action

    def reset(self, observation):
        pass

    def act(self, observation):
        return self.action

    def observe(self, transition):
        pass


class CountingAgent(ScriptedAgent):
    name = "counting"

    def __init__(self, action="up"):
        super().__init__(action)
        self.resets = self.acts = self.observes = 0

    def reset(self, observation):
        self.resets += 1

    def act(self, observation):
        self.acts += 1
        return self.action

    def observe(self, transition):
        self.observes += 1

    def log(self):
        return {"observes": self.observes, "trace": np.arange(3, dtype=float)}


class EnvRecorder(ScriptedAgent):
    """ScriptedAgent that keeps the RunEnv the runner gave it (tests that the Phase-1 doors and the
    run's slip_prob / cost / penalty reach the agent)."""
    name = "env_recorder"

    def __init__(self, run_env):
        super().__init__("up")
        self.run_env = run_env


FAKE_AGENTS = {
    "map_replanner": lambda seed, map_data, run_env: MapReplanner(map_data),
    "map_recorder": lambda seed, map_data, run_env: MapRecorder(map_data),
    "env_recorder": lambda seed, map_data, run_env: EnvRecorder(run_env),
    "scripted": lambda seed, map_data, run_env, action="up": ScriptedAgent(action),
    "counting": lambda seed, map_data, run_env, action="up": CountingAgent(action),
    "not_an_agent": lambda seed, map_data, run_env: object(),
}
