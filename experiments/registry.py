"""Agent registry: agent name -> factory. The runner only ever creates agents through this table,
so any Agent subclass (agents/base.py) can be run by adding ONE line here.

A factory is called as  factory(seed, map_data, run_env, **params)  and must return a NEW Agent:
    seed     -- the agent's own random seed (sim/schedules.py derive_seeds(...)["agent"]), independent
                of the simulator's slips. Agents with no randomness (ADP, Q-learning, A*, LRTA*)
                ignore it; MCTS passes it to numpy.random.default_rng for its rollouts.
    map_data -- the run's MapData (sim/maps/loader.py): the fixed LAYOUT (grid with walls, start,
                goal, door cells). Its door states are the map FILE's, which are not always the
                Phase-1 doors (map1 new_shortcut: the schedule closes A), so agents take their
                starting doors from run_env instead. None when make_agent is called without a map
                (e.g. in unit tests of map-free agents).
    run_env  -- a RunEnv (below): what the agent is told about the run before it starts, namely
                the Phase-1 door states ("MCTS gets the initial map", team plan section 3, "Who
                knows what") and the move model of the simulator (slip_prob, cost, penalty).
                It never holds any later door change, so it gives the agent no information about
                the disruption. Agents that plan on a map of the building (A* replanning, LRTA*,
                LSS-LRTA*, MCTS, pure Monte Carlo) use it; ADP and Q-learning learn without a map
                and ignore it. None exactly when map_data is None.
    params   -- the agent's parameters from the experiment config (JSON object), e.g. {"n_e": 1}.
                The same params are used on every map of a sweep, which is why the map is passed
                separately and not as a parameter. slip_prob, cost and penalty are NOT allowed
                here: they come from the experiment config through run_env, so the model an agent
                plans with can never disagree with the simulator it runs in.

To add an agent, import its class and add a line to AGENTS, for example:
    "my_agent":  lambda seed, map_data, run_env, **p: MyAgent(map_data, run_env.phase1_doors, **p),
"""

from dataclasses import dataclass

from agents.adp import ADPAgent
from agents.astar import AStarReplanAgent
from agents.base import Agent
from agents.lrta import LRTAStarAgent, LSSLRTAStarAgent
from agents.mcts import MCTSAgent, PureMonteCarloAgent
from agents.qlearning import QLearningAgent

# Run settings that reach agents only through RunEnv (never as agent params).
RUN_ENV_KEYS = ("slip_prob", "cost", "penalty")


@dataclass(frozen=True)
class RunEnv:
    """What a map-based agent is told before the run starts (experiments/runner.py run_single).

    phase1_doors -- door_id -> is_open in Phase 1 = schedule.door_states(map_data, None): the map
                    file's doors with the schedule's initial_doors applied. Never a later change.
    slip_prob, cost, penalty -- the simulator's move model for this run (GridWorld's settings).
    """
    phase1_doors: dict
    slip_prob: float = 0.0
    cost: float = 1.0
    penalty: float = 1.0

    @classmethod
    def from_map_file(cls, map_data):
        """The map file's doors and the default move model (0 / 1 / 1). Used only when make_agent
        is called directly with a map but no RunEnv (unit tests); the runner always passes one."""
        return cls({d: map_data.doors[d].initially_open for d in sorted(map_data.doors)})


def _adp_recency(seed, map_data, run_env, **p):
    if p.get("decay") is None:
        raise ValueError("adp_recency needs a 'decay' parameter (team plan range 0.95-0.99)")
    return ADPAgent(**p)


def _belief_agent(cls):
    """Factory for A* replanning, LRTA* and LSS-LRTA* (Member 1). They start from the Phase-1 doors
    and plan with the run's move cost. Their planning model is deterministic, so slip_prob and
    penalty are not used (a slip only shows up as an unplanned move, after which they replan)."""
    def factory(seed, map_data, run_env, **p):
        if map_data is None:
            raise ValueError(f"{cls.name} needs the map (make_agent(..., map_data=...))")
        return cls(map_data, initial_doors=run_env.phase1_doors, cost=run_env.cost, **p)
    return factory


def _search_agent(cls):
    """Factory for MCTS / pure Monte Carlo (Member 2). Their BeliefMap starts from the Phase-1 doors
    and simulates moves with the run's slip_prob, cost and penalty. Uses the agent seed."""
    def factory(seed, map_data, run_env, **p):
        if map_data is None:
            raise ValueError(f"{cls.name} needs the map (make_agent(..., map_data=...))")
        return cls(map_data, run_env.phase1_doors, run_env.slip_prob, run_env.cost,
                   run_env.penalty, seed=seed, **p)
    return factory


AGENTS = {
    # Member 3 (Vaenkatakrishnan). Learn without a map: seed, map_data and run_env are not used.
    "adp_plain":             lambda seed, map_data, run_env, **p: ADPAgent(door_memory=False, **p),
    "adp_door_memory":       lambda seed, map_data, run_env, **p: ADPAgent(door_memory=True, **p),
    "adp_recency":           _adp_recency,
    "qlearning_plain":       lambda seed, map_data, run_env, **p: QLearningAgent(door_memory=False, **p),
    "qlearning_door_memory": lambda seed, map_data, run_env, **p: QLearningAgent(door_memory=True, **p),
    # Member 1 (Jimil). Deterministic, so the agent seed is not used. Params: h0 ("manhattan" or
    # "zero"), lookahead (k, LSS-LRTA* only).
    "lrta":                  _belief_agent(LRTAStarAgent),
    "lss_lrta":              _belief_agent(LSSLRTAStarAgent),
    "astar_replan":          _belief_agent(AStarReplanAgent),
    # Member 2 (Shrishail). Params: n_simulations, epsilon, max_rollout_steps, (MCTS) c, reuse_tree.
    "mcts":                  _search_agent(MCTSAgent),
    "pure_mc":               _search_agent(PureMonteCarloAgent),
}


def make_agent(name, params=None, seed=0, registry=None, map_data=None, run_env=None):
    """Create a new agent by name. `registry` defaults to AGENTS (tests pass their own).
    `map_data` is the run's map layout and `run_env` its RunEnv (run_single passes both); see the
    module docstring. With a map but no run_env, RunEnv.from_map_file(map_data) is used."""
    registry = AGENTS if registry is None else registry
    if name not in registry:
        raise KeyError(f"unknown agent {name!r}; registered: {sorted(registry)}")
    params = dict(params or {})
    clash = sorted(set(params) & set(RUN_ENV_KEYS))
    if clash:
        raise ValueError(f"agent params {clash} are run settings: set them in the experiment "
                         "config (the runner gives them to the agent through RunEnv)")
    if map_data is None:
        run_env = None
    elif run_env is None:
        run_env = RunEnv.from_map_file(map_data)
    agent = registry[name](seed, map_data, run_env, **params)
    if not isinstance(agent, Agent):
        raise TypeError(f"factory for {name!r} returned {type(agent).__name__}, not an Agent")
    return agent
