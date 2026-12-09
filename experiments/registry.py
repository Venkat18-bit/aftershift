"""Agent registry: agent name -> factory. The runner only ever creates agents through this table,
so any Agent subclass (agents/base.py) can be run by adding ONE line here.

A factory is called as  factory(seed, map_data, **params)  and must return a NEW Agent:
    seed     -- the agent's own random seed (sim/schedules.py derive_seeds(...)["agent"]), independent
                of the simulator's slips. Agents with no randomness (ADP, Q-learning) ignore it;
                MCTS should pass it to numpy.random.default_rng for its rollouts.
    map_data -- the run's MapData (sim/maps/loader.py): the fixed LAYOUT (grid with walls, start,
                goal, door cells and the map file's starting door states). It never holds the live
                door states, so it gives an agent no information about the disruption. Agents that
                plan on a map of the building (A* replanning, LRTA*, LSS-LRTA*, MCTS) use it; ADP
                and Q-learning learn without a map and ignore it. None when make_agent is called
                without a map (e.g. in unit tests of map-free agents).
    params   -- the agent's parameters from the experiment config (JSON object), e.g. {"n_e": 1}.
                The same params are used on every map of a sweep, which is why the map is passed
                separately and not as a parameter.

To add an agent (teammates), import its class and add a line to AGENTS, for example:
    "lrta":      lambda seed, map_data, **p: LRTAAgent(map_data, **p),
    "lss_lrta":  lambda seed, map_data, **p: LSSLRTAAgent(map_data, **p),
    "astar_replan": lambda seed, map_data, **p: AStarReplanAgent(map_data, **p),
    "mcts":      lambda seed, map_data, **p: MCTSAgent(map_data, seed=seed, **p),
    "pure_mc":   lambda seed, map_data, **p: PureMonteCarloAgent(map_data, seed=seed, **p),
"""

from agents.adp import ADPAgent
from agents.astar import AStarReplanAgent
from agents.base import Agent
from agents.lrta import LRTAStarAgent, LSSLRTAStarAgent
from agents.mcts import MCTSAgent, PureMonteCarloAgent
from agents.qlearning import QLearningAgent


def _adp_recency(seed, map_data, **p):
    if p.get("decay") is None:
        raise ValueError("adp_recency needs a 'decay' parameter (team plan range 0.95-0.99)")
    return ADPAgent(**p)


def _search_agent(cls):
    """Factory for MCTS / pure Monte Carlo (Member 2). They plan on a map of the building, so they
    start from map_data's door states (the map file's; the same start as LRTA*, LSS-LRTA* and A*
    replanning) and correct it from the doors they see. The move model they simulate with comes from
    the params: slip_prob, cost and penalty (defaults 0.0, 1.0, 1.0 = the core runs); an experiment
    with slips must give the same slip_prob here as in its config. Uses the agent seed."""
    def factory(seed, map_data, slip_prob=0.0, cost=1.0, penalty=1.0, **p):
        if map_data is None:
            raise ValueError(f"{cls.name} needs the map (make_agent(..., map_data=...))")
        doors = {d: map_data.doors[d].initially_open for d in sorted(map_data.doors)}
        return cls(map_data, doors, slip_prob, cost, penalty, seed=seed, **p)
    return factory


AGENTS = {
    "adp_plain":             lambda seed, map_data, **p: ADPAgent(door_memory=False, **p),
    "adp_door_memory":       lambda seed, map_data, **p: ADPAgent(door_memory=True, **p),
    "adp_recency":           _adp_recency,
    "qlearning_plain":       lambda seed, map_data, **p: QLearningAgent(door_memory=False, **p),
    "qlearning_door_memory": lambda seed, map_data, **p: QLearningAgent(door_memory=True, **p),
    # Member 1 (Jimil). Deterministic, so the agent seed is not used. Params: h0 ("manhattan" or
    # "zero"), lookahead (k, LSS-LRTA* only), cost (default 1.0).
    "lrta":                  lambda seed, map_data, **p: LRTAStarAgent(map_data, **p),
    "lss_lrta":              lambda seed, map_data, **p: LSSLRTAStarAgent(map_data, **p),
    "astar_replan":          lambda seed, map_data, **p: AStarReplanAgent(map_data, **p),
    # Member 2 (Shrishail). Params: n_simulations, epsilon, max_rollout_steps, (MCTS) c, reuse_tree,
    # and the simulated move model slip_prob, cost, penalty.
    "mcts":                  _search_agent(MCTSAgent),
    "pure_mc":               _search_agent(PureMonteCarloAgent),
}


def make_agent(name, params=None, seed=0, registry=None, map_data=None):
    """Create a new agent by name. `registry` defaults to AGENTS (tests pass their own).
    `map_data` is the run's map layout (run_single passes it); see the module docstring."""
    registry = AGENTS if registry is None else registry
    if name not in registry:
        raise KeyError(f"unknown agent {name!r}; registered: {sorted(registry)}")
    agent = registry[name](seed, map_data, **(params or {}))
    if not isinstance(agent, Agent):
        raise TypeError(f"factory for {name!r} returned {type(agent).__name__}, not an Agent")
    return agent
