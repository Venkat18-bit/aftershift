"""Agent registry: agent name -> factory. The runner only ever creates agents through this table,
so any Agent subclass (agents/base.py) can be run by adding ONE line here.

A factory is called as  factory(seed, **params)  and must return a NEW Agent:
    seed   -- the agent's own random seed (sim/schedules.py derive_seeds(...)["agent"]), independent
              of the simulator's slips. Agents with no randomness (ADP, Q-learning) ignore it;
              MCTS should pass it to numpy.random.default_rng for its rollouts.
    params -- the agent's parameters from the experiment config (JSON object), e.g. {"n_e": 1}.

To add an agent (teammates), import its class and add a line to AGENTS, for example:
    "lrta":      lambda seed, **p: LRTAAgent(**p),
    "lss_lrta":  lambda seed, **p: LSSLRTAAgent(**p),
    "astar_replan": lambda seed, **p: AStarReplanAgent(**p),
    "mcts":      lambda seed, **p: MCTSAgent(seed=seed, **p),
    "pure_mc":   lambda seed, **p: PureMonteCarloAgent(seed=seed, **p),
"""

from agents.adp import ADPAgent
from agents.base import Agent
from agents.qlearning import QLearningAgent


def _adp_recency(seed, **p):
    if p.get("decay") is None:
        raise ValueError("adp_recency needs a 'decay' parameter (team plan range 0.95-0.99)")
    return ADPAgent(**p)


AGENTS = {
    "adp_plain":             lambda seed, **p: ADPAgent(door_memory=False, **p),
    "adp_door_memory":       lambda seed, **p: ADPAgent(door_memory=True, **p),
    "adp_recency":           _adp_recency,
    "qlearning_plain":       lambda seed, **p: QLearningAgent(door_memory=False, **p),
    "qlearning_door_memory": lambda seed, **p: QLearningAgent(door_memory=True, **p),
    # Member 1 (Jimil): "lrta", "lss_lrta", "astar_replan"   -- add here when agents/lrta.py and
    #                                                           agents/astar.py are ready
    # Member 2 (Shrishail): "mcts", "pure_mc"               -- add here when agents/mcts.py is ready
}


def make_agent(name, params=None, seed=0, registry=None):
    """Create a new agent by name. `registry` defaults to AGENTS (tests pass their own)."""
    registry = AGENTS if registry is None else registry
    if name not in registry:
        raise KeyError(f"unknown agent {name!r}; registered: {sorted(registry)}")
    agent = registry[name](seed, **(params or {}))
    if not isinstance(agent, Agent):
        raise TypeError(f"factory for {name!r} returned {type(agent).__name__}, not an Agent")
    return agent
