"""Oracle reference: the best possible route cost on the CURRENT true map (team plan section 3).

The oracle is Jimil Patel's A* (agents/astar.py, Member 1; Hart, Nilsson and Raphael 1968; AIMA
Ch. 3) with the Manhattan heuristic. This module only re-exports it, so the runner, the metrics and
the tests keep importing from one place. Until step 1 of the Member-1 plan, a breadth-first-search
stand-in with the same interface lived here; tests/test_oracle.py describes that interface and
passes against A*.

The oracle knows the true door states (an information advantage no agent has), so it is a
BENCHMARK, not a competitor: "excess cost" = an agent's episode cost - oracle_cost.
An optimal route never bumps into a wall or closed door, so the penalty never appears in the
oracle cost. With slips (p > 0) no policy can guarantee this cost; the oracle is then a lower bound
and excess cost includes unavoidable slip cost.

    oracle_cost(map_data, door_states, cost=1.0)        -- optimal S -> G cost, or None
    oracle_cost_to_go(map_data, door_states, cost=1.0)  -- {cell: optimal cost to G}

Results are cached per (map layout, door states, c); see agents/astar.py.
"""

from agents.astar import oracle_cost, oracle_cost_to_go

__all__ = ["oracle_cost", "oracle_cost_to_go"]
