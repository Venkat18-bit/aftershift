"""Oracle reference: the best possible route cost on the CURRENT true map (team plan section 3).

*** STAND-IN for Jimil Patel's A* oracle (agents/astar.py, Member 1), which is not built yet. ***
It has the interface the runner and metrics use, so the real A* can replace it:
when agents/astar.py provides oracle_cost and oracle_cost_to_go with the same arguments and
return values, replace the two function bodies below by
    from agents.astar import oracle_cost, oracle_cost_to_go
and the tests in tests/test_oracle.py must still pass.

The oracle knows the true door states (an information advantage no agent has), so it is a
BENCHMARK, not a competitor: "excess cost" = an agent's episode cost - oracle_cost.

How it is computed: breadth-first search, shortest_route_cost from sim/maps/loader.py (the map
checker). Every move costs the same c, so the fewest moves times c is the optimal cost, and BFS
finds the fewest moves exactly -- the same answer A* (Hart, Nilsson and Raphael 1968; AIMA Ch. 3)
gives with an admissible heuristic. An optimal route never bumps into a wall or closed door, so
the penalty never appears in the oracle cost. With slips (p > 0) no policy can guarantee this
cost; the oracle is then a lower bound and excess cost includes unavoidable slip cost.

Closed doors are blocked cells (doors are cells on our maps; see sim/maps/loader.py).
Results are cached per (map layout, door states, c): a run asks the same few questions
thousands of times.
"""

from functools import lru_cache

from sim.maps.loader import WALL, shortest_route_cost


def _key(map_data, door_states):
    """A hashable description of the map layout plus door states, for the cache.
    MapData holds a dict, so it cannot be a cache key itself; the grid, start, goal and the
    door cells with their states describe everything the oracle depends on."""
    doors = tuple((d, map_data.doors[d].cell, bool(door_states[d])) for d in sorted(map_data.doors))
    return map_data.grid, map_data.start, map_data.goal, doors


def _blocked(doors):
    """Cells of the closed doors, as shortest_route_cost expects."""
    return frozenset(cell for _, cell, is_open in doors if not is_open)


@lru_cache(maxsize=None)
def _cost(grid, start, goal, doors, cost):
    moves = shortest_route_cost(grid, start, goal, _blocked(doors))
    return None if moves is None else moves * cost


@lru_cache(maxsize=None)
def _cost_to_go(grid, goal, doors, cost):
    blocked = _blocked(doors)
    out = {}
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            cell = (r, c)
            if ch == WALL or cell in blocked:      # the robot can never stand here
                continue
            moves = shortest_route_cost(grid, cell, goal, blocked)
            if moves is not None:                  # cells cut off from G are left out
                out[cell] = moves * cost
    return out


def oracle_cost(map_data, door_states, cost=1.0):
    """STAND-IN for agents/astar.py. Optimal cost from S to G with these door states:
    (fewest moves) * cost. None if G is unreachable (cannot happen on validated maps).

    map_data    -- MapData (sim/maps/loader.py), e.g. GridWorld.map_data
    door_states -- door_id -> is_open for EVERY door, e.g. GridWorld.door_states()
    cost        -- move cost c (GridWorld's `cost`)
    """
    grid, start, goal, doors = _key(map_data, door_states)
    return _cost(grid, start, goal, doors, float(cost))


def oracle_cost_to_go(map_data, door_states, cost=1.0):
    """STAND-IN for agents/astar.py. Optimal remaining cost from EVERY cell the robot can stand on
    to G with these door states: {cell: (fewest moves to G) * cost}; G itself maps to 0.
    Walls, closed-door cells and cells cut off from G are not in the dict.
    The returned dict is shared by the cache: read it, do not change it.
    """
    grid, _, goal, doors = _key(map_data, door_states)
    return _cost_to_go(grid, goal, doors, float(cost))
