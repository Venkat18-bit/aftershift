"""Tests for ADP on the real GridWorld maps (agents/adp.py). No slips."""

import pytest

from agents.adp import TransitionModel, value_iteration
from agents.base import ACTIONS
from sim.maps.check_maps import door_combination_costs
from sim.maps.loader import WALL, load_map, shortest_route_cost

MAPS = ["map1_corridors", "map2_offices", "map3_deadends"]

# Row/column change per action. Written out here on purpose (not imported from sim/grid.py),
# so the true model below is an independent check of value iteration, not a copy of the simulator.
STEP = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
COST, PENALTY = 1.0, 1.0   # GridWorld defaults: a move costs 1, a failed move costs 1 + 1


def floor_cells(m, blocked):
    """Every enterable cell: not a wall and not a closed door. Row by row, so the order is fixed."""
    return [(r, c) for r, row in enumerate(m.grid) for c, ch in enumerate(row)
            if ch != WALL and (r, c) not in blocked]


def true_model(m, blocked):
    """The exact model of the building, built from the grid (deterministic, no slips):
    from each enterable cell, each action either moves (cost 1) or hits a wall / closed door /
    grid edge and stays (cost 1 + penalty). One record per (cell, action) gives P = 1."""
    model = TransitionModel()
    cells = set(floor_cells(m, blocked))
    for cell in floor_cells(m, blocked):
        for a in ACTIONS:
            target = (cell[0] + STEP[a][0], cell[1] + STEP[a][1])
            if target in cells:
                model.record(cell, a, target, COST)
            else:
                model.record(cell, a, cell, COST + PENALTY)
    return model


# ---------- value iteration with the TRUE model = BFS shortest costs (team-plan correctness test) ----------

@pytest.mark.parametrize("name", MAPS)
def test_value_iteration_with_true_model_matches_bfs(name):
    m = load_map(name)
    for closed in door_combination_costs(m):          # every open/closed combination of the doors
        blocked = {m.doors[d].cell for d in closed}
        U, sweeps = value_iteration(true_model(m, blocked), goals=[m.goal])
        for cell in floor_cells(m, blocked):
            bfs = shortest_route_cost(m.grid, cell, m.goal, blocked)
            assert bfs is not None, f"{name}: {cell} cut off with {sorted(closed)} closed"
            assert U[cell] == pytest.approx(bfs), f"{name}, closed={sorted(closed)}, cell={cell}"
        assert sweeps < 10_000                         # converged, not stopped by the cap
