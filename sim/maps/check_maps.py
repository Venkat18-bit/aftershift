"""Map checker: shortest route cost from S to G for every open/closed combination of the doors,
and the number of distinct shortest routes (to detect ties).

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Only for checking map files while designing them. This is NOT the A* oracle
(agents/astar.py, owned by Jimil Patel).

Run from the repo root:
    python -m sim.maps.check_maps                    # every map in sim/maps/
    python -m sim.maps.check_maps map1_corridors     # one map
"""

import sys
from collections import deque
from itertools import product

from sim.maps.loader import WALL, MAPS_DIR, Cell, MapData, load_map, shortest_route_cost


def count_shortest_routes(grid, start: Cell, goal: Cell, blocked=frozenset()) -> int:
    """Number of distinct shortest routes from start to goal (0 if unreachable).

    Breadth-first search reaches cells in order of distance, so when a cell is expanded
    its count is final. routes[x] = number of shortest routes from start to x, and for
    a neighbour one step further away: routes[next] += routes[cell].
    """
    dist = {start: 0}
    routes = {start: 1}
    frontier = deque([start])
    while frontier:
        cell = frontier.popleft()
        if cell == goal:
            return routes[cell]
        r, c = cell
        for nxt in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            nr, nc = nxt
            if not (0 <= nr < len(grid) and 0 <= nc < len(grid[nr])):
                continue
            if grid[nr][nc] == WALL or nxt in blocked:
                continue
            if nxt not in dist:                      # first time seen: one step further out
                dist[nxt] = dist[cell] + 1
                routes[nxt] = 0
                frontier.append(nxt)
            if dist[nxt] == dist[cell] + 1:          # cell lies on a shortest route to nxt
                routes[nxt] += routes[cell]
    return 0


def initially_closed(m: MapData) -> frozenset[str]:
    """The doors that are closed when an episode starts."""
    return frozenset(d for d, door in m.doors.items() if not door.initially_open)


def door_combination_costs(m: MapData) -> dict[frozenset[str], int | None]:
    """Route cost for each of the 2^n door combinations, keyed by the set of CLOSED doors."""
    door_ids = sorted(m.doors)
    costs = {}
    for states in product((True, False), repeat=len(door_ids)):  # True = open
        closed = frozenset(d for d, is_open in zip(door_ids, states) if not is_open)
        blocked = {m.doors[d].cell for d in closed}
        costs[closed] = shortest_route_cost(m.grid, m.start, m.goal, blocked)
    return costs


def initial_route_count(m: MapData) -> int:
    """Distinct shortest routes with every door in its initial state."""
    blocked = {m.doors[d].cell for d in initially_closed(m)}
    return count_shortest_routes(m.grid, m.start, m.goal, blocked)


def print_report(m: MapData) -> None:
    door_ids = sorted(m.doors)
    start_state = initially_closed(m)
    print(f"{m.name}  ({m.size[0]}x{m.size[1]}, S={m.start}, G={m.goal}, doors {', '.join(door_ids)})")
    print("  " + "".join(f"{d:<8}" for d in door_ids) + "cost")
    for closed, cost in door_combination_costs(m).items():
        states = "".join(f"{'closed' if d in closed else 'open':<8}" for d in door_ids)
        marker = "   <- initial" if closed == start_state else ""
        print(f"  {states}{'unreachable' if cost is None else cost}{marker}")
    n = initial_route_count(m)
    print(f"  shortest routes in the initial state: {n}" + ("   TIE!" if n > 1 else " (unique)"))
    print()


def main(names: list[str]) -> None:
    for name in names or sorted(p.stem for p in MAPS_DIR.glob("*.json")):
        print_report(load_map(name))


if __name__ == "__main__":
    main(sys.argv[1:])
