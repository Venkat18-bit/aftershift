"""Map checker: shortest route cost from S to G for every open/closed combination of the doors.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Only for checking map files while designing them. This is NOT the A* oracle
(agents/astar.py, owned by Jimil Patel).

Run from the repo root:
    python -m sim.maps.check_maps                    # every map in sim/maps/
    python -m sim.maps.check_maps map1_corridors     # one map
"""

import sys
from itertools import product

from sim.maps.loader import MAPS_DIR, MapData, load_map, shortest_route_cost


def door_combination_costs(m: MapData) -> dict[frozenset[str], int | None]:
    """Route cost for each of the 2^n door combinations, keyed by the set of CLOSED doors."""
    door_ids = sorted(m.doors)
    costs = {}
    for states in product((True, False), repeat=len(door_ids)):  # True = open
        closed = frozenset(d for d, is_open in zip(door_ids, states) if not is_open)
        blocked = {m.doors[d].cell for d in closed}
        costs[closed] = shortest_route_cost(m.grid, m.start, m.goal, blocked)
    return costs


def print_report(m: MapData) -> None:
    door_ids = sorted(m.doors)
    print(f"{m.name}  ({m.size[0]}x{m.size[1]}, S={m.start}, G={m.goal}, doors {', '.join(door_ids)})")
    print("  " + "".join(f"{d:<8}" for d in door_ids) + "cost")
    for closed, cost in door_combination_costs(m).items():
        states = "".join(f"{'closed' if d in closed else 'open':<8}" for d in door_ids)
        print(f"  {states}{'unreachable' if cost is None else cost}")
    print()


def main(names: list[str]) -> None:
    for name in names or sorted(p.stem for p in MAPS_DIR.glob("*.json")):
        print_report(load_map(name))


if __name__ == "__main__":
    main(sys.argv[1:])
