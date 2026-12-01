"""Why does no agent find the new shortcut? Evidence from the step logs of new-shortcut runs.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

For each new-shortcut run (the door is CLOSED before the change and OPEN after it):
  Before the change (Phase 1 + pre-change episodes, door closed):
    seen_closed_steps / _episodes -- steps (and the episodes they fall in) after which the robot
        was next to the door and observed it closed ("B=0" in the observation)
    bumps / bump_episodes         -- failed moves INTO the door's cell (blocked = "door" and the
        chosen move pointed at the door cell; at p = 0 moves never slip, so the chosen action is
        the direction actually tried)
  After the change (Phase 2, door open):
    min_walk_distance -- the fewest moves from any cell the robot visited to the door's cell, on
        the true Phase-2 map (walls and other closed doors block; 1 = next to the door). This is
        "how close it ever got".
    min_manhattan     -- the same with straight-line grid distance |dr| + |dc|, ignoring walls.
    closest_cell      -- a visited cell at min_walk_distance.
Episode numbers are counted over the whole run (Phase 1 starts at 0).
"""

from logging_utils.run_logger import decode_doors, read_settings, read_steps
from sim.maps.loader import load_map, shortest_route_cost

# Same directions as sim/grid.py (_MOVES there is private, so it is not imported).
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def _episode_list(episodes):
    return ";".join(str(e) for e in sorted(episodes))


def door_visibility(run_dir):
    """The evidence for one new-shortcut run (see the module docstring)."""
    settings = read_settings(run_dir)
    change = settings["schedule"]["changes"][0]["doors"]
    opened = sorted(d for d, is_open in change.items() if is_open)
    if len(opened) != 1:
        raise ValueError(f"{run_dir}: expected one door opened at the change, got {opened}")
    door = opened[0]
    map_data = load_map(settings["map"])
    cell = tuple(map_data.doors[door].cell)
    after = decode_doors(settings["doors_after_change"])
    closed_after = frozenset(tuple(map_data.doors[d].cell) for d, o in after.items() if not o)

    seen_steps, seen_eps, bump_eps = 0, set(), []
    visited_p2 = set()
    for s in read_steps(run_dir):
        here = (s["row"], s["col"])
        if s["phase"] == "phase2":
            visited_p2.add(here)
            visited_p2.add((s["new_row"], s["new_col"]))
            continue
        if decode_doors(s["observation"]).get(door) is False:
            seen_steps += 1
            seen_eps.add(s["episode"])
        dr, dc = MOVES[s["action"]]
        if s["blocked"] == "door" and (here[0] + dr, here[1] + dc) == cell:
            bump_eps.append(s["episode"])

    walk = {c: shortest_route_cost(map_data.grid, c, cell, closed_after) for c in visited_p2}
    reachable = {c: d for c, d in walk.items() if d is not None}
    closest = min(reachable, key=lambda c: (reachable[c], c)) if reachable else None
    return {
        "map": settings["map"], "agent": settings["agent_label"], "seed": settings["seed"],
        "door": door, "door_cell": f"{cell[0]},{cell[1]}",
        "seen_closed_steps": seen_steps, "seen_closed_episodes": len(seen_eps),
        "seen_closed_episode_list": _episode_list(seen_eps),
        "bumps": len(bump_eps), "bump_episode_list": _episode_list(set(bump_eps)),
        "phase2_cells_visited": len(visited_p2),
        "min_walk_distance": reachable[closest] if closest else None,
        "min_manhattan": min(abs(r - cell[0]) + abs(c - cell[1]) for r, c in visited_p2)
                         if visited_p2 else None,
        "closest_cell": f"{closest[0]},{closest[1]}" if closest else None,
    }


def door_rows(runs):
    """door_visibility for every detailed new-shortcut run, in the order given."""
    return [door_visibility(r.run_dir) for r in runs if r.test == "new_shortcut" and r.detailed]
