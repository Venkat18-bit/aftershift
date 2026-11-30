# Member 3 notes: map files (sim/maps/)

## Map format, loader and validator
Maps are JSON grids (15×15) with at most 4 doors, each placed on a floor cell. Before any
experiment, every map is checked to make sure G can still be reached from S even with every
door closed, so no disruption can trap the robot. The design cost of every door combination
is recorded with a breadth-first-search checker (a map-design tool, separate from the A* oracle).

## Map 1: corridors
The direct route costs 12; closing door A raises it to 18 (detour via B or C, a tie); closing
all three doors raises it to 24 (outer loop). Simple, symmetric baseline map.

## Maps 2 and 3: offices and dead ends
Two more 15×15 maps were designed for the disruption tests. Each has a unique shortest route
at the start, a door deep on that route whose closure raises the cost by 100% (map2) or 45%
(map3), and a door that starts closed and, when opened, gives a shortcut (cost 6 instead of 18
on map2, 18 instead of 22 on map3). Map3 also has dead-end corridors whose ends look closer to
G than S does by grid distance (3 and 6, against 18), which is where LRTA*-style estimates are
expected to get stuck. The map checker flags any tied shortest routes automatically.

| Map | Initial cost | Door A closed | Shortcut door B opened |
|---|---|---|---|
| map1_corridors | 12 (all doors open) | 18 | n/a |
| map2_offices | 18 | 36 (forces backtracking) | 6 |
| map3_deadends | 22 | 32 (no backtracking) | 18 |

## Design decisions (and why)
- **Doors are cells, not edges.** A door letter sits on a floor cell; open = floor, closed =
  impassable. Simpler to store, draw and check; equivalent to an edge in one-cell corridors.
  The paper's formal view (D ⊆ E) can describe it as the edges into that cell.
- **Unique shortest route at the start.** Gives every agent one clear preferred route to learn
  in Phase 1, so "abandoning the old route" is measurable.
- **Blocked-route door placed deep on the route.** The robot only sees adjacent doors, so it
  discovers the closure late; this makes the cost of outdated behaviour visible.
- **Two kinds of blocked route.** Map2 forces backtracking; map3's detour continues forward.
  Lets us compare which disruption type hurts each algorithm more.
- **Two shortcut sizes.** Map2's is large (6 vs 18), map3's small (18 vs 22): tests whether
  ADP discovers obvious vs subtle improvements (H4).
- **Few doors (2 in maps 2–3).** Enough for both core tests; keeps door-memory ADP small
  (state space grows by 2^doors: ×4 instead of ×16).
- **G reachable with all doors closed** (validator rule), so no schedule can make an episode
  impossible.