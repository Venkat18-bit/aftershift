"""A* search (AIMA Ch. 3; Hart, Nilsson and Raphael 1968) and the oracle built on it.

Owner: Jimil Patel (Member 1)
Contents:
  * A* search and the oracle (the best possible route cost on the CURRENT TRUE map, team plan
    section 3) -- used by the runner and metrics through experiments/oracle.py.
  * DoorBelief -- what an agent believes about the doors (shared by A* replanning, LRTA*, LSS-LRTA*).
  * AStarReplanAgent -- the base comparison for LRTA* / LSS-LRTA*: A* replanning from scratch on
    the agent's current belief of the map.
See docs/AfterShift_Team_Context.md for the agreed design.

A* in one paragraph (AIMA 4th ed., Section 3.5.2). A* is best-first search ordered by

    f(n) = g(n) + h(n)

    g(n) -- cost of the cheapest path found so far from the start to n
    h(n) -- heuristic: an estimate of the cheapest cost from n to the goal

It always expands the frontier cell with the lowest f. If h never overestimates (h is ADMISSIBLE),
the first time the goal is taken off the frontier its g is the optimal cost. On our grid every move
costs c and goes up, down, left or right, so

    h(n) = c * (|row(n) - row(G)| + |col(n) - col(G)|)          (Manhattan distance times c)

is admissible: any route needs at least that many moves, walls and doors can only add more. It is
also CONSISTENT (h(n) <= c + h(n') for neighbours n, n'): one move changes the Manhattan distance by
exactly 1. Consistency means a cell's g is already optimal when it is expanded.

Grid conventions are those of sim/grid.py: cells are (row, col), row 0 is the top, walls are "#",
closed doors are cells the robot cannot enter. Neighbours are always generated in the order of
agents.base.ACTIONS (up, down, left, right), and frontier ties are broken by insertion order (a
counter), so every search is exactly reproducible -- no sets are ever iterated.
"""

import heapq
from functools import lru_cache

import numpy as np

from agents.base import ACTIONS, Agent
from sim.maps.loader import WALL

Cell = tuple[int, int]

# Row/column change of each action, the same as sim/grid.py. Kept in ACTIONS order.
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


# ---------- grid helpers ----------

def manhattan(a: Cell, b: Cell) -> int:
    """Number of moves between a and b on an empty grid: |dr| + |dc|."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def passable(grid, cell: Cell, blocked=frozenset()) -> bool:
    """True if the robot can stand on `cell`: inside the grid, not a wall, not a closed door."""
    r, c = cell
    return (0 <= r < len(grid) and 0 <= c < len(grid[r])
            and grid[r][c] != WALL and cell not in blocked)


def neighbours(grid, cell: Cell, blocked=frozenset()):
    """The passable neighbours of `cell`, as (action, neighbour) pairs in ACTIONS order."""
    r, c = cell
    out = []
    for a in ACTIONS:
        dr, dc = MOVES[a]
        nxt = (r + dr, c + dc)
        if passable(grid, nxt, blocked):
            out.append((a, nxt))
    return out


# ---------- A* ----------

def astar(grid, start: Cell, goal: Cell, blocked=frozenset(), cost=1.0, h=None):
    """A* graph search from start to goal (AIMA Fig. 3.7 best-first search with f = g + h).

    grid    -- tuple of row strings (MapData.grid)
    start   -- (row, col) to search from
    goal    -- (row, col) to reach
    blocked -- cells that cannot be entered (closed doors). Only used for membership tests.
    cost    -- cost c of every move
    h       -- heuristic function cell -> estimated cost to goal. Default: c * Manhattan distance.

    Returns (path, path_cost, expansions):
        path        -- list of cells from start to goal inclusive, or None if goal is unreachable
        path_cost   -- (number of moves) * c, or None if unreachable
        expansions  -- how many cells were expanded (taken off the frontier and their neighbours
                       generated). A measure of search effort, logged by the agents.

    Details, following AIMA's `reached` table version of best-first search:
      * `g` (AIMA's `reached`) maps each cell to the cheapest path cost found so far.
      * A cell is pushed again whenever a cheaper path to it is found. The old heap entry is not
        removed (heapq cannot do that); it is recognised as STALE when popped (its g is larger
        than g[cell]) and skipped. This keeps A* correct even for a heuristic that is admissible
        but not consistent (LSS-LRTA* later searches with learned estimates).
      * The goal test is done when a cell is POPPED, not when it is generated: only then is its g
        guaranteed optimal.
      * Heap entries are (f, counter, g, cell). The counter breaks ties in f by insertion order,
        so the search never compares cells and is identical on every run and machine.
    """
    if h is None:
        def h(cell):
            return cost * manhattan(cell, goal)
    if not passable(grid, start, blocked) or not passable(grid, goal, blocked):
        return None, None, 0

    g = {start: 0.0}                    # best path cost found so far to each reached cell
    parent = {start: None}              # back-pointers to rebuild the path
    counter = 0
    frontier = [(h(start), counter, 0.0, start)]
    expansions = 0
    while frontier:
        _, _, g_cell, cell = heapq.heappop(frontier)
        if g_cell > g[cell]:            # stale entry: a cheaper path to cell was found later
            continue
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            path.reverse()
            # Every move costs c, so the cost is (moves) * c. Computed this way (not by summing
            # c repeatedly) so it is exactly the same number as the oracle's and the BFS checker's.
            return path, (len(path) - 1) * cost, expansions
        expansions += 1
        for _, nxt in neighbours(grid, cell, blocked):
            new_g = g_cell + cost
            if nxt not in g or new_g < g[nxt]:
                g[nxt] = new_g
                parent[nxt] = cell
                counter += 1
                heapq.heappush(frontier, (new_g + h(nxt), counter, new_g, nxt))
    return None, None, expansions


def cost_to_go_all(grid, goal: Cell, blocked=frozenset()) -> dict:
    """Fewest moves from EVERY passable cell to `goal`: {cell: moves}; goal -> 0.

    This is A* with h = 0 (uniform-cost search, i.e. Dijkstra's algorithm) run BACKWARDS from the
    goal and without a goal test, so it settles every reachable cell. Why backwards: moves on the
    grid are reversible (if a -> b is possible, so is b -> a, at the same cost), so the cheapest
    route from a cell TO the goal has the same cost as the cheapest route FROM the goal to it. One
    search therefore answers the question for all cells at once; running A* separately from each
    of the ~100 cells would repeat the same work (tests/test_astar.py checks both agree).
    Why h = 0: with many targets (every cell) there is no single goal for a heuristic to aim at.
    Cells that cannot reach the goal are left out.
    """
    if not passable(grid, goal, blocked):
        return {}
    dist = {goal: 0}                    # settled or tentative number of moves
    counter = 0
    frontier = [(0, counter, goal)]
    while frontier:
        d, _, cell = heapq.heappop(frontier)
        if d > dist[cell]:              # stale entry
            continue
        for _, nxt in neighbours(grid, cell, blocked):
            if nxt not in dist or d + 1 < dist[nxt]:
                dist[nxt] = d + 1
                counter += 1
                heapq.heappush(frontier, (d + 1, counter, nxt))
    return dist


# ---------- the oracle (used by experiments/oracle.py, the runner and the metrics) ----------
#
# The oracle knows the TRUE door states, an information advantage no agent has, so it is a
# benchmark, not a competitor: "excess cost" = an agent's episode cost - oracle_cost.
# With slips (p > 0) no policy can guarantee this cost; it is then a lower bound.
# Results are cached per (map layout, door states, c): a run asks the same few questions
# thousands of times (once per episode, and the cost-to-go table for the metrics).

def _key(map_data, door_states):
    """A hashable description of the layout plus the door states, for the cache. MapData holds a
    dict, so it cannot be a cache key itself; grid, start, goal and the door cells with their
    states are everything the oracle depends on. Doors are sorted, so the order of door_states
    does not matter."""
    doors = tuple((d, map_data.doors[d].cell, bool(door_states[d])) for d in sorted(map_data.doors))
    return map_data.grid, map_data.start, map_data.goal, doors


def _closed_cells(doors):
    """The cells of the closed doors: the cells A* may not enter."""
    return frozenset(cell for _, cell, is_open in doors if not is_open)


@lru_cache(maxsize=None)
def _cost(grid, start, goal, doors, cost):
    _, moves, _ = astar(grid, start, goal, _closed_cells(doors), cost=1.0)
    return None if moves is None else moves * cost


@lru_cache(maxsize=None)
def _cost_to_go(grid, goal, doors, cost):
    moves = cost_to_go_all(grid, goal, _closed_cells(doors))
    return {cell: m * cost for cell, m in moves.items()}


def oracle_cost(map_data, door_states, cost=1.0):
    """Optimal cost from S to G with these door states, found by A* with the Manhattan heuristic:
    (fewest moves) * cost. None if G is unreachable (cannot happen on validated maps).

    map_data    -- MapData (sim/maps/loader.py), e.g. GridWorld.map_data
    door_states -- door_id -> is_open for EVERY door, e.g. GridWorld.door_states()
    cost        -- move cost c (GridWorld's `cost`)
    """
    grid, start, goal, doors = _key(map_data, door_states)
    return _cost(grid, start, goal, doors, float(cost))


def oracle_cost_to_go(map_data, door_states, cost=1.0):
    """Optimal remaining cost from EVERY cell the robot can stand on to G with these door states:
    {cell: (fewest moves to G) * cost}; G itself maps to 0. Walls, closed-door cells and cells cut
    off from G are not in the dict. The returned dict is shared by the cache: read it, do not
    change it.
    """
    grid, _, goal, doors = _key(map_data, door_states)
    return _cost_to_go(grid, goal, doors, float(cost))


# ---------- what an agent believes about the doors ----------

class DoorBelief:
    """The map as an agent believes it to be (team plan section 3, "Who knows what").

    An agent is given the fixed LAYOUT by the runner (map_data: walls, start, goal, door cells) and
    the door states of PHASE 1 (initial_doors = schedule.door_states(map_data, None), the building
    before the change; experiments/registry.py RunEnv). It is NOT given the live door states or any
    later change. So its belief is:

        believed_open[d] = the state of door d the LAST time the agent saw it,
                           or its Phase-1 state if it has never seen d.

    initial_doors=None (direct use in unit tests) falls back to the map file's initially_open
    values. They differ from Phase 1 only on map1 new_shortcut, where the schedule closes A.

    The robot sees only doors in its own cell or its 4 neighbouring cells (obs.adjacent_doors), so
    a door far away can be believed open while it is in fact closed, or the reverse. That stale
    belief is exactly what the disruption experiments measure.

    Shared by AStarReplanAgent, LRTAStarAgent and LSSLRTAStarAgent, so all three plan on the same
    information.
    """

    def __init__(self, map_data, initial_doors=None):
        self.grid = map_data.grid
        self.start = map_data.start
        self.goal = map_data.goal
        ids = sorted(map_data.doors)                       # canonical order, as in sim/grid.py
        self.door_cell = {d: map_data.doors[d].cell for d in ids}
        if initial_doors is None:
            initial_doors = {d: map_data.doors[d].initially_open for d in ids}
        if set(initial_doors) != set(ids):
            raise ValueError(f"initial_doors must name every door {ids}, got {sorted(initial_doors)}")
        self.believed_open = {d: bool(initial_doors[d]) for d in ids}
        self.changes = 0                                   # how many times a belief was corrected

    def update(self, observation) -> bool:
        """Overwrite the belief with the doors visible now. Returns True if any belief changed."""
        changed = False
        for d, is_open in observation.adjacent_doors.items():
            if self.believed_open[d] != is_open:
                self.believed_open[d] = is_open
                self.changes += 1
                changed = True
        return changed

    def blocked(self) -> frozenset:
        """Cells of the doors believed closed (only used for membership tests, never iterated)."""
        return frozenset(self.door_cell[d] for d, is_open in self.believed_open.items() if not is_open)

    def passable(self, cell) -> bool:
        return passable(self.grid, cell, self.blocked())

    def neighbours(self, cell):
        """Believed-passable neighbours of `cell` as (action, cell) pairs, in ACTIONS order."""
        return neighbours(self.grid, cell, self.blocked())


# ---------- A* replanning agent (base comparison for LRTA* and LSS-LRTA*) ----------

class AStarReplanAgent(Agent):
    """A* replanning FROM SCRATCH on the agent's current belief of the map (team plan section 4,
    Member 1 "Comparisons": both LRTA* variants vs A* replanning from scratch).

    Behaviour:
      * It plans a complete route from its cell to G with A* (Manhattan heuristic) on its belief.
      * It follows that route, one move per act().
      * It throws the route away and plans again FROM SCRATCH (nothing is reused between plans)
        when (a) a new episode starts, (b) an observation changes its belief about a door (e.g. it
        arrives next to a door on its route and sees it closed), or (c) the robot is no longer on
        the route (a slip moved it sideways).
    Doors next to the robot are always visible before it moves, so it never bumps into a closed
    door on purpose; only a slip can make it bump.

    It learns nothing except door states: all planning effort is repeated every time. That is the
    contrast with LRTA* / LSS-LRTA*, which spend little effort per move but keep what they learn in
    their H table.

    Parameters
        map_data      -- MapData from the runner (layout only)
        cost          -- move cost c used for planning (the runner passes the run's cost)
        initial_doors -- Phase-1 door states from the runner (DoorBelief); None = map file's
    """

    name = "astar_replan"

    def __init__(self, map_data, cost=1.0, initial_doors=None):
        if cost <= 0:
            raise ValueError(f"cost must be > 0, got {cost}")
        self.cost = float(cost)
        self.belief = DoorBelief(map_data, initial_doors)
        self._plan = None          # cells from where the plan was made to G (None: no plan)
        self._pos = 0              # index of the robot's cell in _plan
        self._pending = "episode"  # reason the next act() must replan; None = keep following
        # Counters over the agent's whole life (all episodes).
        self._replans = {"episode": 0, "door": 0, "off_path": 0}
        self._expansions = []      # A* expansions of every plan, in order
        self._no_path = 0

    # ----- Agent interface -----

    def reset(self, observation):
        self.belief.update(observation)
        self._plan = None
        self._pending = "episode"

    def act(self, observation):
        cell = observation.cell
        if self._pending is None and not self._on_plan(cell):
            self._pending = "off_path"
        if self._pending is not None:
            self._replan(cell, self._pending)
            self._pending = None
        return action_to(cell, self._plan[self._pos + 1])

    def observe(self, transition):
        if self.belief.update(transition.observation):
            self._pending = "door"           # belief changed: the old route may be wrong
        elif self._on_plan(transition.prev_cell) and transition.new_cell == self._plan[self._pos + 1]:
            self._pos += 1                   # moved as planned
        # Otherwise (a slip or a bump) act() finds the robot off the route and replans.

    def log(self):
        """Algorithm internals as a plain dict of names -> numbers or NumPy arrays (whole life)."""
        exp = np.array(self._expansions, dtype=float)
        return {
            "replans": int(sum(self._replans.values())),
            "replans_episode": self._replans["episode"],
            "replans_door": self._replans["door"],
            "replans_off_path": self._replans["off_path"],
            "expansions_total": float(exp.sum()),
            "expansions_mean": float(exp.mean()) if len(exp) else 0.0,
            "no_path": self._no_path,
            "door_belief_changes": self.belief.changes,
            "plan_expansions": exp,          # one entry per plan
        }

    # ----- helpers -----

    def _on_plan(self, cell):
        """True if the robot is at the current position of its plan and the plan goes on."""
        return (self._plan is not None and self._pos + 1 < len(self._plan)
                and self._plan[self._pos] == cell)

    def _replan(self, cell, reason):
        """Plan from scratch with A* on the current belief."""
        self._replans[reason] += 1
        path, _, expansions = astar(self.belief.grid, cell, self.belief.goal,
                                    self.belief.blocked(), self.cost)
        self._expansions.append(expansions)
        if path is None:
            # The belief says G is cut off. This cannot happen on our maps (G is reachable with
            # every door closed), but if it did, the agent assumes the doors it cannot see now are
            # open (the optimistic "freespace assumption" of Koenig and Sun 2009) and plans again,
            # so it never gets stuck.
            self._no_path += 1
            for d in self.belief.believed_open:
                if manhattan(self.belief.door_cell[d], cell) > 1:
                    self.belief.believed_open[d] = True
            path, _, expansions = astar(self.belief.grid, cell, self.belief.goal,
                                        self.belief.blocked(), self.cost)
            self._expansions.append(expansions)
        self._plan = path
        self._pos = 0


def action_to(cell, nxt):
    """The action that moves from `cell` to the neighbouring cell `nxt`."""
    d = (nxt[0] - cell[0], nxt[1] - cell[1])
    for a in ACTIONS:
        if MOVES[a] == d:
            return a
    raise ValueError(f"{nxt} is not a neighbour of {cell}")
