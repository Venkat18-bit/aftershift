"""LRTA* (Korf 1990; AIMA Ch. 4) and LSS-LRTA* (Koenig and Sun 2009).

Owner: Jimil Patel (Member 1)
Contents: LRTAStarAgent (step 4 of the Member-1 plan) and LSSLRTAStarAgent (step 5; its own
explanation is in its class docstring below).
See docs/AfterShift_Team_Context.md (section 4, Member 1) for the agreed design.

LRTA* in one paragraph (AIMA 4th ed., Section 4.5.3, LRTA*-AGENT; Korf 1990). The agent keeps a
table H(s): its current estimate of the cost from cell s to the goal. Before every move it looks
one step ahead and does

    H(s) <- min over actions a of [ c(s, a, s') + H(s') ]          (the LRTA* update)
    move to the s' that gives the minimum

    s        -- the robot's current cell
    a, s'    -- an action and the neighbouring cell it leads to
    c        -- the move cost (every move costs c on our grid)
    H(s')    -- the stored estimate for s', or the INITIAL estimate h0(s') if s' was never updated

The update makes H(s) consistent with its neighbours: if all of them look farther from the goal
than H(s) said, H(s) is raised, so the robot will not be drawn back here for nothing. Over repeated
trips the estimates on the route become exact and the robot follows an optimal route (Korf 1990:
with admissible initial estimates, repeated trials converge to optimal paths).

Initial estimates h0 (team plan: "grid-distance vs zero starting estimates"):
    "manhattan" -- h0(s) = c * Manhattan distance to G: admissible and consistent, an informed start
    "zero"      -- h0(s) = 0: admissible but uninformed; the agent must learn everything

What the agent knows (team plan section 3, "Who knows what"): the fixed layout from the runner
(walls, goal), so it knows which neighbours are walls. It does NOT know the live door states, but it
sees every door next to it before it moves, so it never chooses a closed door (agents.astar.DoorBelief;
for LRTA*, which only looks one step ahead, the belief about its neighbours is always correct).
H is kept for the agent's whole life: Phase 2 starts with the estimates learned in Phase 1.

Known pitfall (team plan; examined in tests/test_lrta.py and paper/notes/member1_notes.md): the
update above only RAISES estimates in a building that does not change (with admissible, consistent
h0). If a closed door reopens, cells whose estimates were raised because of it keep looking worse
than they are, and the robot may never walk back to the reopened shortcut.
"""

import heapq
import math

import numpy as np

from agents.astar import DoorBelief, action_to, manhattan
from agents.base import ACTIONS, Agent

H0_CHOICES = ("manhattan", "zero")


class LRTAStarAgent(Agent):
    """LRTA* with a one-step lookahead (AIMA LRTA*-AGENT; Korf 1990).

    Parameters
        map_data -- MapData from the runner (layout only; experiments/registry.py)
        h0       -- initial estimates: "manhattan" (c * grid distance to G) or "zero"
        cost     -- move cost c used in the update (the runner passes the run's cost)
        initial_doors -- Phase-1 door states from the runner (agents.astar.DoorBelief);
                         None = the map file's
    """

    name = "lrta"

    def __init__(self, map_data, h0="manhattan", cost=1.0, initial_doors=None):
        if h0 not in H0_CHOICES:
            raise ValueError(f"h0 must be one of {H0_CHOICES}, got {h0!r}")
        if cost <= 0:
            raise ValueError(f"cost must be > 0, got {cost}")
        self.h0_name = h0
        self.cost = float(cost)
        self.belief = DoorBelief(map_data, initial_doors)
        self.goal = map_data.goal
        self.size = map_data.size
        self.H = {}                  # cell -> learned estimate; cells not in H still have h0
        # Counters over the agent's whole life (all episodes).
        self._updates = 0            # LRTA* updates done (one per move)
        self._raised = 0             # updates that increased H(s)
        self._lowered = 0            # updates that decreased H(s) (only after the building changes)

    # ----- the estimates -----

    def h0(self, cell):
        """Initial estimate of the cost from `cell` to G."""
        if cell == self.goal:
            return 0.0
        if self.h0_name == "zero":
            return 0.0
        return self.cost * manhattan(cell, self.goal)

    def h(self, cell):
        """Current estimate H(cell): the learned value if there is one, else h0."""
        return self.H.get(cell, self.h0(cell))

    def lookahead(self, cell):
        """f(s') = c + H(s') for every neighbour s' believed passable, as (action, s', f) in ACTIONS
        order. Doors next to the robot are visible, so for LRTA* this belief is always correct."""
        return [(a, nxt, self.cost + self.h(nxt)) for a, nxt in self.belief.neighbours(cell)]

    def update(self, cell):
        """The LRTA* update H(s) <- min_a [c + H(s')]. Returns the best (action, s'), ties going to
        the first action in ACTIONS order (so runs are reproducible)."""
        options = self.lookahead(cell)
        if not options:                            # boxed in: cannot happen on validated maps
            return ACTIONS[0], cell
        best_a, best_next, best_f = options[0]
        for a, nxt, f in options[1:]:
            if f < best_f:                         # strict: an earlier action wins a tie
                best_a, best_next, best_f = a, nxt, f
        self._set_h(cell, best_f)
        return best_a, best_next

    def _set_h(self, cell, value, old=None):
        """Store a new estimate H(cell) and count the update (raised / lowered vs the old value).
        `old` is given when H(cell) was temporarily overwritten (LSS-LRTA*'s backup)."""
        old = self.h(cell) if old is None else old
        self.H[cell] = value
        self._updates += 1
        if value > old:
            self._raised += 1
        elif value < old:
            self._lowered += 1

    # ----- Agent interface -----

    def reset(self, observation):
        self.belief.update(observation)

    def act(self, observation):
        action, _ = self.update(observation.cell)
        return action

    def observe(self, transition):
        self.belief.update(transition.observation)

    def log(self):
        """Algorithm internals as a plain dict of names -> numbers or NumPy arrays (whole life).

            h_table   -- rows x cols array: the current estimate H of every cell the robot can stand
                         on (h0 where never updated), NaN on walls. For the estimate-accuracy
                         analysis (learned H vs true distances) and the dashboard heat map.
            h_updated -- rows x cols array: 1 where H was updated at least once, else 0.
        """
        rows, cols = self.size
        table = np.full((rows, cols), np.nan)
        updated = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                if self.belief.grid[r][c] != "#":
                    table[r, c] = self.h((r, c))
        for (r, c) in self.H:
            updated[r, c] = 1.0
        return {
            "h_updates": self._updates,
            "h_raised": self._raised,
            "h_lowered": self._lowered,
            "h_cells": len(self.H),
            "door_belief_changes": self.belief.changes,
            "h_table": table,
            "h_updated": updated,
        }


class LSSLRTAStarAgent(LRTAStarAgent):
    """LSS-LRTA*: LRTA* with a local search space of k cells (Koenig and Sun 2009; added at the
    professor's request).

    LRTA* looks one step ahead before each move. LSS-LRTA* looks further: each time it has to
    choose where to go, it runs three phases.

    1. BOUNDED A* (the lookahead). A* from the robot's cell s on the believed map, ordered by
           f(n) = g(n) + H(n)
       with the agent's OWN estimates H as the heuristic. It stops when it has expanded k cells, or
       when the goal is the next cell it would expand. The expanded cells are the LOCAL SEARCH
       SPACE (CLOSED); the cells generated but not expanded are the frontier (OPEN).

    2. DIJKSTRA-STYLE BACKUP (the learning). Every cell n in CLOSED gets the best estimate it can
       have given the frontier:
           H(n) = min over frontier cells m of [ cheapest cost from n to m through CLOSED + H(m) ]
       computed like Dijkstra's algorithm, from the frontier inwards:
           set H(n) = infinity for every n in CLOSED;
           repeatedly take the frontier or updated cell m with the smallest H, and for each
           neighbour n of m that is in CLOSED: H(n) <- min(H(n), c + H(m)); n joins the queue.
       With k = 1, CLOSED = {s}, the frontier is the neighbours of s, and this is exactly the LRTA*
       update H(s) <- min [c + H(s')].

    3. MOVE. The robot follows the A* path from s to the frontier cell with the smallest f (the
       cell A* would have expanded next), one move per act(). It STOPS EARLY and searches again
       when (a) an observation changes its belief about a door (Koenig and Sun: until the action
       costs change; e.g. a closed door appears next to the path), or (b) a move does not go as
       planned (a slip sideways, or a bump that leaves the robot in place).

    Larger k: more planning per search (more time per decision) and more cells learned per search,
    so fewer trips to learn a route (team plan hypothesis H1). k = 1 behaves exactly like LRTA*
    (tests/test_lss_lrta.py checks identical moves and estimates).

    Parameters
        map_data  -- MapData from the runner (layout only)
        lookahead -- k, the maximum number of cells expanded per search (team plan: 1, 10, 30, 100)
        h0, cost, initial_doors -- as LRTAStarAgent
    """

    name = "lss_lrta"

    def __init__(self, map_data, lookahead=10, h0="manhattan", cost=1.0, initial_doors=None):
        super().__init__(map_data, h0=h0, cost=cost, initial_doors=initial_doors)
        if int(lookahead) != lookahead or lookahead < 1:
            raise ValueError(f"lookahead must be an integer >= 1, got {lookahead}")
        self.k = int(lookahead)
        self._path = None            # cells from where the last search was done to its target
        self._pos = 0                # index of the robot's cell in _path
        self._stale = True           # True: the next act() must search again
        self._searches = 0
        self._expansions = 0
        self._lss_sizes = []         # |CLOSED| of every search, in order
        self._early_stops = 0        # paths abandoned because a door belief changed

    # ----- Agent interface -----

    def reset(self, observation):
        self.belief.update(observation)
        self._stale = True

    def act(self, observation):
        cell = observation.cell
        if self._stale or not self._on_path(cell):
            self._search(cell)
            self._stale = False
        return action_to(cell, self._path[self._pos + 1])

    def observe(self, transition):
        if self.belief.update(transition.observation):
            if self._path is not None and self._pos + 2 < len(self._path):
                self._early_stops += 1   # the path still had moves left
            self._stale = True
        elif self._on_path(transition.prev_cell) and transition.new_cell == self._path[self._pos + 1]:
            self._pos += 1
            if self._pos + 1 >= len(self._path):
                self._stale = True       # reached the target frontier cell: search again
        else:
            # The move did not go as planned (a slip sideways, or a bump that left the robot in
            # place): search again from where the robot is. For k = 1 this is what LRTA* does
            # anyway (it updates before every move), which keeps the two identical.
            self._stale = True

    def log(self):
        """LRTA*'s log plus the search statistics (whole life)."""
        out = super().log()
        sizes = np.array(self._lss_sizes, dtype=float)
        out.update({
            "searches": self._searches,
            "expansions_total": self._expansions,
            "lss_size_mean": float(sizes.mean()) if len(sizes) else 0.0,
            "early_stops": self._early_stops,
            "lss_sizes": sizes,              # one entry per search
        })
        return out

    # ----- the three phases -----

    def _on_path(self, cell):
        return (self._path is not None and self._pos + 1 < len(self._path)
                and self._path[self._pos] == cell)

    def _search(self, start):
        """Phase 1 (bounded A*), phase 2 (backup), and the path for phase 3."""
        self._searches += 1
        closed, frontier, target, parent = self._bounded_astar(start)
        self._lss_sizes.append(len(closed))
        self._expansions += len(closed)
        self._backup(closed, frontier)
        path = [target]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path.reverse()
        self._path, self._pos = path, 0

    def _bounded_astar(self, start):
        """A* from `start` with f = g + H, stopping after k expansions or when the goal is next.

        Returns (closed, frontier, target, parent):
            closed   -- expanded cells, in expansion order (the local search space)
            frontier -- generated but not expanded cells, in first-generated order
            target   -- the frontier cell with the smallest f (ties: generated first)
            parent   -- back-pointers to rebuild the path start -> target
        Heap entries are (f, counter, g, cell): ties in f go to the cell generated first, which
        for k = 1 is the first action in ACTIONS order -- the same tie rule as LRTA*.
        """
        g = {start: 0.0}
        parent = {start: None}
        closed = {}                      # a dict used as an ordered set (sets are never iterated)
        counter = 0
        heap = [(self.h(start), counter, 0.0, start)]
        while True:
            while heap and (heap[0][3] in closed or heap[0][2] > g[heap[0][3]]):
                heapq.heappop(heap)      # drop stale entries
            if not heap:
                break                    # everything reachable expanded (G unreachable: not on our maps)
            _, _, g_cell, cell = heap[0]
            if cell == self.goal or len(closed) >= self.k:
                break
            heapq.heappop(heap)
            closed[cell] = None
            for _, nxt in self.belief.neighbours(cell):
                new_g = g_cell + self.cost
                if nxt not in closed and (nxt not in g or new_g < g[nxt]):
                    g[nxt] = new_g
                    parent[nxt] = cell
                    counter += 1
                    heapq.heappush(heap, (new_g + self.h(nxt), counter, new_g, nxt))
        frontier = [n for n in g if n not in closed]
        target = heap[0][3] if heap else start
        return list(closed), frontier, target, parent

    def _backup(self, closed, frontier):
        """Dijkstra-style backup: for every n in CLOSED,
        H(n) <- min over frontier cells m of [ (moves from n to m inside CLOSED) * c + H(m) ]."""
        in_closed = {n: None for n in closed}
        old = {n: self.h(n) for n in closed}
        value = {n: math.inf for n in closed}
        heap = [(self.h(m), i, m) for i, m in enumerate(frontier)]
        heapq.heapify(heap)
        counter = len(heap)
        while heap:
            h_m, _, m = heapq.heappop(heap)
            if m in value and h_m > value[m]:
                continue                 # stale entry
            for _, n in self.belief.neighbours(m):
                if n in in_closed and value[n] > self.cost + h_m:
                    value[n] = self.cost + h_m
                    counter += 1
                    heapq.heappush(heap, (value[n], counter, n))
        for n in closed:                 # expansion order, so the counts are reproducible
            if value[n] == math.inf:     # not connected to the frontier: keep the old estimate
                continue
            self._set_h(n, value[n], old=old[n])
