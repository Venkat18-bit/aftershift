"""LRTA* (Korf 1990; AIMA Ch. 4) and LSS-LRTA* (Koenig and Sun 2009).

Owner: Jimil Patel (Member 1)
Status: LRTA* (step 4 of the Member-1 plan). LSS-LRTA* is added in step 5.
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

import numpy as np

from agents.astar import DoorBelief, manhattan
from agents.base import ACTIONS, Agent

H0_CHOICES = ("manhattan", "zero")


class LRTAStarAgent(Agent):
    """LRTA* with a one-step lookahead (AIMA LRTA*-AGENT; Korf 1990).

    Parameters
        map_data -- MapData from the runner (layout only; experiments/registry.py)
        h0       -- initial estimates: "manhattan" (c * grid distance to G) or "zero"
        cost     -- move cost c used in the update (the configs use 1.0, as GridWorld)
    """

    name = "lrta"

    def __init__(self, map_data, h0="manhattan", cost=1.0):
        if h0 not in H0_CHOICES:
            raise ValueError(f"h0 must be one of {H0_CHOICES}, got {h0!r}")
        if cost <= 0:
            raise ValueError(f"cost must be > 0, got {cost}")
        self.h0_name = h0
        self.cost = float(cost)
        self.belief = DoorBelief(map_data)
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
        old = self.h(cell)
        self.H[cell] = best_f
        self._updates += 1
        if best_f > old:
            self._raised += 1
        elif best_f < old:
            self._lowered += 1
        return best_a, best_next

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
