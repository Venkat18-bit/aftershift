"""Monte Carlo Tree Search with UCT (AIMA Ch. 5; Kocsis and Szepesvari 2006) and the pure Monte Carlo baseline.

Owner: Shrishail Patil (Member 2)
Status: in progress. Built so far: BeliefMap (the agent's internal model of the building).
See docs/AfterShift_Team_Context.md for the agreed design.

Our problem MINIMISES travel cost, while AIMA writes MCTS with utilities that are MAXIMISED.
Every place where this file differs from the book because of that is marked "COST VERSION".

This file never uses the simulator (sim/grid.py): the agent plans only on its own BeliefMap, so it
cannot see the real doors or any future change.
"""

from agents.base import ACTIONS
from sim.maps.loader import WALL

# Row/column change for each action (row 0 is the top row), and the two directions a move can slip
# into. The same rules as sim/grid.py; tests/test_mcts.py checks that the two agree.
_MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
_SIDEWAYS = {"up": ("left", "right"), "down": ("left", "right"),
             "left": ("up", "down"), "right": ("up", "down")}


class BeliefMap:
    """The building as the agent BELIEVES it to be: the simulation model that MCTS samples from.

    AIMA Ch. 17 describes an MDP by a transition model P(s' | s, a) and a cost for each move. MCTS
    never needs the full table of probabilities: it only needs to SAMPLE a next state s' from
    P(s' | s, a). sample_move does that. With s = cell and p = slip_prob:

        P(intended direction | s, a)           = 1 - p
        P(each perpendicular direction | s, a) = p / 2

    If the resulting direction leads into a wall or a door believed closed, the robot stays in s and
    pays cost + penalty. Otherwise it moves and pays cost. (The rules of GridWorld.step.)

    What it knows (team plan section 3, "Who knows what"): the layout, the Phase-1 door states and
    the slip probability. After that, doors change ONLY through update(), with doors the robot
    actually sees. A distant door that changed stays wrong in the belief until it is seen.

    Parameters
        map_data      -- MapData (sim/maps/loader.py): walls, goal, where the doors are.
                         Its initially_open values are NOT used; initial_doors decides.
        initial_doors -- door_id -> is_open for EVERY door, in Phase 1 (before any change)
        slip_prob     -- p, the probability that a move goes sideways
        cost          -- cost c of every move
        penalty       -- extra cost of a move that fails
    """

    def __init__(self, map_data, initial_doors, slip_prob, cost, penalty):
        if set(initial_doors) != set(map_data.doors):
            raise ValueError(f"initial_doors must name exactly the doors {sorted(map_data.doors)}, "
                             f"got {sorted(initial_doors)}")
        if not 0.0 <= slip_prob <= 1.0:
            raise ValueError(f"slip_prob must be in [0, 1], got {slip_prob}")
        if cost <= 0:
            raise ValueError(f"cost must be > 0, got {cost}")
        if penalty < 0:
            raise ValueError(f"penalty must be >= 0, got {penalty}")

        self.goal = map_data.goal
        self.slip_prob = float(slip_prob)
        self.cost = float(cost)
        self.penalty = float(penalty)

        self._grid = map_data.grid
        self._door_at = {map_data.doors[d].cell: d for d in sorted(map_data.doors)}
        self._open = {d: bool(initial_doors[d]) for d in sorted(initial_doors)}   # our own copy
        self._build_tables()

    # ---------- doors ----------

    def doors(self):
        """Believed door states, door_id -> is_open, sorted by door id. A copy."""
        return dict(self._open)

    def update(self, adjacent_doors):
        """Correct the belief with the doors visible now (Observation.adjacent_doors).
        Returns True if any door was different from what we believed."""
        changed = False
        for door, is_open in adjacent_doors.items():
            if self._open[door] != is_open:          # KeyError if the map has no such door
                self._open[door] = bool(is_open)
                changed = True
        if changed:
            self._build_tables()
        return changed

    # ---------- moves ----------

    def next_cell(self, cell, direction):
        """Where a move in `direction` ends when it does not slip (== cell if it is blocked)."""
        return self._next[cell][direction]

    def legal_actions(self, cell):
        """The actions whose intended target is open in the belief, in ACTIONS order."""
        return self._legal[cell]

    def sample_move(self, cell, action, rng):
        """Sample s' from P(s' | cell, action). Returns (new_cell, cost paid).

        One random number u in [0, 1) decides everything (none is drawn when p = 0):
            u < p/2       slip to the first side
            p/2 <= u < p  slip to the second side
            u >= p        no slip
        """
        direction = action
        if self.slip_prob > 0.0:
            u = rng.random()
            if u < self.slip_prob:
                direction = _SIDEWAYS[action][0 if u < self.slip_prob / 2 else 1]
        new_cell = self._next[cell][direction]
        if new_cell == cell:                         # blocked: the robot stays
            return cell, self.cost + self.penalty
        return new_cell, self.cost

    # ---------- helpers ----------

    def _is_open(self, cell):
        """Can the robot enter this cell, according to the belief?"""
        r, c = cell
        if not (0 <= r < len(self._grid) and 0 <= c < len(self._grid[r])) or self._grid[r][c] == WALL:
            return False
        door = self._door_at.get(cell)
        return door is None or self._open[door]

    def _build_tables(self):
        """Work out every move once, so each simulated move is only a dictionary lookup (one
        decision simulates tens of thousands of moves). Rebuilt only when a believed door changes.

            _next[cell][direction] = the cell the move ends in (the same cell if blocked)
            _legal[cell]           = the directions that are not blocked
        """
        self._next, self._legal = {}, {}
        for r, row in enumerate(self._grid):
            for c, ch in enumerate(row):
                if ch == WALL:
                    continue
                cell = (r, c)
                moves = {}
                for a in ACTIONS:
                    target = (r + _MOVES[a][0], c + _MOVES[a][1])
                    moves[a] = target if self._is_open(target) else cell
                self._next[cell] = moves
                self._legal[cell] = tuple(a for a in ACTIONS if moves[a] != cell)
