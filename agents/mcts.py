"""Monte Carlo Tree Search with UCT (AIMA Ch. 5; Kocsis and Szepesvari 2006) and the pure Monte Carlo baseline.

Owner: Shrishail Patil (Member 2)
Status: in progress. Built so far: BeliefMap (the agent's internal model of the building, with map
distances to the goal), rollout (one imagined trip, the "playout" of AIMA Ch. 5) and
PureMonteCarloAgent (the base comparison: pure Monte Carlo search, no tree) and MCTSAgent (UCT,
with tree reuse between moves).
See docs/AfterShift_Team_Context.md for the agreed design.

Our problem MINIMISES travel cost, while AIMA writes MCTS with utilities that are MAXIMISED.
Every place where this file differs from the book because of that is marked "COST VERSION".

This file never uses the simulator (sim/grid.py): the agent plans only on its own BeliefMap, so it
cannot see the real doors or any future change.
"""

import math
from collections import deque

import numpy as np

from agents.base import ACTIONS, Agent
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

    def distance(self, cell):
        """Fewest moves from `cell` to the goal on the BELIEVED map (walls and doors believed
        closed cannot be entered). Slips are ignored, so this is never more than the true
        expected number of moves on the believed map.

        A cell cut off from the goal (only possible in a pocket behind a door believed closed)
        gets the number of floor cells: a shortest route visits each cell at most once, so every
        real route is shorter. This keeps rollout scores finite."""
        return self._dist.get(cell, self._unreachable)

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

        # Map distances: breadth-first search outward from the goal. Every move costs the same,
        # so BFS finds the fewest moves. Moves are symmetric (if A -> B is open, so is B -> A),
        # so searching from the goal gives each cell's distance TO the goal, all in one search.
        #   _dist[cell] = fewest moves from cell to the goal (missing if cut off)
        self._dist = {self.goal: 0}
        frontier = deque([self.goal])
        while frontier:
            cell = frontier.popleft()
            for nxt in self._next[cell].values():
                if nxt not in self._dist:            # also skips nxt == cell (a blocked move)
                    self._dist[nxt] = self._dist[cell] + 1
                    frontier.append(nxt)
        self._unreachable = len(self._next)          # number of floor cells


def rollout(belief, cell, rng, epsilon, max_steps):
    """One imagined trip from `cell` on the belief: the playout (simulation) of AIMA Ch. 5.
    Returns its estimated total cost to reach the goal (COST VERSION: lower is better).

    Playout policy (team plan, MCTS pitfall: purely random playouts rarely reach the goal on 15x15):
        with probability epsilon   a random legal action (keeps the playouts varied)
        otherwise                  the legal action whose intended cell is closest to the goal
                                   by map distance (ties broken at random)
    Each move is then sampled from the belief, so slips and bumps happen as the agent expects.

    The trip stops at the goal or after max_steps moves. A trip that was cut off is scored with
    an evaluation function, as AIMA suggests instead of always playing to the end:
        estimate = cost paid so far + distance(last cell) * cost per move
    The distance ignores slips, so the estimate is optimistic (too low) when slip_prob > 0.

    belief    -- BeliefMap to imagine on (never the real simulator)
    cell      -- start cell of the trip
    rng       -- numpy Generator; the only source of randomness
    epsilon   -- probability of a random action, in [0, 1]
    max_steps -- most moves to imagine before using the estimate (>= 0)
    """
    total = 0.0
    for _ in range(max_steps):
        if cell == belief.goal:
            return total
        legal = belief.legal_actions(cell) or ACTIONS     # boxed in: every move bumps
        if epsilon > 0.0 and rng.random() < epsilon:
            action = legal[int(rng.random() * len(legal))]
        else:
            dists = [belief.distance(belief.next_cell(cell, a)) for a in legal]
            best = [a for a, d in zip(legal, dists) if d == min(dists)]
            action = best[0] if len(best) == 1 else best[int(rng.random() * len(best))]
        cell, step_cost = belief.sample_move(cell, action, rng)
        total += step_cost
    return total + belief.distance(cell) * belief.cost


class _SearchAgent(Agent):
    """What pure Monte Carlo and MCTS share: the BeliefMap, the settings, looking at doors, and the
    counters for log(). Only act() differs between the two agents.

    Parameters
        map_data, initial_doors, slip_prob, cost, penalty -- the BeliefMap (what the agent knows)
        n_simulations     -- simulations per real move (the same budget for both agents)
        epsilon           -- probability of a random action in a rollout
        max_rollout_steps -- longest rollout before the distance estimate is used
        seed              -- seed of the agent's own random numbers (rollouts and imagined slips)
    """

    def __init__(self, map_data, initial_doors, slip_prob, cost, penalty,
                 n_simulations=1000, epsilon=0.2, max_rollout_steps=100, seed=0):
        if n_simulations < 1:
            raise ValueError(f"n_simulations must be >= 1, got {n_simulations}")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        if max_rollout_steps < 0:
            raise ValueError(f"max_rollout_steps must be >= 0, got {max_rollout_steps}")
        self.belief = BeliefMap(map_data, initial_doors, slip_prob, cost, penalty)
        self.n_simulations = int(n_simulations)
        self.epsilon = float(epsilon)
        self.max_rollout_steps = int(max_rollout_steps)
        self._rng = np.random.default_rng(seed)
        # Counters for log() (learning/planning cost). Kept over the whole run.
        self._simulations = 0       # simulations run, all decisions together
        self._decisions = 0         # real moves chosen
        self._belief_changes = 0    # observations that contradicted the belief ("surprises")
        # The last decision's average sample cost per action, e.g. {"right": 12.4, "up": 19.0}.
        # Not in log() (the runner's log holds numbers only); for tests and the dashboard.
        self.last_estimates = {}

    # ---------- Agent interface ----------

    def reset(self, observation):
        self._see(observation)

    def observe(self, transition):
        self._see(transition.observation)

    def log(self):
        return {"simulations": self._simulations, "decisions": self._decisions,
                "belief_changes": self._belief_changes}

    # ---------- helpers ----------

    def _see(self, observation):
        """Correct the belief with the doors visible now. Called from reset, act and observe;
        seeing the same doors twice changes nothing, so each surprise is counted once.
        Returns True if the belief changed."""
        changed = self.belief.update(observation.adjacent_doors)
        if changed:
            self._belief_changes += 1
        return changed

    def _rollout(self, cell):
        return rollout(self.belief, cell, self._rng, self.epsilon, self.max_rollout_steps)


class PureMonteCarloAgent(_SearchAgent):
    """Pure Monte Carlo search (AIMA Ch. 5): the base comparison for MCTS. No tree.

    Before every real move, from the robot's cell s:
        1. look:     correct the BeliefMap with the doors visible now
        2. simulate: share n_simulations evenly among the legal actions (round robin). One
                     simulation of action a = sample one move s -> s' from the belief, then a
                     rollout from s':      sample cost = c(s, a, s') + rollout(s')
        3. choose:   the action with the LOWEST average sample cost  (COST VERSION: AIMA picks
                     the highest average utility / win rate)

    The average for action a estimates the cost of "take a, then follow the rollout policy",
    NOT of "take a, then act optimally": later moves are never planned. That is the weakness
    MCTS removes by growing a tree over the later moves. Parameters: see _SearchAgent.
    """

    name = "pure_mc"

    def act(self, observation):
        self._see(observation)
        cell = observation.cell
        actions = self.belief.legal_actions(cell) or ACTIONS   # boxed in: try every move
        totals = [0.0] * len(actions)                          # sum of sample costs per action
        counts = [0] * len(actions)                            # simulations per action
        for i in range(self.n_simulations):
            k = i % len(actions)                               # round robin: an even share
            next_cell, step_cost = self.belief.sample_move(cell, actions[k], self._rng)
            totals[k] += step_cost + self._rollout(next_cell)
            counts[k] += 1
        self._simulations += self.n_simulations
        self._decisions += 1
        averages = [t / n if n else float("inf") for t, n in zip(totals, counts)]
        self.last_estimates = dict(zip(actions, averages))
        return actions[averages.index(min(averages))]         # ties: first in ACTIONS order


def uct_score(mean_cost, n_action, n_parent, c):
    """UCB1 applied to trees (UCT; Kocsis and Szepesvari 2006; AIMA Ch. 5), COST VERSION:

        score(s, a) = -Q(s, a) + C * sqrt( ln N(s) / N(s, a) )

        Q(s, a)  = mean_cost -- average cost-to-goal of the simulations that took a in s
                                (minus sign: a cheaper action scores higher)
        N(s)     = n_parent  -- simulations that passed through s
        N(s, a)  = n_action  -- of those, how many took a  (must be >= 1)
        C        = c         -- exploration constant ("curiosity strength")

    The first term exploits (prefer actions that looked cheap), the second explores (an action
    tried rarely compared with its siblings gets a bonus that grows slowly with N(s)).
    The action with the HIGHEST score is selected.
    """
    return -mean_cost + c * math.sqrt(math.log(n_parent) / n_action)


class _Node:
    """One node of the search tree: a cell the robot could be in, reached by a particular sequence of
    imagined moves from the root.

        cell      -- the robot's cell in this node
        actions   -- the actions MCTS considers here (legal on the belief), in ACTIONS order
        n         -- N(s): simulations that selected an action in this node
        n_a       -- N(s, a) per action
        cost_sum  -- sum of the sampled cost-to-goal per action;  Q(s, a) = cost_sum[a] / n_a[a]
        children  -- (action, next cell) -> _Node. With slips one action can lead to several
                     cells, so each outcome gets its own child.
    """

    __slots__ = ("cell", "actions", "n", "n_a", "cost_sum", "children")

    def __init__(self, cell, actions):
        self.cell = cell
        self.actions = actions
        self.n = 0
        self.n_a = dict.fromkeys(actions, 0)
        self.cost_sum = dict.fromkeys(actions, 0.0)
        self.children = {}


class MCTSAgent(_SearchAgent):
    """Monte Carlo Tree Search with UCT (AIMA Ch. 5; Kocsis and Szepesvari 2006; Browne et al. 2012).

    Before every real move: look at the doors (as pure Monte Carlo), build a tree rooted at the
    robot's cell, and run n_simulations simulations. Each simulation has AIMA's four steps:

        1. SELECT       from the root, while every action of the node has been tried once, pick
                        the action with the highest uct_score, sample where it lands on the belief
                        (slips included) and go to that child
        2. EXPAND       at the first untried action, or an outcome cell not in the tree yet, add
                        ONE new node
        3. SIMULATE     a rollout from the new node's cell gives the cost still to come
        4. BACKPROPAGATE walking back up the path, every (node, action) on it gets
                        N(s, a) += 1 and cost_sum += (step cost + everything after it)

    A simulation that reaches the goal inside the tree stops there (cost still to come: 0).

    TREE REUSE (team plan: "reuse the tree between moves"; Browne et al. 2012). After the real
    move, the child for (the action taken, the cell the robot really landed in) becomes the next
    root, with all its visits and costs: those simulations started from exactly that situation on
    the same belief, so they are still valid. Every new move still adds n_simulations on top.
    The tree is thrown away instead when
        - the belief changed (a surprise): its statistics were computed on a wrong map;
        - a new episode starts (reset);
        - the landing cell is not in the tree (e.g. a real slip the tree never sampled).
    The move taken is the root action with the MOST visits (ties: lower average cost, then
    ACTIONS order): visits are what UCT spent its simulations on, which is steadier than a mean
    over a few samples.

    Extra parameter (others: see _SearchAgent)
        reuse_tree -- keep the subtree of the real outcome for the next move (default True);
                      False rebuilds the tree for every move (to measure what reuse is worth)
        c -- exploration constant C in uct_score (>= 0). Default 10: the same order as the route
             costs on our maps (12-40), so the bonus can outweigh a few moves of extra cost.
             C must match the size of the costs the simulations return: with random playouts
             (epsilon=1) a playout costs ~100 (the step cap), and C=10 then gets stuck on the
             first path found, while C=100 reaches the oracle (tests, step 6).
             Tuned on the development seeds.
    """

    name = "mcts"

    def __init__(self, map_data, initial_doors, slip_prob, cost, penalty,
                 n_simulations=1000, epsilon=0.2, max_rollout_steps=100, c=10.0, seed=0,
                 reuse_tree=True):
        if c < 0:
            raise ValueError(f"c must be >= 0, got {c}")
        super().__init__(map_data, initial_doors, slip_prob, cost, penalty,
                         n_simulations, epsilon, max_rollout_steps, seed)
        self.c = float(c)
        self.reuse_tree = bool(reuse_tree)
        self._tree_nodes = 0        # nodes created, all decisions together
        self._tree_reuses = 0       # decisions that started from a kept subtree
        self._root = None           # the kept subtree for the next move, or None
        self.last_visits = {}       # root N(s, a) of the last decision, e.g. {"right": 870, ...}

    def reset(self, observation):
        self._root = None                                      # new episode: new tree
        super().reset(observation)

    def observe(self, transition):
        if self._see(transition.observation) or not self.reuse_tree or self._root is None:
            self._root = None                                  # surprise, reuse off, or no tree
        else:                                                  # keep the branch of the real outcome
            self._root = self._root.children.get((transition.action, transition.new_cell))

    def act(self, observation):
        if self._see(observation):
            self._root = None                                  # surprise: the tree is outdated
        if self._root is not None and self._root.cell == observation.cell:
            root = self._root                                  # reuse: keep its statistics
            self._tree_reuses += 1
        else:
            root = self._new_node(observation.cell)
        for _ in range(self.n_simulations):
            self._simulate(root)
        self._simulations += self.n_simulations
        self._decisions += 1
        self._root = root if self.reuse_tree else None
        self.last_visits = dict(root.n_a)
        self.last_estimates = {a: root.cost_sum[a] / root.n_a[a]
                               for a in root.actions if root.n_a[a] > 0}
        # Most visits first, then the lower average cost; max() keeps the first of equal keys,
        # so remaining ties go to ACTIONS order.
        return max(root.actions, key=lambda a: (root.n_a[a], -self.last_estimates.get(a, 0.0)))

    def log(self):
        return {**super().log(), "tree_nodes": self._tree_nodes, "tree_reuses": self._tree_reuses}

    # ---------- the four steps ----------

    def _simulate(self, root):
        path = []                   # (node, action, step cost) for every move inside the tree
        node = root
        while True:
            if node.cell == self.belief.goal:
                to_go = 0.0                                    # reached the goal inside the tree
                break
            action = self._select(node)                        # 1. SELECT (or an untried action)
            next_cell, step_cost = self.belief.sample_move(node.cell, action, self._rng)
            path.append((node, action, step_cost))
            child = node.children.get((action, next_cell))
            if child is None:                                  # 2. EXPAND: one new node
                child = self._new_node(next_cell)
                node.children[(action, next_cell)] = child
                to_go = self._rollout(next_cell)               # 3. SIMULATE from the new node
                break
            node = child
        for node, action, step_cost in reversed(path):        # 4. BACKPROPAGATE
            to_go += step_cost                                 # cost from this node to the end
            node.n += 1
            node.n_a[action] += 1
            node.cost_sum[action] += to_go

    def _select(self, node):
        """An untried action if there is one (in ACTIONS order), otherwise the highest UCT score."""
        for a in node.actions:
            if node.n_a[a] == 0:
                return a
        return max(node.actions, key=lambda a: uct_score(node.cost_sum[a] / node.n_a[a],
                                                         node.n_a[a], node.n, self.c))

    def _new_node(self, cell):
        self._tree_nodes += 1
        return _Node(cell, self.belief.legal_actions(cell) or ACTIONS)
