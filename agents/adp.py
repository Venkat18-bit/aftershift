"""Active ADP with an exploration function (AIMA Ch. 22): plain, door-memory and recency-weighted versions.

Owner: Vaenkatakrishnan Srinivasan (Member 3)
Status: in progress. Built so far: the learned model (TransitionModel) and value iteration.
See docs/AfterShift_Team_Context.md for the agreed design.

Our problem MINIMISES travel cost, while AIMA writes ADP with rewards that are MAXIMISED.
Every place where this file differs from the book because of that is marked "COST VERSION".

States and actions can be any hashable labels (strings, tuples, ...), so this file does not
depend on sim/grid.py. Later the grid agent will pass in (row, col) cells or (cell, door-memory) pairs.
"""


class TransitionModel:
    """The learned model of the environment that ADP builds from experience (AIMA Ch. 22, active ADP).

    AIMA's ADP agent estimates the transition model P(s' | s, a) from counts:

        P(s' | s, a) = N(s, a, s') / N(s, a)

    where
        N(s, a)      = how many times action a was taken in state s,
        N(s, a, s')  = how many of those times the result was state s'.

    COST VERSION: the book also learns a reward R(s, a, s'). We learn a cost instead, and we store
    only the TOTAL cost paid for each (s, a). That is enough, because value iteration only ever uses
    the expected immediate cost of an action:

        sum_s' P(s'|s,a) * c(s,a,s')  =  (sum of all costs observed for (s,a)) / N(s,a)  =  mean_cost(s,a)

    So outcome-dependent costs (a blocked move costs c + penalty, a normal move costs c) are still
    handled exactly in expectation.

    Counts are stored as plain numbers (float-friendly), not forced to int, so the later
    recency-weighted ADP can multiply old counts by a decay factor.
    """

    def __init__(self):
        self._n_sa = {}       # (s, a) -> N(s, a)
        self._n_sas = {}      # (s, a) -> {s' : N(s, a, s')}
        self._cost_sum = {}   # (s, a) -> total cost paid over all N(s, a) tries
        self._states = {}     # {s: None} every state seen (start or result), first-seen order
        # s -> {a: None} for actions tried in s: an index so tried_actions is fast. A dict is used as
        # an ORDERED set (keys keep first-tried order). A real set iterates in hash order, and Python
        # randomises string hashes per process, so ties in argmin over Q could break differently in
        # two runs with the same seed. Insertion order keeps runs exactly reproducible.
        self._actions_of = {}

    def record(self, s, a, s_next, cost):
        """Add one observed transition: in state s, action a led to s_next and cost `cost`."""
        key = (s, a)
        self._n_sa[key] = self._n_sa.get(key, 0) + 1
        self._actions_of.setdefault(s, {})[a] = None
        outcomes = self._n_sas.setdefault(key, {})
        outcomes[s_next] = outcomes.get(s_next, 0) + 1
        self._cost_sum[key] = self._cost_sum.get(key, 0.0) + cost
        self._states[s] = None
        self._states[s_next] = None

    def tried(self, s, a):
        """N(s, a): how many times action a has been tried in state s (0 if never)."""
        return self._n_sa.get((s, a), 0)

    def prob(self, s, a, s_next):
        """P(s_next | s, a) = N(s, a, s_next) / N(s, a). Returns 0.0 if (s, a) was never tried."""
        n = self.tried(s, a)
        if n == 0:
            return 0.0
        return self._n_sas[(s, a)].get(s_next, 0) / n

    def mean_cost(self, s, a):
        """Average cost of taking a in s = total cost / N(s, a). Returns None if never tried (no data)."""
        n = self.tried(s, a)
        if n == 0:
            return None
        return self._cost_sum[(s, a)] / n

    def outcomes(self, s, a):
        """All observed results of (s, a) with their probabilities: {s' : P(s' | s, a)}.
        Empty dict if (s, a) was never tried."""
        n = self.tried(s, a)
        if n == 0:
            return {}
        return {s_next: count / n for s_next, count in self._n_sas[(s, a)].items()}

    def tried_actions(self, s):
        """The actions that have been tried at least once in state s, in the order first tried.
        Uses the index filled by record(), so this costs O(actions in s), not O(all (s, a) pairs);
        value iteration calls it for every state on every sweep."""
        return list(self._actions_of.get(s, {}))

    def states(self):
        """Every state the model has seen (as a start state or as a result), in first-seen order."""
        return list(self._states)


def q_value(model, U, s, a, gamma=1.0):
    """Expected cost of taking action a in state s, then following the values U:

        Q(s, a) = mean_cost(s, a) + gamma * sum_s' P(s' | s, a) * U(s')

    This is the inside of the Bellman update. It equals sum_s' P(s'|s,a) * [c(s,a,s') + gamma*U(s')]
    because the probabilities sum to 1 and mean_cost(s,a) = sum_s' P(s'|s,a) * c(s,a,s').
    A successor that is missing from U counts as 0 (optimistic, see value_iteration).
    Returns None if (s, a) was never tried: the model has no data for it.
    """
    cost = model.mean_cost(s, a)
    if cost is None:
        return None
    return cost + gamma * sum(p * U.get(s_next, 0.0) for s_next, p in model.outcomes(s, a).items())


def value_iteration(model, goals, gamma=1.0, epsilon=1e-6, max_sweeps=10_000,
                    actions=None, exploration=None):
    """Value iteration on the learned model (AIMA Ch. 17), COST VERSION.

    Update rule, applied to every non-goal state in each sweep:

        U(g)       = 0                                                         for every goal g
        U_{i+1}(s) = min_a  sum_s' P(s'|s,a) * [ c(s,a,s') + gamma * U_i(s') ]   = min_a Q(s, a)

    COST VERSION, differences from AIMA's VALUE-ITERATION:
      1. AIMA maximises reward R(s,a,s'); we MINIMISE cost c(s,a,s'), so max becomes min.
      2. The goal is absorbing with U = 0 (nothing more to pay), instead of a terminal reward.
      3. Default gamma = 1 (no discount). Episodes end at the goal, costs are positive and the goal
         is reachable, so this is a stochastic-shortest-path problem and undiscounted value
         iteration converges. U(s) is then the expected travel cost to the goal, in the same units
         as the A* oracle. AIMA uses gamma < 1 for infinite-horizon problems; we keep gamma as a
         parameter (0 < gamma <= 1) as a safety valve.
      4. Stopping rule: AIMA stops when delta < epsilon * (1 - gamma) / gamma, which is undefined at
         gamma = 1. We stop when the largest change in one sweep, delta = max_s |U_{i+1}(s) - U_i(s)|,
         is below epsilon, or after max_sweeps (a state with no known route to the goal would
         otherwise grow forever).

    Like AIMA, this is "Jacobi" style: each sweep computes U_{i+1} only from U_i, so the result does
    not depend on the order in which states are visited. States are still kept in a fixed order
    (model states in first-seen order, then any goals not yet seen, in the order given) so the KEY
    ORDER of U is the same in every run; anything that later breaks ties by iterating over U
    (logs, dashboard) is then reproducible. Pass goals as a list or tuple, not a set, to keep this.

    Unseen states and untried actions:
      - Every state starts at U = 0. A state seen only as a result (no tried actions yet, not a goal)
        stays at 0. Since all costs are > 0, 0 is an optimistic lower bound: unknown looks cheap.
      - An action never tried in s has no model (q_value returns None) and is skipped by default.
      - HOOK for the exploration function (later step): `actions(s)` lists the actions to consider in
        s (default: the actions tried in s), and `exploration(s, a, q, n)` returns the value to use for
        that action, given q = Q(s, a) from the model (None if untried) and n = N(s, a).
        Returning None skips the action. The cost version of AIMA's f(u, n) will plug in here:
        an optimistic low cost when n < N_e, otherwise q.

    Arguments:
      model       -- a TransitionModel
      goals       -- iterable of goal states
      gamma       -- discount factor, 0 < gamma <= 1
      epsilon     -- stop when the largest change in a sweep is below this
      max_sweeps  -- stop after this many sweeps at most
      actions     -- optional function s -> actions to consider in s
      exploration -- optional function (s, a, q, n) -> value or None

    Returns (U, sweeps): U is a dict state -> value over all model states and goals; sweeps is the
    number of sweeps done (logged as a measure of planning cost).
    """
    if not 0 < gamma <= 1:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")
    goals = dict.fromkeys(goals)               # ordered set: fast "s in goals", order as given
    states = dict.fromkeys(model.states())     # ordered set: model states in first-seen order
    states.update(goals)                       # unseen goals go at the end; seen ones keep their place
    U = {s: 0.0 for s in states}

    for sweep in range(1, max_sweeps + 1):
        U_new = {}
        delta = 0.0
        for s in states:
            if s in goals:
                U_new[s] = 0.0
                continue
            best = None
            candidates = actions(s) if actions is not None else model.tried_actions(s)
            for a in candidates:
                q = q_value(model, U, s, a, gamma)
                if exploration is not None:
                    q = exploration(s, a, q, model.tried(s, a))
                if q is not None and (best is None or q < best):
                    best = q
            # No usable action (state never left yet): keep its current, optimistic value.
            U_new[s] = U[s] if best is None else best
            delta = max(delta, abs(U_new[s] - U[s]))
        U = U_new
        if delta < epsilon:
            return U, sweep
    return U, max_sweeps
