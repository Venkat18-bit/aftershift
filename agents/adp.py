"""Active ADP with an exploration function (AIMA Ch. 22): plain, door-memory and recency-weighted versions.

Owner: Vaenkatakrishnan Srinivasan (Member 3)
Status: in progress. Built so far: the learned model (TransitionModel, optionally recency-weighted),
value iteration, best_action, the exploration function and the ADPAgent (plain, door-memory, recency).
See docs/AfterShift_Team_Context.md for the agreed design.

Our problem MINIMISES travel cost, while AIMA writes ADP with rewards that are MAXIMISED.
Every place where this file differs from the book because of that is marked "COST VERSION".

States and actions can be any hashable labels (strings, tuples, ...), so the generic functions
(TransitionModel ... value_iteration) do not depend on sim/grid.py. Only ADPAgent at the bottom
uses the shared interface in agents/base.py; it still never imports sim/grid.py or reads the map.
"""

import time

import numpy as np

from agents.base import ACTIONS, Agent
from agents.state_keys import StateKeys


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

    RECENCY WEIGHTING (optional, team plan section 4, "recency-weighted ADP"). With decay = lambda,
    each time a pair (s, a) gets a new observation, its OLD data is first multiplied by lambda:

        N(s, a)     <- lambda * N(s, a)      + 1
        N(s, a, s') <- lambda * N(s, a, s')  + [s' is the observed result]
        C(s, a)     <- lambda * C(s, a)      + cost          (C = cost total)

    All three are scaled together. P = N(s,a,s')/N(s,a) and mean_cost = C/N are ratios, so scaling
    alone changes nothing; only the new observation, which keeps full weight 1, gains influence:
        mean_cost_new = (lambda * C + cost) / (lambda * N + 1).
    An observation k tries ago has weight lambda^k (half-life ln 2 / -ln lambda: 13.5 tries at 0.95,
    69 at 0.99). N(s, a) grows towards 1 / (1 - lambda) (20 at 0.95, 100 at 0.99), so the estimates
    become exponential moving averages with step size 1/N -> 1 - lambda, like fixed-alpha Q-learning.
    Only the pair being updated is decayed ("per-pair"): a pair the robot does not revisit keeps its
    data, and counts never shrink, so this never restarts exploration of old places.
    Decayed counts stay > 0, so P(s'|s,a) == 0 still means "never observed".
    decay = None (default): plain counts, exactly the code path and int counts as before.
    """

    def __init__(self, decay=None):
        if decay is not None and not 0 < decay < 1:
            raise ValueError(f"decay must be None or in (0, 1), got {decay}")
        self.decay = decay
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
        if self.decay is not None and key in self._n_sa:
            # Recency weighting: shrink this pair's OLD counts and cost total together, before
            # adding the new observation (so the ratios P and mean_cost stay consistent).
            lam = self.decay
            self._n_sa[key] *= lam
            outcomes = self._n_sas[key]
            for s_seen in outcomes:
                outcomes[s_seen] *= lam
            self._cost_sum[key] *= lam
        self._n_sa[key] = self._n_sa.get(key, 0) + 1
        self._actions_of.setdefault(s, {})[a] = None
        outcomes = self._n_sas.setdefault(key, {})
        outcomes[s_next] = outcomes.get(s_next, 0) + 1
        self._cost_sum[key] = self._cost_sum.get(key, 0.0) + cost
        self._states[s] = None
        self._states[s_next] = None

    def tried(self, s, a):
        """N(s, a): how many times action a has been tried in state s (0 if never).
        With decay this is the recency-weighted count, a float."""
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

    def pair_counts(self):
        """N(s, a) for every tried (s, a) pair, in first-tried order (for logging)."""
        return list(self._n_sa.values())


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


def best_action(model, U, s, candidates, gamma=1.0, exploration=None):
    """The action with the lowest (exploration-adjusted) Q in state s, and that value:

        a* = argmin_a  f(Q(s, a), N(s, a))      (or argmin_a Q(s, a) if there is no exploration hook)

    Ties go to the FIRST action in `candidates`, because only a strictly lower value replaces the
    current best. That is why ACTIONS in agents/base.py is a fixed tuple: same order -> same choice
    in every run. Actions with no usable value (untried and no exploration bonus) are skipped.
    Returns (None, None) if no candidate is usable.
    Used both inside value_iteration (the min) and by the agent to choose its move (the argmin).
    """
    best_a, best_q = None, None
    for a in candidates:
        q = q_value(model, U, s, a, gamma)
        if exploration is not None:
            q = exploration(s, a, q, model.tried(s, a))
        if q is not None and (best_q is None or q < best_q):
            best_a, best_q = a, q
    return best_a, best_q


def exploration_function(n_e, c_plus=0.0):
    """The exploration function of active ADP (AIMA Ch. 22), COST VERSION, as a value_iteration hook.

        AIMA:          f(u, n) = R+  if n < N_e,  else u     (maximising: optimistic HIGH reward)
        COST VERSION:  f(q, n) = c+  if n < N_e,  else q     (minimising: optimistic LOW cost)

    where q = Q(s, a) from the learned model (None if never tried), n = N(s, a), N_e = n_e.
    An action tried fewer than N_e times is treated as if it cost only c+ in total; after N_e tries
    the model's real estimate q is used.

    What c+ must be: f replaces the WHOLE Q(s, a) (this move plus all cost to the goal), just as AIMA's
    R+ is an optimistic estimate of the best reward obtainable from any state. To be optimistic,
    c+ <= Q*(s, a) for every action. Every move costs at least c > 0 and U* >= 0, so Q* >= c: any c+ in
    [0, c] is valid. Default c+ = 0: valid whatever c is, and the strongest pull. If c+ were above a
    real Q, untried actions would look worse than known ones and the agent would stop exploring.

    Because f is used INSIDE value iteration, the optimism spreads: a state with an under-tried
    action gets U+ = c+, so states that lead to it look cheap too, and the agent is drawn TOWARDS
    unexplored places (AIMA's U+), not just made to try odd actions where it stands.

    With n_e = 0 the test n < N_e is never true, so f returns q unchanged (None for untried actions,
    which value_iteration skips): exactly plain value iteration.

    Known failure (hypothesis H3/H4, team plan section 3, NOT a result). Plain ADP's state is
    (cell, adjacent door statuses). Being next to a reopened door B is a new state with N = 0, so it
    would be explored, but only if the robot gets there. The cells LEADING towards B see no door, so
    their states are the same before and after B reopens; they used up N_e in Phase 1, so f returns
    their real q, whose counts mix many old "B closed" outcomes with few new ones. The route still
    looks expensive, nothing makes the robot go near B, and the reopened door is rarely noticed.
    Door-memory ADP adds the last-seen status of every door to the state: after seeing B open once,
    every state is new (N = 0) and f is optimistic again everywhere.

    n_e has no default: its effect is one of our measurements (AIMA's 4x3 example uses N_e = 5).
    Every action in every state must be tried N_e times, wall bumps included at c + penalty, so the
    Phase 1 cost grows with N_e; we test small values (1, 3, 5).

    Returns f(s, a, q, n) to pass as value_iteration(..., exploration=f).
    """
    if n_e < 0:
        raise ValueError(f"n_e must be >= 0, got {n_e}")
    if c_plus < 0:
        raise ValueError(f"c_plus must be >= 0 (costs are positive), got {c_plus}")

    def f(s, a, q, n):
        # s and a are unused here; they are in the signature so later variants can use them.
        if n < n_e:
            return c_plus
        return q

    return f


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
      - HOOK for the exploration function: `actions(s)` lists the actions to consider in s (default:
        the actions tried in s; pass e.g. `lambda s: ACTIONS` so untried actions are considered too),
        and `exploration(s, a, q, n)` returns the value to use for that action, given q = Q(s, a) from
        the model (None if untried) and n = N(s, a). Returning None skips the action.
        `exploration_function(n_e, c_plus)` builds the cost version of AIMA's f(u, n) for this hook.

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
            candidates = actions(s) if actions is not None else model.tried_actions(s)
            _, best = best_action(model, U, s, candidates, gamma, exploration)
            # No usable action (state never left yet): keep its current, optimistic value.
            U_new[s] = U[s] if best is None else best
            delta = max(delta, abs(U_new[s] - U[s]))
        U = U_new
        if delta < epsilon:
            return U, sweep
    return U, max_sweeps


class ADPAgent(Agent):
    """Active ADP agent on GridWorld (AIMA Ch. 22), COST VERSION: plain, door-memory or recency-weighted.

    Each step:
        1. act:     a = argmin_a f(Q(s, a), N(s, a))  over ACTIONS        (best_action)
        2. observe: record (s, a, s', cost) in the learned model           (TransitionModel)
        3. every vi_every steps: U+ = value_iteration(model, goals, f)     (Ch. 17, with f inside)

    State key s (team plan section 3, "Who knows what"; built by StateKeys in agents/state_keys.py,
    the same code the Q-learning baseline uses):
        plain ADP:        s = (cell, adjacent door statuses)          -- only what is visible now
        door-memory ADP:  s = (cell, last-seen status of EVERY door seen so far, sorted by door id)
    The memory is updated from obs.adjacent_doors on every observation and is never cleared, so it
    carries across episodes and into Phase 2. Once a door is seen in a new status, every state is a
    new key with N = 0, so the before/after experience is kept apart (see exploration_function).

    The agent does NOT know the map or the goal cell. Goal states are the states in which
    obs.at_goal was observed. Before the goal is ever seen, the optimism of f (and U = 0 for
    unknown states) drives exploration.

    Why value iteration stays bounded, even before the goal is seen: every state with an
    under-tried action has the fixed value c+, so every state with a known route to such a state
    (or to a goal) has a finite U, at most the known cost of that route. The goal is reachable and
    an agent cannot use up N_e everywhere without reaching it, so an exploring agent always has
    such a frontier. Only a state with no known route to any frontier or goal keeps growing (by at
    least c per sweep); max_sweeps stops that, and its U >= max_sweeps * c is then far above any
    real route, so it is never chosen.

    Parameters
        n_e         -- N_e of the exploration function (required: its effect is measured)
        c_plus      -- optimistic value c+ of an under-tried action (0 <= c+ <= c)
        gamma       -- discount factor (1 = expected travel cost, comparable to the A* oracle)
        vi_every    -- rerun value iteration every k steps. Default 5: AIMA re-solves every step,
                       the team plan says "every few steps (keeps it fast)". Between runs only U is
                       stale (by at most k - 1 steps); N(s, a) is read live inside f.
        door_memory -- False: plain ADP; True: door-memory ADP
        max_sweeps  -- cap per value-iteration run (see "bounded" above)
        decay       -- None: plain counts. lambda in (0, 1): recency-weighted ADP ("adp_recency"),
                       the plain state key with per-pair decayed counts (see TransitionModel).
                       Team plan range 0.95-0.99.

    Recency-weighted ADP (third version, team plan section 4): same state key as plain ADP, but
    each update first multiplies that pair's old N(s,a), N(s,a,s') and cost total by lambda, so a
    changed outcome takes over after a few tries instead of having to outnumber all old ones.
    Two restrictions, both checked:
      - not combined with door_memory: the plan has three versions, not a fourth mixed one;
      - N_e < 1/(1 - lambda): decayed counts never exceed 1/(1 - lambda), so a larger N_e would keep
        every action optimistic forever. Below that, reaching N_e takes a few more tries than
        N_e itself, because N after k tries is (1 - lambda^k)/(1 - lambda) < k.
    """

    def __init__(self, n_e, c_plus=0.0, gamma=1.0, vi_every=5, door_memory=False, max_sweeps=1000,
                 decay=None):
        if vi_every < 1:
            raise ValueError(f"vi_every must be >= 1, got {vi_every}")
        if decay is not None:
            if door_memory:
                raise ValueError("decay is for recency-weighted ADP; do not combine it with door_memory")
            # N_e >= 1/(1 - lambda) <=> N_e * (1 - lambda) >= 1 (written this way to avoid dividing).
            if 0 < decay < 1 and n_e * (1 - decay) >= 1:
                raise ValueError(f"n_e must be < 1/(1 - decay) = {1 / (1 - decay):.3g}, got {n_e}: "
                                 "decayed counts would never reach N_e")
        self.n_e = n_e
        self.c_plus = c_plus
        self.gamma = gamma
        self.vi_every = int(vi_every)
        self.door_memory = bool(door_memory)
        self.max_sweeps = int(max_sweeps)
        self.decay = decay
        if decay is not None:
            self.name = "adp_recency"
        else:
            self.name = "adp_door_memory" if self.door_memory else "adp_plain"

        self._f = exploration_function(n_e, c_plus)   # validates n_e and c_plus
        self.model = TransitionModel(decay)           # validates decay
        self.U = {}               # values from the last value-iteration run (empty = all 0)
        self._goals = {}          # ordered set of goal states, learned from obs.at_goal
        self._keys = StateKeys(door_memory)   # state keys + door memory (agents/state_keys.py,
                                              # shared with the Q-learning baseline)
        self._state = None        # current state key
        self._steps = 0           # steps observed, over all episodes
        self._vi_runs = 0
        self._vi_runs_triggered = 0   # extra runs, outside the vi_every schedule (block / door change)
        self._vi_capped = 0           # runs stopped by max_sweeps instead of converging
        self._total_sweeps = 0
        # Per-step timing (perf_counter seconds), one entry per observed step, all the same length:
        self._pending_decision = 0.0  # time of the last act(), waiting for its observe()
        self._decision_time = []      # time in act() only
        self._vi_time_step = []       # time of the value-iteration run in that step's observe(), else 0

    # ---------- state keys ----------

    def state_key(self, obs):
        """The state for an observation (see agents/state_keys.py). Never changes the memory."""
        return self._keys.key(obs)

    def _see(self, obs):
        """Update the memory, compute the state key, and note it as a goal if at_goal.
        Returns (state, door_changed)."""
        s, changed = self._keys.see(obs)
        if obs.at_goal:
            self._goals[s] = None
        return s, changed

    # ---------- the Agent interface ----------

    def reset(self, observation):
        """Start of an episode. The model, values, goals and door memory are all KEPT."""
        self._state, _ = self._see(observation)

    def act(self, observation):
        """a = argmin over ACTIONS of f(Q(s, a), N(s, a)); ties go to the first in ACTIONS.
        A brand-new state has every action untried, so it gets ACTIONS[0] at value c+."""
        t0 = time.perf_counter()
        if self._state is None:                     # act() before reset(): be safe
            self._state, _ = self._see(observation)
        a, _ = best_action(self.model, self.U, self._state, ACTIONS, self.gamma, self._f)
        self._pending_decision = time.perf_counter() - t0
        return a

    def observe(self, transition):
        """Learn from one step: record (s, a, s', cost), then replan.

        Value iteration runs every vi_every steps (the schedule), and also IMMEDIATELY on a surprise:
          - a SURPRISING OUTCOME: the action had been tried here before (N(s, a) > 0) but led to an
            s' the model had never seen for it (P(s'|s, a) was 0), e.g. a known route is now
            blocked, or a blocked door now lets the robot through; or
          - a door is seen in a status different from the remembered one.
        A rerun then spreads the new information backwards now, instead of up to vi_every - 1 steps
        later. Why not "every blocked move": during exploration every first bump into a wall is a
        block, which made about half of all runs triggered and doubled the planning time, with
        almost no change in episode costs (measured on map1/map2, one seed). A first try (N = 0) is
        exploration, not a surprise. This rule uses no map knowledge and no wall/door labels.
        Extra runs are counted (vi_runs_triggered) so their value can be checked. They cannot fix
        count mixing in plain ADP (one new outcome among many old ones barely changes Q), and right
        after a door-memory change the new states have no data yet, so there they help little.
        """
        s_next, door_changed = self._see(transition.observation)
        s, a = self._state, transition.action
        surprising_outcome = self.model.tried(s, a) > 0 and self.model.prob(s, a, s_next) == 0.0
        self.model.record(s, a, s_next, transition.cost)
        self._state = s_next
        self._steps += 1

        scheduled = self._steps % self.vi_every == 0
        surprise = surprising_outcome or door_changed
        vi_time = 0.0
        if scheduled or surprise:
            t0 = time.perf_counter()
            self._replan()
            vi_time = time.perf_counter() - t0
            if not scheduled:
                self._vi_runs_triggered += 1

        self._decision_time.append(self._pending_decision)
        self._vi_time_step.append(vi_time)
        self._pending_decision = 0.0                 # 0 if the next observe() has no act() before it

    def _replan(self):
        """U+ = value iteration on the learned model, with the exploration function inside."""
        self.U, sweeps = value_iteration(self.model, self._goals, gamma=self.gamma,
                                         max_sweeps=self.max_sweeps,
                                         actions=lambda s: ACTIONS, exploration=self._f)
        self._vi_runs += 1
        self._total_sweeps += sweeps
        if sweeps >= self.max_sweeps:   # may also count a run that converged on exactly the last sweep
            self._vi_capped += 1

    # ---------- read-only views for tests, logging and the dashboard ----------

    @property
    def state(self):
        return self._state

    @property
    def memory(self):
        """door_id -> last-seen is_open (a copy)."""
        return self._keys.memory

    @property
    def goals(self):
        return list(self._goals)

    def log(self):
        """Algorithm internals as a plain dict of names -> numbers or NumPy arrays, over the agent's
        whole life (all episodes). The exact logging format is defined later by logging_utils/.

        Timing (per observed step, all arrays the same length):
            decision_time   -- seconds in act() only
            vi_time_step    -- seconds of the value-iteration run in that step's observe() (0 if none)
            total_step_time -- decision_time + vi_time_step
        FAIRNESS: MCTS plans inside act(), ADP plans inside observe(). Timing only act() would make
        ADP look unfairly fast, so latency comparisons between agents must use total_step_time.
        """
        n = np.array(self.model.pair_counts(), dtype=float)
        decision = np.array(self._decision_time, dtype=float)
        vi = np.array(self._vi_time_step, dtype=float)
        return {
            "vi_runs": self._vi_runs,
            "vi_runs_triggered": self._vi_runs_triggered,
            "vi_capped": self._vi_capped,
            "total_sweeps": self._total_sweeps,
            "model_states": len(self.model.states()),
            "goal_states": len(self._goals),
            "pairs_tried": len(n),
            "pairs_under_n_e": int(np.sum(n < self.n_e)),   # tried, but still explored optimistically
            "n_sa_min": float(n.min()) if len(n) else 0.0,
            "n_sa_mean": float(n.mean()) if len(n) else 0.0,
            "n_sa_max": float(n.max()) if len(n) else 0.0,
            "decision_time": decision,
            "vi_time_step": vi,
            "total_step_time": decision + vi,
        }
