"""Q-learning baseline (Watkins and Dayan 1992; AIMA Ch. 22), same state representation as ADP.

Owner: Vaenkatakrishnan Srinivasan (Member 3)
Status: core done: the update rule (cost version), goal/timeout handling, the learning-rate
schedules, the action choice with ADP's exploration function, and log(). Tested on GridWorld
(tiny maze, map1 optimal cost, reproducibility across processes): tests/test_qlearning.py.
See docs/AfterShift_Team_Context.md for the agreed design.

Q-learning is MODEL-FREE: unlike ADP it never estimates P(s'|s,a) and never runs value iteration.
It keeps one number Q(s, a) per state-action pair and corrects it a little after every step.

Our problem MINIMISES travel cost, while AIMA writes Q-learning with rewards that are MAXIMISED.
Every place where this file differs from the book because of that is marked "COST VERSION".
"""

import time

import numpy as np

from agents.adp import exploration_function
from agents.base import ACTIONS, Agent
from agents.state_keys import StateKeys

ALPHA_SCHEDULES = ("fixed", "decay")


def decaying_alpha(n):
    """AIMA's learning-rate schedule for Q-learning (Ch. 22, 4x3 example): alpha(N) = 60 / (59 + N).

    n = N(s, a) AFTER counting the current visit, so the first update uses 60/60 = 1 (the first sample
    replaces the initial 0 completely), the 10th uses 60/69 ~ 0.87, the 100th 60/159 ~ 0.38, and it
    keeps falling. It satisfies sum alpha = infinity and sum alpha^2 < infinity, the condition under
    which Q-learning converges to the true values in a STATIONARY world.
    """
    return 60.0 / (59.0 + n)


class QLearningAgent(Agent):
    """Q-learning agent on GridWorld (AIMA Ch. 22 Q-LEARNING-AGENT), COST VERSION, plain or door-memory.

    Each step:
        1. act:     a = argmin over ACTIONS of f(Q(s, a), N(s, a))       (same f as ADP)
        2. observe: N(s, a) += 1, then
                    Q(s, a) <- Q(s, a) + alpha * [ c + gamma * min_a' Q(s', a') - Q(s, a) ]

    Variables
        s, a     -- state key and the action CHOSEN in it (after a slip the move went sideways, but the
                    agent learns about the action it chose: that is what it can control)
        c        -- cost paid for the step (move cost, plus the penalty if blocked)
        s'       -- state key after the step
        Q(s, a)  -- estimated total cost of doing a in s and then acting optimally until the goal
        N(s, a)  -- how many times a was taken in s (for the exploration function and alpha(N))
        alpha    -- learning rate: how far Q moves towards the new sample (see alpha_schedule)
        gamma    -- discount (1 = undiscounted expected travel cost, as in ADP)

    COST VERSION, differences from AIMA's Q-LEARNING-AGENT:
      1. AIMA maximises reward:  Q <- Q + alpha * [ r + gamma * max_a' Q(s', a') - Q ].
         We minimise cost: r becomes c and max becomes min (the best next action is the CHEAPEST one).
      2. AIMA sets Q(s, None) = r in a terminal state. Here the goal is absorbing with no future cost,
         so a step INTO the goal has target c alone (no gamma * min Q(goal, .) term).
      3. Action choice is argmin of f instead of argmax of f.

    Goal versus timeout (why it matters). An episode ends either at the goal or when the step limit T
    is reached (Transition.done is True in both cases). Only the goal is a real terminal state: from it
    there is truly nothing more to pay. The time limit is an artificial cut-off of the experiment, not
    a property of the cell where the robot happens to stand at step T; from that cell the true
    cost-to-go is still the cost of walking to the goal. If a timeout were treated as terminal, the
    target would be c alone, i.e. "cost-to-go 0", and that cell would look as cheap as the goal. The
    agent would then be pulled back towards wherever it once timed out. So at a timeout we bootstrap
    normally with min_a' Q(s', a'). We test for the goal with observation.at_goal, NOT with done.

    Exploration (same as ADP, for a fair comparison): exploration_function(n_e, c_plus) from
    agents/adp.py, f(q, n) = c+ if n < N_e else q. As in AIMA's Q-learning agent, f is used only to
    CHOOSE the action; the update itself uses the raw min_a' Q(s', a'). (ADP instead applies f inside
    value iteration.) Optimism still spreads backwards, because Q starts at 0 for every pair: an
    unvisited s' has min Q = 0, which is below any true cost (every move costs c > 0). This is the
    same optimistic 0 as ADP's unseen states, and consistent with c+ = 0.

    The agent does NOT know the map or the goal cell: it only reads observation.at_goal.

    Parameters
        n_e            -- N_e of the exploration function (required: its effect is measured, as in ADP)
        alpha          -- fixed learning rate, 0 < alpha <= 1 (default 0.5; trade-off in the notes)
        c_plus         -- optimistic value of an under-tried action (0 <= c+ <= c)
        gamma          -- discount factor, 0 < gamma <= 1
        door_memory    -- False: plain state; True: door-memory state (agents/state_keys.py)
        alpha_schedule -- "fixed": alpha every update. "decay": AIMA's alpha(N) = 60 / (59 + N);
                          `alpha` is then unused.
          Difference: a fixed alpha makes Q an exponentially recency-weighted average of its targets
          (the k-th most recent target has weight alpha * (1 - alpha)^k), so old experience fades and
          Q keeps following a building that changes; but Q never stops moving, so with slips it is
          always a little noisy. The decaying alpha averages ALL targets more and more equally, so it
          converges in a stable building, but after many Phase-1 visits alpha is small and a change
          is learned slowly (it behaves like plain ADP's counts, which also never forget).
    """

    def __init__(self, n_e, alpha=0.5, c_plus=0.0, gamma=1.0, door_memory=False,
                 alpha_schedule="fixed"):
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if not 0 < gamma <= 1:
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if alpha_schedule not in ALPHA_SCHEDULES:
            raise ValueError(f"alpha_schedule must be one of {ALPHA_SCHEDULES}, got {alpha_schedule!r}")
        self.n_e = n_e
        self.alpha = float(alpha)
        self.c_plus = c_plus
        self.gamma = float(gamma)
        self.door_memory = bool(door_memory)
        self.alpha_schedule = alpha_schedule
        self.name = "qlearning_door_memory" if self.door_memory else "qlearning_plain"

        self._f = exploration_function(n_e, c_plus)   # the SAME f as ADP; validates n_e and c_plus
        self._keys = StateKeys(door_memory)            # the SAME state keys as ADP
        # Tables. Plain dicts keep insertion order, so anything that iterates them (logs, dashboard)
        # is identical in every run; the agent itself only looks pairs up, never iterates them.
        self.Q = {}         # (s, a) -> Q(s, a); a missing pair counts as 0.0 (optimistic)
        self.N = {}         # (s, a) -> N(s, a), number of updates of that pair
        self._states = {}   # ordered set of every state seen (start or result)
        self._state = None  # current state key
        self._q_updates = 0
        # Per-step timing (perf_counter seconds), one entry per observed step, all the same length
        # (same pattern as ADPAgent):
        self._pending_decision = 0.0  # time of the last act(), waiting for its observe()
        self._decision_time = []      # time in act() only
        self._update_time_step = []   # time of the Q update in that step's observe()

    # ---------- the table ----------

    def q(self, s, a):
        """Q(s, a), or 0.0 if the pair was never updated (optimistic start)."""
        return self.Q.get((s, a), 0.0)

    def tried(self, s, a):
        """N(s, a): how many times action a was taken (and Q updated) in state s."""
        return self.N.get((s, a), 0)

    def learning_rate(self, n):
        """alpha for an update whose pair has now been tried n times (n >= 1)."""
        if self.alpha_schedule == "decay":
            return decaying_alpha(n)
        return self.alpha

    def best_action(self, s):
        """argmin over ACTIONS of f(Q(s, a), N(s, a)). Only a strictly lower value replaces the current
        best, so ties go to the FIRST action in ACTIONS (same rule as ADP's best_action), and the
        choice is the same in every run. Returns (action, value)."""
        best_a, best_v = None, None
        for a in ACTIONS:
            v = self._f(s, a, self.q(s, a), self.tried(s, a))
            if best_v is None or v < best_v:
                best_a, best_v = a, v
        return best_a, best_v

    def _see(self, obs):
        s, _ = self._keys.see(obs)    # door changes need no special action in Q-learning
        self._states[s] = None
        return s

    # ---------- the Agent interface ----------

    def reset(self, observation):
        """Start of an episode. Q, N and the door memory are all KEPT."""
        self._state = self._see(observation)

    def act(self, observation):
        """a = argmin over ACTIONS of f(Q(s, a), N(s, a)); ties go to the first in ACTIONS."""
        t0 = time.perf_counter()
        if self._state is None:                    # act() before reset(): be safe
            self._state = self._see(observation)
        a, _ = self.best_action(self._state)
        self._pending_decision = time.perf_counter() - t0
        return a

    def observe(self, transition):
        """One Q-learning update for the step just taken (COST VERSION):

            N(s, a) += 1
            target  = c                                   if s' is the goal (observation.at_goal)
                    = c + gamma * min_a' Q(s', a')        otherwise (including a timeout)
            Q(s, a) <- Q(s, a) + alpha(N(s, a)) * (target - Q(s, a))

        N is counted first, as in AIMA, so the decaying schedule uses alpha(1) = 1 on the first visit.
        """
        t0 = time.perf_counter()
        s_next = self._see(transition.observation)
        s, a = self._state, transition.action
        key = (s, a)

        n = self.tried(s, a) + 1
        self.N[key] = n
        if transition.observation.at_goal:
            target = transition.cost                       # goal: no future cost
        else:
            target = transition.cost + self.gamma * min(self.q(s_next, b) for b in ACTIONS)
        old = self.q(s, a)
        self.Q[key] = old + self.learning_rate(n) * (target - old)

        self._q_updates += 1
        self._state = s_next

        self._update_time_step.append(time.perf_counter() - t0)
        self._decision_time.append(self._pending_decision)
        self._pending_decision = 0.0                 # 0 if the next observe() has no act() before it

    # ---------- read-only views for tests, logging and the dashboard ----------

    @property
    def state(self):
        return self._state

    @property
    def memory(self):
        """door_id -> last-seen is_open (a copy)."""
        return self._keys.memory

    def log(self):
        """Algorithm internals as a plain dict of names -> numbers or NumPy arrays, over the agent's
        whole life (all episodes), in the same style as ADPAgent.log(). The exact logging format is
        defined later by logging_utils/.

        Counts:
            q_updates        -- Q updates done (one per observed step)
            q_states         -- states in the table (seen as a start or a result)
            pairs_tried      -- (s, a) pairs with N(s, a) > 0  (= pairs with a Q entry)
            pairs_under_n_e  -- tried, but still chosen optimistically by f (N < N_e)
            n_sa_min/mean/max -- summary of N(s, a) over the tried pairs (exploration counts)

        Timing (per observed step, all arrays the same length):
            decision_time    -- seconds in act() only (the argmin over 4 actions)
            update_time_step -- seconds of the Q update in that step's observe()
            total_step_time  -- decision_time + update_time_step
        Q-learning plans nothing: its whole per-step computation is one argmin in act() and one
        update over 4 actions in observe(), so total_step_time is tiny and almost constant. It is
        logged under the same name as ADP's (act + value iteration) and MCTS's (act with search), so
        latency comparisons between agents always use the same column: computation per real step.
        Q-learning's price is paid in environment steps instead, which the runner logs.
        """
        n = np.array(list(self.N.values()), dtype=float)
        decision = np.array(self._decision_time, dtype=float)
        update = np.array(self._update_time_step, dtype=float)
        return {
            "q_updates": self._q_updates,
            "q_states": len(self._states),
            "pairs_tried": len(n),
            "pairs_under_n_e": int(np.sum(n < self.n_e)),
            "n_sa_min": float(n.min()) if len(n) else 0.0,
            "n_sa_mean": float(n.mean()) if len(n) else 0.0,
            "n_sa_max": float(n.max()) if len(n) else 0.0,
            "decision_time": decision,
            "update_time_step": update,
            "total_step_time": decision + update,
        }
