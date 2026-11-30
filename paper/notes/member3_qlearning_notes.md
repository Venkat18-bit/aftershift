# Member 3 notes: Q-learning baseline (agents/qlearning.py)

## Shared state representation (agents/state_keys.py)
**Equations:**
- Plain: s = (cell, statuses of the doors adjacent to the robot now).
- Door-memory: s = (cell, last-seen status of every door seen so far, sorted by door id).

Q-learning is the base comparison for active ADP, so the two must see the world in exactly the same
way: any difference in their results should come from the learning method, not from the state. The
state-key code that was written for ADP was therefore moved into one small class, StateKeys, that both
agents use. A plain state is the robot's cell plus the doors it can see now; a door-memory state adds
the last status in which the robot saw each door, kept across episodes. Moving the code did not change
ADP: episode costs and logged counts were identical before and after (30 episodes, both versions,
two maps).

## Q-learning update (cost version), goal and timeout, action choice
**Equations (AIMA Ch. 22 Q-learning, adapted to costs):**
- AIMA: Q(s,a) ← Q(s,a) + α·[r + γ·max_a′ Q(s′,a′) − Q(s,a)].
- Cost version: N(s,a) ← N(s,a) + 1;  Q(s,a) ← Q(s,a) + α·[c + γ·min_a′ Q(s′,a′) − Q(s,a)],
  with target c alone when s′ is the goal. A timeout is not terminal.
- Learning rate: fixed α, or AIMA's decaying α(N) = 60/(59 + N(s,a)).
- Action: a = argmin_a f(Q(s,a), N(s,a)), with f(q,n) = c⁺ if n < N_e else q (the same f as ADP).
  Ties go to the first action in the fixed order (up, down, left, right). Q starts at 0.

Q-learning (Watkins & Dayan 1992; Russell & Norvig 2021, Ch. 22) is model-free. Instead of learning
transition probabilities and solving them by value iteration, it keeps one estimate Q(s,a) per
state–action pair. After every step it moves that estimate a fraction α towards the one-step target:
the cost just paid plus the estimated cost of the best next action. Because our task minimises cost,
the book's reward becomes a cost and its maximum becomes a minimum. Only reaching the goal ends the
future: a step into the goal has target c alone. An episode cut off by the step limit is not treated
as terminal. The limit belongs to the experiment, not to the cell where the robot stopped, and
treating it as terminal would give that cell a cost-to-go of zero, making it look as good as the goal.

For a fair comparison, Q-learning chooses actions with the same exploration function as ADP: an action
tried fewer than N_e times is valued at the optimistic constant c⁺ = 0. As in AIMA's Q-learning agent,
f is used only to choose the action, while the update uses the plain minimum over Q. (ADP applies f
inside value iteration.) Q values start at 0, below any true cost, so unvisited states look cheap and
this optimism spreads backwards through the updates. Both agents use the same state representation.

**Design decisions.**
- **Fixed or decaying learning rate.** With a fixed α, Q is an exponentially recency-weighted average of
  its targets (the k-th most recent target has weight α(1−α)ᵏ). It keeps following a building that
  changes, but it never settles completely, so with slips it stays somewhat noisy. AIMA's decaying
  α(N) = 60/(59+N) meets the conditions Σα = ∞, Σα² < ∞, under which Q-learning converges in a
  stationary world. After many visits in Phase 1, however, α is small, so a change is learned slowly,
  much like plain ADP's counts. Fixed α is the default; the decaying schedule is available for comparison.
- **Default α = 0.5 (a proposal; its effect is to be measured).** For a fixed α, the number of visits
  needed to move 90% of the way to a new value is ln 0.1 / ln(1−α): about 3 for α = 0.5, 10 for 0.2
  and 22 for 0.1. With slips, the steady-state variance of Q is about α/(2−α) times the variance of
  the targets: about 1/3 for α = 0.5 and 1/19 for 0.1. Without slips, α = 1 would be exact, but with
  slips it would copy every unlucky sample. α = 0.5 adapts within a few visits and still averages out
  part of the noise. The values 0.1, 0.2 and 1.0 are candidates to test, not results.
- **Logging and timing.** For every run the agent logs the number of Q updates, the size of its table
  (states and tried state–action pairs), the exploration counts N(s,a) (minimum, mean, maximum, and
  how many pairs are still below N_e), and the time of every step. Total step time = time to choose
  the action (an argmin over four actions) + time of the one Q update after the move. Q-learning plans
  nothing, so this time is small and nearly constant. It is logged under the same name as ADP's
  (action choice plus value iteration) and MCTS's (action choice with search), so that latency
  comparisons use the same quantity for every agent. Q-learning's cost shows up instead in the number
  of environment steps it needs.
- **Learning about the chosen action.** After a slip the robot moved sideways, but the update is made for
  the action the agent chose, because that is the only thing it controls. The learned Q values
  therefore include the effect of slips, just as ADP's learned transition probabilities do.

## Q-learning on GridWorld: correctness and a first comparison with ADP
**Checked:** without slips the problem is deterministic, and the cost version of Q-learning should
converge to Q*(s,a) = c(s,a) + min_a′ Q*(s′,a′), the shortest-path values. The greedy route should
then be the shortest one.

On a 5×6 test maze with a dead end, Q-learning (N_e = 1, α = 0.5) explores in its first episode and
then follows the 6-move shortest route. On map 1 with all doors open, it reaches the breadth-first-search
optimum of 12 and stays there. With the same seed and parameters, two runs give identical episode
costs and logged counts, with slips switched on so that the seed matters, and also in two separate
Python processes with different string-hash seeds.

**First measurement (map 1, all doors open, no slips, N_e = 1; one deterministic run, so the seed has no
effect; Phase-1 learning only, not a Phase-2 result).** First episode from which the cost stays at 12
over 300 episodes, and environment steps taken before it:

| Agent | Stays at 12 from episode | Env steps before it |
|---|---|---|
| Plain ADP | 5 | 393 |
| Q-learning, α = 0.5 | 149 | 5,417 |
| Q-learning, α = 1.0 | 33 | 2,366 |
| Q-learning, α = 0.2 | 183 | 10,494 |
| Q-learning, α(N) = 60/(59+N) | 62 | 2,829 |

**Interpretation (explanation of this one run, not yet a general result).** ADP reruns value iteration
on its whole learned model every few steps, so a single observation (for example, the goal being
found) reaches every state at once. Q-learning changes one Q value per real step, so information
travels back along the route by only one state per visit. Every Q value also starts at 0, below its
true value. With α < 1, each update closes only part of the remaining gap, so many off-route actions
stay underestimated for a long time, and the greedy argmin keeps trying them. In effect, the
optimistic start keeps the agent exploring long after the exploration function (N_e = 1) has stopped.
A smaller α makes this period longer. Without slips, α = 1 is exact (the update sets Q to its target),
so it is the fastest here. With slips it would copy every unlucky sample, which is the trade-off
behind the default; this still has to be measured with slips. This is the expected price of
model-free learning that the comparison with ADP is meant to show: Q-learning needs very little
computation per step but many more environment steps.
