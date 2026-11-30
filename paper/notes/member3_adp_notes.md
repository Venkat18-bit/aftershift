# Member 3 notes: active ADP (agents/adp.py)

## TransitionModel (learned model)
**Equation (AIMA Ch. 22, maximum-likelihood model):**
P̂(s′|s,a) = N(s,a,s′) / N(s,a), and expected immediate cost
ĉ(s,a) = Σ_s′ P̂(s′|s,a)·c(s,a,s′) = (total cost observed for (s,a)) / N(s,a).

The ADP agent maintains a maximum-likelihood model of the environment learned from experience
(Russell & Norvig 2021, Ch. 22). For each state–action pair it counts N(s,a) and, for each observed
successor, N(s,a,s′), giving P̂(s′|s,a) = N(s,a,s′)/N(s,a). Because our task minimises travel cost
rather than maximising reward, the model records the total cost observed for each (s,a); the mean
cost equals the expected immediate cost Σ_s′ P̂(s′|s,a)c(s,a,s′), so outcome-dependent costs such as
blocked-move penalties are represented exactly in expectation.

## Value iteration (cost version)
**Equation (AIMA Ch. 17 Bellman update, adapted to costs):**
U(G) = 0;  U_{i+1}(s) = min_a Σ_s′ P̂(s′|s,a)·[c(s,a,s′) + γ·U_i(s′)] = min_a [ĉ(s,a) + γ·Σ_s′ P̂(s′|s,a)·U_i(s′)],
stopping when δ = max_s |U_{i+1}(s) − U_i(s)| < ε, or after a maximum number of sweeps.

After updating its model, the ADP agent solves the learned MDP by value iteration (Russell & Norvig
2021, Ch. 17). Because the task minimises cost, the book's maximisation over expected reward becomes a
minimisation over expected cost, and the goal is an absorbing state with U(G) = 0. We use γ = 1, so
U(s) is the expected travel cost from s to the goal, in the same units as the A* oracle. Since AIMA's
stopping test ε(1−γ)/γ is undefined at γ = 1, we stop when the largest change in one sweep is below
ε = 10⁻⁶, with a cap on the number of sweeps; the number of sweeps is logged as a measure of planning
cost. Actions never tried have no model and are left out, and states never left keep their optimistic
initial value 0; the exploration function (next step) plugs into a hook in the update.

## Exploration function (cost version)
**Equation (AIMA Ch. 22, adapted to costs):**
AIMA: f(u, n) = R⁺ if n < N_e, else u.  Cost version: f(q, n) = c⁺ if n < N_e, else q,
used inside value iteration: U⁺_{i+1}(s) = min_a f( ĉ(s,a) + γ·Σ_s′ P̂(s′|s,a)·U⁺_i(s′), N(s,a) ).

Active ADP must trade off exploiting its learned model against trying actions it knows little about.
Following Russell & Norvig (2021, Ch. 22), value iteration uses an exploration function: an action
tried fewer than N_e times in a state is valued at an optimistic constant c⁺ instead of its model
estimate. Because we minimise cost, the book's optimistic high reward R⁺ becomes an optimistic low
cost c⁺, which replaces the whole action value Q(s,a) (step cost plus cost-to-go). It must not exceed
the true value of any action. Every move costs at least c > 0, so any c⁺ in [0, c] is valid, and we
use c⁺ = 0. Because f is applied inside the value update, the optimism spreads backwards: states that
lead to under-explored states also look cheap, so the agent is drawn towards unexplored parts of the
building. With N_e = 0 the method reduces exactly to plain value iteration on the learned model.

**Expected failure (hypothesis H3/H4, to be tested, not a result).** In plain ADP the state is the
robot's cell plus the status of adjacent doors. Standing next to a door B that has just reopened is a
new state and would be explored, but the cells leading towards B see no door, so their states did not
change. These states used up their N_e tries in Phase 1, so their values come from counts that mix
many old "B closed" outcomes with few new ones. The route towards B still looks expensive, exploration
has stopped there, and the robot rarely goes near B to notice that it reopened. Door-memory ADP keeps
the last-seen status of every door in the state: after the robot sees B open once, every state is new
(N = 0), and the exploration function is optimistic again everywhere.

## ADP on GridWorld: correctness check with the true model
**Equation checked:** with the exact deterministic model (P = 1 for the one real outcome), the cost
version of the Bellman equation becomes U(s) = min_a [c(s,a) + U(s′)] with U(G) = 0. This is the
shortest-path equation, so U(s) must equal the breadth-first-search distance from s to G
(every move costs 1; a failed move costs 1 + penalty and leads back to s, so it is never optimal).

Before the agent learns anything, we checked that value iteration solves the real buildings correctly.
For each of the three maps and each open/closed combination of its doors (16 configurations in all),
we built the true transition model directly from the grid. We built it independently of the
simulator code, so this is a separate check. Value iteration on that model gave exactly the
breadth-first-search shortest cost to the goal from every enterable cell, and it converged well within the sweep cap.
This confirms the cost-version update, the goal handling and the stopping rule on the real maps. Any
later gap between ADP and the oracle comes from the learned model or from exploration, not from the
planner.

## ADP agent on GridWorld (plain and door-memory)
**Equations:**
- State key, plain ADP: s = (cell, statuses of the doors adjacent to the robot now).
- State key, door-memory ADP: s = (cell, last-seen status of every door seen so far, sorted by door id).
- Action: a = argmin_a f(Q(s,a), N(s,a)), with Q(s,a) = ĉ(s,a) + γ·Σ_s′ P̂(s′|s,a)·U⁺(s′).
- Learning: record (s, a, s′, cost) after each step, so N(s,a) and N(s,a,s′) increase and P̂ and ĉ change.
- Replanning: U⁺ = value iteration on the learned model, with f inside, every k = 5 steps.

The ADP agent knows neither the map nor the goal cell. It learns a model of the building only from
what it observes: its own cell, the doors adjacent to it, and whether it has reached the goal. The
goal states are simply the states in which it has been observed at the goal. At each step it chooses
the action with the lowest exploration-adjusted value, records the observed transition, and every
five steps recomputes its values by value iteration on the learned model (AIMA re-solves after every
step; replanning every few steps keeps the cost low, and the visit counts used by the exploration
function are always current).

The two versions differ only in the state. Plain ADP uses the robot's cell plus the doors it can see
now. Door-memory ADP also remembers the last-seen status of every door, across episodes. So once the
robot sees a door in a new status, all of its states are new, with no counts, and the experience from
before and after a change is learned separately.

## ADP agent: replanning on surprises, logging and timing
**Rule:** replan when (steps mod k = 0), or when a surprise happens. A surprise is either:
- N(s,a) > 0 and P̂(s′|s,a) = 0 just before recording, or
- a door is seen with a status different from the remembered one.

**Latency:** total step time = time in act() + time of value iteration in that step's observe().

Besides its regular schedule, the agent replans immediately after a surprise. A surprise is either an
outcome its model gives probability zero for an action it has already tried (for example, a known
route is suddenly blocked, or a blocked door now lets it through), or a door seen in a different
status from the one remembered. First tries are exploration, not surprises. For every run the agent
logs the number of value-iteration runs (scheduled and triggered), the sweeps, the model size, the
exploration counts N(s,a), and the time per step. The time per step includes the planning done
after each move, not only the action choice.

## Design decisions
- **γ = 1 (no discounting).** Each episode ends at the goal G, all move costs are positive and G is
  reachable (the map validator guarantees this even with every door closed). This is an episodic
  stochastic-shortest-path problem, for which undiscounted value iteration converges (Bertsekas &
  Tsitsiklis). AIMA uses γ < 1 to guarantee convergence on infinite-horizon problems, which we do not
  have. With γ = 1, U(s) is the expected total travel cost from s to G, in the same units as the A*
  oracle's path cost, so ADP values and excess cost can be compared to the oracle directly.
- **Unseen states start at U = 0.** Every move costs more than 0, so the true cost-to-go of any
  non-goal state is greater than 0. U = 0 is therefore an optimistic lower bound: an unknown state
  looks cheap, which draws the agent towards it. This plays the same role as AIMA's optimistic
  reward R⁺ for unexplored states.
- **Synchronous ("Jacobi") sweeps, as in AIMA.** Each sweep computes U_{i+1} only from U_i, so results
  do not depend on the order in which states are visited. This keeps runs reproducible across machines.
- **Actions kept in first-tried order (dict as an ordered set, not a set).** Jacobi sweeps make the
  values independent of iteration order, but the agent's action choice (argmin over Q) breaks ties by
  iteration order. Python randomises string hashing per process, so a set could pick different
  actions in two runs with the same seed. Insertion order keeps runs exactly reproducible.
  The model's states and the states swept by value iteration use the same pattern (model states in
  first-seen order, then unseen goals), so the values U also come out in the same order in every run.
- **Sweep cap.** A state whose only known actions loop back to itself (e.g. trying a closed door) has
  no known route to G, and its U grows by the move cost each sweep. The cap stops this; the
  exploration function and further experience then supply a route.
- **c⁺ = 0.** The optimistic value must be ≤ the true cost-to-go of any action, which is at least the
  move cost c > 0. 0 satisfies this for any c and gives the strongest pull towards untried actions.
  If c⁺ were higher than a real action value, untried actions would look worse than known ones and the
  agent would stop exploring.
- **N_e chosen by the caller and measured.** Every action in every reachable state must be tried N_e
  times before the agent relies on its model, including bumps into walls at c + penalty each. So the
  Phase 1 cost grows with N_e, and we test small values (N_e = 1, 3, 5). (AIMA's 4×3 example uses
  N_e = 5.)
- **Exploration inside value iteration, not only at action choice.** Applying f in the update makes
  the optimism propagate to states that lead to unexplored ones (AIMA's U⁺). Ties between equally good
  actions go to the first action in the fixed order of ACTIONS, so runs stay reproducible.
- **Replan every vi_every = 5 steps.** AIMA re-solves after every step; the team plan asks for "every few
  steps (keeps it fast)". One value-iteration run on a fully known 15×15 map takes about 6–12 ms, so
  replanning every step would cost about 10 ms per step. Between runs only the values are up to 4 steps
  old; the counts N(s,a) used by the exploration function are read live. How often replanning is
  needed is one of our measurements, so vi_every is a parameter.
- **Sweep cap of 1000 per run, and why values stay bounded.** A state with an under-tried action has the
  fixed value c⁺, so any state with a known route to such a state, or to a goal, has a finite value.
  This holds even before the goal has ever been seen. Only a state with no known route to either keeps
  growing, by at least c per sweep. The cap stops it at a value ≥ 1000·c, far above any real route
  (≤ 36), so that state is never chosen.
- **Goal states learned from observation.** The agent is not told the goal cell. A state is a goal
  once the robot has been observed there with at_goal = True. Until then, the optimistic value 0 of
  unknown states plays the same role.
- **Door memory is kept in both versions** (only the door-memory key uses it), so both can detect
  "a door differs from what was last seen".
- **Replan on surprises, not on every blocked move.** The first rule tried was "replan after any blocked
  move". During exploration every first bump into a wall is a blocked move. In a smoke run (one seed,
  N_e = 1, 30 episodes on map1 and map2) about half of all value-iteration runs were triggered this
  way, and the planning time roughly doubled, with almost no change in episode costs. So a replan is
  triggered only by an outcome the model gave probability zero for an action already tried, or by a
  changed door. This needs no map knowledge and no wall/door labels. Extra runs are counted
  separately, so we can check how much they help after a change.
- **Fairness in timing: latency includes planning.** MCTS plans inside act(), but ADP plans inside
  observe() (value iteration after the move). Timing only act() would make ADP look unfairly fast in
  the equal-computation comparison. The agent therefore logs, per step, decision_time (act only),
  vi_time_step (value iteration in that step's observe, 0 if none), and total_step_time (both), and
  latency comparisons between agents use total_step_time.

## Recency-weighted model (per-pair decay)
**Equations (exponentially weighted maximum-likelihood model; team plan §4):** before each new
observation of (s,a), with decay factor λ ∈ (0,1):
N(s,a) ← λ·N(s,a) + 1,  N(s,a,s′) ← λ·N(s,a,s′) + [s′ observed],  C(s,a) ← λ·C(s,a) + c,
so P̂(s′|s,a) = N(s,a,s′)/N(s,a) and ĉ(s,a) = C(s,a)/N(s,a) as before. Weight of an observation k tries
ago: λ^k; half-life ln 2/(−ln λ) = 13.5 tries (λ = 0.95) to 69 tries (λ = 0.99); N(s,a) → 1/(1−λ).

Plain ADP weights every observation equally, so after a change the model needs as many new
observations as it had old ones before the new outcome dominates. The recency-weighted model
multiplies a pair's old counts, and its cost total, by λ each time that pair is updated. All three are
scaled together, so the probabilities and the mean cost remain consistent ratios; scaling alone does
not change them, and only the new observation, which keeps weight 1, gains influence. The estimate
becomes an exponential moving average whose step size 1/N(s,a) tends to 1−λ (0.05 to 0.01), the same
recency bias as Q-learning with a fixed learning rate. With no decay the model is unchanged (checked
with a before/after snapshot of plain and door-memory runs, which are identical).

Example (λ = 0.5; outcomes x, x, y at costs 1, 1, 3): N = 1.75, N(x) = 0.75, N(y) = 1, C = 3.75, so
P̂(y) = 0.571 and ĉ = 2.14, against 0.333 and 1.67 with plain counts.

## Recency-weighted ADP agent
**Equations:** same agent loop and state key as plain ADP, s = (cell, adjacent door statuses), with
the recency-weighted model above. Constraint: N_e < 1/(1−λ), since N(s,a) after k tries is
(1−λ^k)/(1−λ) < 1/(1−λ). Exploration still uses f(q, n) = c⁺ if n < N_e, with n the decayed count.

Recency-weighted ADP is the third version of the agent. It keeps plain ADP's state (the robot's cell and
the doors it can see) and changes only how the model weighs experience: each update of a state–action
pair first discounts that pair's earlier observations by λ (team plan range 0.95–0.99). After a door
closes, the new "blocked" outcome therefore takes over after a number of tries set by λ, instead of
having to outnumber everything observed in Phase 1. It is not combined with door memory, so the three
versions stay distinct. Because decayed counts never exceed 1/(1−λ), N_e must be smaller than that
(20 for λ = 0.95), or exploration would never end; reaching N_e also takes slightly more tries than
with plain counts (with λ = 0.6 and N_e = 2: four tries instead of two, tested). With no decay the agent
is exactly plain ADP (identical costs and counts, tested), and runs are reproducible across processes.

## Design decision: per-pair decay rather than global time-based decay
Two ways to apply the decay were compared before implementing.
- **Per-pair (chosen):** a pair's counts are decayed only when that pair is updated, so the time unit is
  "tries of that pair": half-life 13.5 tries (λ = 0.95) to 69 tries (λ = 0.99). This is the team plan's
  wording ("multiply old counts by a decay factor before each update"), adds no bookkeeping, and costs
  O(outcomes of the pair) per step.
- **Global, time-based (rejected):** every count fades with time, done lazily (store the last-update
  time of each pair, apply λ^(t − t_last) when it is read). Per step, λ = 0.95–0.99 gives a half-life of
  14–69 steps, shorter than one episode on our maps (the optimum alone is 18–36 moves), so the model would be forgotten every
  episode. Per episode, the half-life is 14–69 episodes, which is sensible. However, scaling a pair's
  counts and cost total together leaves P̂ and ĉ unchanged, so on a pair that is not revisited global
  decay changes only N(s,a), and its only effect is through the exploration function. A pair tried n
  times becomes "under-tried" again after ln(n/N_e)/(−ln λ) episodes, and for n = N_e that is a single
  episode. In a planning probe (plain ADP, map 2, N_e = 1, one run), 320 of 430 tried pairs had N = 1,
  so about three quarters of the model would become optimistic again after one episode without a visit.
  Because the optimism spreads through value iteration, the robot would keep returning to re-try old
  walls and would never settle on a route. This would help it rediscover a reopened shortcut (H4), but
  at the price of permanent exploration.
- **Consequence:** per-pair recency forgets only what the robot revisits. It should help when the
  current route is blocked (H3), but it does not make the robot revisit an area where a door has
  reopened (H4); door-memory ADP addresses that case. Under per-pair decay, counts only grow once tried, so it never restarts exploration.

## Scratch run: blocked route on map 2 (ONE run, one seed — not a result)
**Setup:** map 2, no slips, seed 0, N_e = 1, c⁺ = 0, replan every 5 steps. Phase 1: 30 episodes (A open,
B closed, optimum 18). Then door A is closed. Phase 2: 100 episodes (new optimum 36). All four versions
settled on 18 from Phase-1 episode 6, so decay did not slow down initial learning in this run.

| Version | First Phase-2 episode: cost (steps) | Cost stays at 36 from episode | Phase-2 excess cost over 100 × 36 | Final N((9,13), down) |
|---|---|---|---|---|
| Plain ADP | 906 (900) | 2 | 870 | 470 |
| Door-memory ADP | 646 (504), then 72 | 3 | 646 | n/a (different key) |
| Recency ADP, λ = 0.95 | 184 (178) | 2 | 148 | 19.8 |
| Recency ADP, λ = 0.99 | 434 (428) | 2 | 398 | 88.1 |

**What this run shows (explanation of one run, to be tested over 10 seeds):** measured in episodes,
every version recovers almost at once (episode 2 or 3), so "episodes until recovery" hides the
difference here. The cost of adapting is concentrated in the first Phase-2 episode. Plain ADP keeps
walking down to the closed door at (10,12): the pair "down at (9,13)" was tried about 30 times in Phase 1
and needed about 440 more tries in one episode before its counts made the detour look cheaper. With
per-pair decay the old tries fade, so fewer tries are needed: about 6 times less excess cost with
λ = 0.95 (148 vs 870), and about 2 times less with λ = 0.99 (398 vs 870; longer memory, half-life 69 tries). Door-memory ADP
starts Phase 2 with brand-new states after seeing A closed, so it has to explore them again (N = 0
everywhere), which also costs a long episode here. Hypothesis H3 as stated ("≥ 50% fewer episodes")
may therefore be the wrong measure on map 2; excess cost in the first Phase-2 episode (or steps until
recovery) separates the versions more clearly. This needs the 10-seed runs before it can be claimed.
