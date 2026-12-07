# Member 2 notes: MCTS and pure Monte Carlo (agents/mcts.py)

## Step 1: BeliefMap, the simulation model
**What:** `BeliefMap(map_data, initial_doors, slip_prob, cost, penalty)` with `update(adjacent_doors)`,
`legal_actions(cell)`, `next_cell(cell, direction)`, `sample_move(cell, action, rng)` and `doors()`.

**Equation (transition model, AIMA Ch. 17):** s = cell, a = chosen action, p = slip probability.
P(intended direction | s, a) = 1 - p; P(each perpendicular direction | s, a) = p/2.
Blocked by a wall or a door believed closed: s' = s and the cost is c + penalty. Otherwise the cost is c.

**Paper paragraph:** MCTS plans on an internal model of the building. The model is given the layout,
the door states before the change, the slip probability and the move costs. It does not give MCTS the
full transition table; it is a generative model from which a next cell and a cost are sampled, which
is all that Monte Carlo search requires. The believed state of a door is corrected only when the robot
observes that door from its own or a neighbouring cell. A distant door that has changed therefore
stays wrong in the model until the robot sees it, and the search plans with outdated information.

**Design decisions:**
- **initial_doors is explicit and the map file's `initially_open` values are ignored.** They differ for
  map1 new shortcut: the file says door A is open, but the schedule closes it in Phase 1. Starting from
  the file would make the agent believe in a shortcut that does not exist yet.
- **The agent never uses the simulator.** It has its own copy of the move rules, so it cannot read the
  real doors. A test compares the two for every cell and action on all three maps.
- **Precomputed moves:** every move is worked out once per belief, so a simulated move is a dictionary
  lookup. The tables are rebuilt only when a believed door changes.
- **Legal actions are judged by the intended target.** A slip can still bump into a wall.

## Step 2: map distance and rollout (the playout)
**What:** `BeliefMap.distance(cell)` and `rollout(belief, cell, rng, epsilon, max_steps)`.

**Map distance:** fewest moves from a cell to G on the believed map, by breadth-first search from G
(every move costs the same, and moves are symmetric). Recomputed only when a believed door changes.
A cell cut off from G gets the number of floor cells, longer than any real route, so scores stay finite.

**Rollout policy (AIMA Ch. 5 playout policy):** with probability epsilon a random legal action,
otherwise the legal action whose intended cell has the smallest map distance (ties at random).
Each move is sampled from the belief, so slips and bumps happen as the agent expects.

**Evaluation of a cut-off rollout:** estimate = cost paid so far + distance(last cell) x c.
AIMA Ch. 5 suggests an evaluation function instead of always playing to the end. The distance ignores
slips, so the estimate is optimistic when p > 0.

**Design decision: map distance, not straight-line (Manhattan) distance** (owner's choice, Dec 4).
Measured on our maps (300 rollouts from S per scenario, epsilon 0.2, cap 200): with Manhattan distance
rollouts reached G in 0% of rollouts on 8 of 12 scenario/phase combinations (51% on one more), because they push into
walls. With map distance they reached G in 100% on all 12. The map distance uses only the agent's
own belief, never the real doors. Consequence for the analysis: the rollouts are strong, so pure Monte
Carlo is a strong baseline and the gap between MCTS and pure Monte Carlo may be small without slips.

**Measured speed (development check, not a result):** about 9-17 microseconds per rollout from S
(epsilon 0.2). (A first measurement of 80-100 microseconds was wrong: the timing script reloaded the
map file inside every rollout.)

**Paper paragraph:** Each simulation ends with a playout on the agent's internal map. Random playouts
almost never reach the goal on a 15x15 grid, so the playout policy is goal-directed: with probability
epsilon it takes a random legal move, otherwise the move that most reduces the shortest-path distance
to the goal on the agent's believed map. Playouts are capped at a fixed number of moves; an unfinished
playout is scored by its cost so far plus the believed shortest-path distance that remains.

## Step 3: pure Monte Carlo agent (the base comparison)
**What:** `PureMonteCarloAgent(map_data, initial_doors, slip_prob, cost, penalty, n_simulations=1000,
epsilon=0.2, max_rollout_steps=100, seed=0)`, name `pure_mc`, on the shared Agent interface.

**Algorithm (AIMA Ch. 5, pure Monte Carlo search):** before every real move from cell s:
1. correct the belief with the doors visible now (also done in reset and observe, so a door seen on the
   last step of an episode is not missed);
2. share N = n_simulations evenly among the legal actions (round robin); one simulation of action a is
   one sampled move s -> s' on the belief plus a rollout from s':  sample cost = c(s, a, s') + rollout(s');
3. take the action with the lowest average sample cost (COST VERSION of "highest average utility").

**Why it is the base comparison:** the average for action a estimates "take a, then follow the rollout
policy", not "take a, then act well". No later move is ever planned; MCTS adds a tree for that. Both get
the same N per move.

**Logged:** `log()` gives simulations, decisions and belief_changes (surprises) for the run.
`last_estimates` holds the last decision's average cost per action (for tests and the dashboard).

**Checks (development, map 1, no slips, 200 simulations):** a real episode costs 12 (optimal); after
door A closes, the first episode costs 28 (5 out, 5 back, 18 around; the oracle needs 18) with one
belief change, and the next episode costs 18. With 1,000 simulations per move, one episode on maps 1-3
took 0.1-0.2 s (5-9 ms per move).

**Paper paragraph:** The base comparison for MCTS is pure Monte Carlo search. Before each move it runs
the same number of simulations as MCTS, shared evenly among the legal moves; each simulation takes the
move on the agent's internal map and continues with the goal-directed playout. The move with the lowest
average cost is executed. Because every later move comes from the playout policy, the estimate is the
value of the playout policy after the move, not of the best continuation.
