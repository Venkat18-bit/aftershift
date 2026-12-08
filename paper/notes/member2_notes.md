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

## Step 4: MCTS with UCT
**What:** `MCTSAgent(..., n_simulations=1000, epsilon=0.2, max_rollout_steps=100, c=10.0, seed=0)`, name
`mcts`, and `uct_score(mean_cost, n_action, n_parent, c)`. Pure Monte Carlo and MCTS now share a small base
class `_SearchAgent` (belief, settings, looking at doors, counters); only `act()` differs.

**Equation (UCT = UCB1 applied to trees; Kocsis and Szepesvari 2006; AIMA Ch. 5), COST VERSION:**
score(s, a) = -Q(s, a) + C * sqrt( ln N(s) / N(s, a) ), highest score selected.
Q(s, a) = average cost-to-goal of the simulations that took a in s; N(s) = simulations through s;
N(s, a) = of those, how many took a; C = exploration constant. Checked against the hand trace
(e.g. Q = 14, N(s, a) = 1, N(s) = 2, C = 10 gives -5.67).

**One simulation (AIMA's four steps):**
1. Select: from the root, while every action of a node has been tried, take the highest UCT score;
   sample where the move lands on the belief (slips included) and go to that child.
2. Expand: at an untried action, or an outcome cell not yet in the tree, add one node.
3. Simulate: a rollout from the new node's cell.
4. Backpropagate: for every (node, action) on the path, N(s, a) += 1 and add the cost from that node
   to the end (its step cost + everything after it) to the action's total.
A simulation that reaches the goal inside the tree stops there.

**Design decisions:**
- **Children per (action, landing cell):** with slips one action can end in several cells; each outcome
  is its own node, so the tree represents the stochastic moves correctly.
- **Final move = most visited root action** (ties: lower average cost, then ACTIONS order); visits are
  what UCT spent its budget on and are steadier than a mean of a few samples.
- **C = 10 by default:** route costs on our maps are 12-40, so the bonus can outweigh a few moves of
  extra cost (AIMA's sqrt(2) assumes utilities in [0, 1]). To be tuned on development seeds.
- **The tree is rebuilt for every move** in this step; reuse comes next.

**Something to explain (found by a test):** next to G with greedy playouts, Q(left) was 4.56 with 50
simulations, not the optimal 3, falling to 4.07 with 20,000. After the first step "left" is inside the
tree, where UCT also tries exploring moves, so Q averages exploratory samples too. Q approaches the
optimal value only as exploration fades (UCT's convergence result). Pure Monte Carlo gives exactly 3 here
because its later moves come from the greedy playout.

**Logged:** `log()` adds tree_nodes; `last_visits` holds the root's N(s, a) of the last decision (the
"per-move visit counts" of the logging plan), `last_estimates` the root Q(s, a).

**Development checks (one seed, no slips, 1,000 simulations; not results):** on the blocked-route scenarios
MCTS and pure Monte Carlo chose identical routes (map1: 12, then 28 and 18 after the change; map2: 18, then
60 and 36; map3: 22, then 32 and 32), at 5-10 ms per move. Expected with strong goal-directed playouts and
no randomness; differences should appear with slips, fewer simulations or more random playouts.

**Paper paragraph:** MCTS grows a search tree from the robot's cell before every move. Each simulation
selects moves inside the tree with UCT, which balances the average cost observed so far against an
exploration bonus for rarely tried moves, adds one node, continues with the goal-directed playout, and
updates the visit counts and costs along its path. Because the tree is stored per move outcome, slips are
represented. After the simulation budget is spent, the robot takes the most-visited move.

## Step 5: tree reuse
**What:** `MCTSAgent(..., reuse_tree=True)`. After the real move, the child for (action taken, cell the robot
really landed in) becomes the next root, keeping its visit counts and costs; the next decision adds
n_simulations on top. `log()` adds tree_reuses (decisions that started from a kept subtree).

**When the tree is thrown away instead:**
- the belief changed (a surprise): the statistics were computed on a map now known to be wrong;
- a new episode starts (reset);
- the real landing cell is not in the tree (for example a real slip that the tree never sampled);
- `reuse_tree=False` (rebuild every move), kept as a setting to measure the value of reuse (team plan).

**Why the kept statistics are valid:** they come from simulations that started in exactly the new root's
situation (same cell, same belief), so they are samples of the same quantities the next search estimates.

**Development check (map 1, no slips, 200 simulations per move, one episode; not a result):** both settings
took the optimal route (12). Root visits per move: 200 every move without reuse; with reuse 200, 327, 495, ...
2,068 at the last move, so later decisions rest on about ten times more simulations for the same new work.

**Paper paragraph:** Between moves, MCTS keeps the subtree under the outcome that actually happened, so its
statistics carry over to the next decision. The tree is discarded when an observation changes the agent's
belief, because its statistics were gathered on an outdated map, and at the start of every episode.

## Step 6: more simulations bring MCTS to the oracle
**What:** tests only (no new algorithm code). Excess cost = trip cost - oracle cost, where the oracle is the
fewest moves on the TRUE map (`experiments/oracle.py`, read-only). Setting: no slips and a correct belief,
so the oracle cost is exactly reachable and any excess is a search mistake. 10 agent seeds per setting.

**What the tests check:**
- Default settings (epsilon 0.2, C 10), all three maps: with 4 simulations per move the robot makes mistakes
  (excess > 0); with 128 it takes an optimal route on all 10 seeds of every map.
- Random playouts (epsilon 1, C 100), map 1: the playout knows nothing about the map, so all the skill comes
  from the tree. 32 simulations: mistakes; 512: optimal on all 10 seeds.
- Random playouts with C 10: stuck. 512 and 2,048 simulations give exactly the same, non-optimal trips.

**Why C 10 gets stuck with random playouts (found while writing this step):** a random playout usually hits
the 100-step cap, so a newly expanded branch costs about 100-115. The first path to G found inside the tree
costs about 25 (it had a detour). The exploration bonus C*sqrt(ln N / n) with C = 10 and n = 1 is at most
about 35 even after 200,000 simulations, far below the gap of about 80, so UCT never retries the other moves.
On map 1 (seed 0, 8,192 simulations per move) the whole trip built only 157 tree nodes from 212,992
simulations, and the robot followed the detour (excess 14). UCT's guarantee still holds in theory (ln N keeps
growing) but not in any practical budget. Lesson: C must be on the scale of the costs the simulations
return (Kocsis and Szepesvari state UCT for rewards in [0, 1]; our costs are not scaled). With our
goal-directed playout (epsilon 0.2) costs are 12-40 and C 10 works. Input for tuning in step 8.

**Development checks (no slips, 10 seeds; not results, mean excess):**

| Setting | few simulations | many simulations |
|---|---|---|
| epsilon 0.2, C 10, map1 / map2 / map3 | 2.2 / 9.8 / 10.4 at 4 | 0 / 0 / 0 at 128 |
| epsilon 1, C 100, map1 / map2 / map3 | 6.0 / 27.8 / 10.0 at 32 | 0 / 3.6 / 0.4 at 512 |

Pure Monte Carlo with random playouts also reached 0 excess at 512+ on all maps (4 seeds), so the maps do
not separate the two methods in this setting.

**Mutation check:** the new tests catch 5 of 5 planted bugs (least-visited move, no exploration term, step
costs not added, UCT sign flipped, playout value replaced by 0).

**Paper paragraph:** With a correct floor plan and no slips, MCTS's excess cost over the oracle falls to zero
as the simulation budget grows: with the goal-directed playout, 128 simulations per move were enough on all
three maps. Removing all map knowledge from the playout (random walks) still lets the tree alone find optimal
routes, but only when the exploration constant matches the size of the playout costs; with too small a
constant, UCT commits to the first path it finds and extra simulations do not help.
