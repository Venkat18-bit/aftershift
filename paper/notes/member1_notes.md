# Member 1 notes: A*, A* replanning, LRTA*, LSS-LRTA* (agents/astar.py, agents/lrta.py)

All numbers below come from logged runs or from the tests in `tests/test_astar.py`,
`tests/test_astar_agent.py`, `tests/test_lrta.py` and `tests/test_lss_lrta.py`. Unless stated otherwise:
seed 0, no slips (p = 0), Phase 1 of 60 episodes, door changes as in the saved scenario files. These
are development checks on single seeds. The reported results are the 10-seed `core_eval` runs.

## A* and the oracle
**Equation (AIMA Ch. 3; Hart, Nilsson and Raphael 1968):** expand the frontier node with the lowest
f(n) = g(n) + h(n), with h(n) = c·(|Δrow| + |Δcol|) (Manhattan distance to G times the move cost).

The oracle reference, the best route cost on the current true map, is computed with A* search
(Hart, Nilsson and Raphael 1968; Russell & Norvig 2021, Ch. 3). On a four-connected grid where every
move costs c, the Manhattan heuristic is admissible, since no route needs fewer moves, and consistent,
since one move changes it by exactly c. A* therefore returns optimal costs. We use graph search with
a table of the best path cost found so far. A node is tested for the goal when it is removed from the
frontier, and frontier ties are broken in insertion order, so every search is reproducible. The
cost-to-go table from every cell, which the metrics need, comes from one backward uniform-cost search
from G (A* with h = 0). Moves are reversible, so one search gives the distance of every cell. The
oracle knows the true door states, so it is a benchmark with an information advantage, not a
competitor.

**Evidence.** From every free cell, under all 2^doors door combinations on all three maps, A* cost
equals breadth-first search, and the backward search equals per-cell A*. The heuristic never expands
more cells than h = 0. From start to goal with all doors open, A* expanded 12 vs 54 cells (map 1),
6 vs 21 (map 2) and 41 vs 48 (map 3). The dead ends on map 3 make Manhattan distance a poor guide.

## What the agents know (DoorBelief)
The runner gives each agent the map's fixed layout (walls, start, goal, door cells, and the map
file's starting door states), never the live door states (`experiments/registry.py`). An agent
believes each door is as it last saw it, or as the map file says if it has never seen it. Doors are
visible only from the robot's cell and its four neighbours (team plan, observation rule). LRTA* only
looks one step ahead, so for it the belief is always correct. A* replanning and LSS-LRTA* plan further
and can act on a stale belief.

## A* replanning (base comparison)
A* replanning plans a full route to G with A* on its current belief, follows it, and replans from
scratch when an episode starts, when an observation changes its belief about a door, or when a slip
moves it off the route. It learns nothing except door states, so all planning effort is repeated.

**Evidence.** With a correct belief, every episode costs exactly the oracle cost on all maps. After
the blocked-route change it pays extra only in the first episode (map 1: +10, map 2: +24, map 3: +0),
never walks into the closed door, and is optimal from the next episode on. In the new-shortcut test
it never finds the opened door: the excess stays constant (map 1: +6, map 2: +12, map 3: +4) because
its route never passes next to the door. Planning on a stale map cannot find improvements without
exploring.

## LRTA*
**Equation (AIMA Ch. 4, LRTA*-AGENT; Korf 1990):** before each move, H(s) ← min_a [c + H(s′)], then
move to the minimising neighbour s′. Here H(s′) is the stored estimate, or the initial estimate h0(s′)
if s′ has never been updated.

LRTA* keeps a table H of estimated costs to the goal and updates the current cell from its
neighbours before every move (Korf 1990; Russell & Norvig 2021, Ch. 4). If all neighbours look farther
than H(s) claimed, H(s) is raised, so the robot is not drawn back into dead ends. Over repeated trips
the estimates on the route become exact. With admissible initial estimates, repeated trials converge
to optimal routes (Korf 1990). We compare two initial estimates: the grid distance h0(s) = c × Manhattan
distance, and zero. H is kept across episodes, so Phase 2 starts with the Phase-1 estimates. Ties go
to the first action in up, down, left, right order.

**Evidence.** On a 5 × 5 test map and on all three maps, repeated trips converge to the oracle cost
with both initial estimates. On an unchanged map, H never exceeds the true cost-to-go and never
decreases. The grid-distance start learns more cheaply. Phase-1 excess cost over 60 episodes, grid
distance vs zero: map 1 0 vs 424, map 2 468 vs 884, map 3 210 vs 588. After a blocked route it
recovers on all maps. A newly opened shortcut is never used (constant excess in every Phase-2 episode).

**Pitfall: reopened shortcut (team plan).** Scenario: door A closes at Phase-2 episode 0 and reopens
at episode 20. While A is closed, LRTA* raises the estimates of the cells that led to A and learns a
detour. When A reopens, those raised estimates are now too high: some learned H values exceed the
true cost-to-go. The update could lower them only if the robot stood on those cells again, which it
does not, because they look bad. On map 1 and map 2 the robot never returns to A and keeps an excess
of +6 and +18 for all 40 episodes after the reopening. On map 3 it returns at once. The effect depends
on whether the detour still passes next to the door. Summary: LRTA*'s estimates recover from bad news
(a closed door) but not from good news (a reopened door).

## LSS-LRTA*
**Equations (Koenig and Sun 2009):**
(1) bounded A* from the robot's cell with f(n) = g(n) + H(n), stopping after k expansions or when G is
next; the expanded cells form the local search space (LSS);
(2) Dijkstra-style backup: for every n in the LSS,
H(n) ← min over frontier cells m of [cheapest cost from n to m through the LSS + H(m)];
(3) move along the A* path to the frontier cell with the lowest f, stopping early if the action costs
change.

LSS-LRTA* (Koenig and Sun 2009) extends LRTA* with a k-cell lookahead. A bounded A* search, using the
agent's own learned H as its heuristic, decides where to go next. A Dijkstra-style backup then
updates H for every cell in the searched area at once. The backup sets each cell to infinity and
propagates c + H(neighbour) inwards from the frontier in increasing order. The robot then follows the
found path. It searches again when it reaches the end of the path, when an observation changes its
belief about a door (for example a closed door appears next to the path), or when a move does not go
as planned (a slip or a bump). With k = 1, the LSS is the robot's cell, the backup is the LRTA* update,
and the move goes to the best neighbour with the same tie rule.

**Evidence.**
- **k = 1 equals LRTA\*.** Over 30 episodes, every action, every H value and the number of updates
  are identical, on all three maps, with both initial estimates, at p = 0 and p = 0.2.
- **Larger k learns faster (team plan H1).** Phase-1 excess cost does not increase with k on any map
  or initial estimate. For k = 1, 10, 30, 100: map 1 (zero start) 424, 64, 20, 0; map 2 (grid
  distance) 468, 4, 0, 0; map 2 (zero) 884, 140, 40, 0; map 3 (zero) 588, 74, 30, 0. Episodes to
  recover after map 2's blocked route (grid distance): 11, 5, 3, 1.
- **Other checks.** H stays admissible and never decreases on unchanged maps (k = 10, 30, 100). After
  a blocked route it recovers without bumping the door. With k = 100 on map 2, the robot abandons a
  path through A once it sees A closed (early stop).
- **The pitfall remains even with k = 100.** In the close-then-reopen scenario the robot stays on its
  detour on map 1 (+6) and map 2 (+18), and recovers on map 3, as with LRTA*. The cause differs. The
  lookahead searches the believed map, A was last seen closed, so every search plans around it and the
  robot never passes next to A to see it reopen. A larger lookahead cannot correct a stale belief;
  only exploring can. A* replanning has the same limitation in the new-shortcut test.

## Experiment configuration and run time
Registered as `astar_replan`, `lrta` (parameter `h0`) and `lss_lrta` (parameters `lookahead`, `h0`) in
`experiments/registry.py`. `core_eval` and `core_dev` include `astar_replan`, `lrta_manhattan`,
`lrta_zero`, and `lss_lrta_k10`, `lss_lrta_k30` and `lss_lrta_k100` (all with the grid-distance
start). k = 1 is left out because it is identical to `lrta_manhattan`. The agents are deterministic and
have no tuned parameters.

Run time, measured 2026-11-30 on Jimil's Windows laptop (8 logical cores):
- `smoke.json` with these agents added: 10 runs in 21 s with `--workers 2`. Plain ADP takes about 20 s
  of that; each of our runs takes about 3 s, mostly process start-up and logging.
- Full `core_eval` for one of our agents (60 runs): 2–3 s with detailed logging (`--workers 4`), and
  3–5 s with `--timing` (`--workers 1`). All six agents together: about 31 MB of logs.
- Decision latency, from the logged timing runs (`results/core_eval_timing`; act + observe per Phase-2
  move; mean over the 60 runs of the per-run mean / 95th percentile, and the median over the 60 runs of
  the per-run median, the statistic Member 2 reports for MCTS):

  | Agent | mean / p95 | median |
  |---|---|---|
  | A* replanning | 6.3 / 40.9 µs | 1.1 µs |
  | LRTA* (grid distance) | 4.7 / 6.3 µs | 4.2 µs |
  | LRTA* (zero) | 4.0 / 5.3 µs | 3.6 µs |
  | LSS-LRTA* k = 10 | 11.1 / 83.0 µs | 1.1 µs |
  | LSS-LRTA* k = 30 | 12.2 / 106.4 µs | 1.1 µs |
  | LSS-LRTA* k = 100 | 11.1 / 100.9 µs | 1.0 µs |

  The longest single step in all 360 runs is 1.4 ms (LSS-LRTA* k = 30; per label 0.4–1.4 ms), so no
  step comes near the earlier remark of pauses "up to about 37 ms". A* replanning and LSS-LRTA* plan
  only on some steps and follow their path on the others. So their median step is about 1 µs (just
  following the path) while their mean and 95th percentile are much higher (the planning steps).
  LRTA* does the same small update on every step, so its mean, median and 95th percentile are close.

  *(Edited by Vaenkatakrishnan Srinivasan, 2026-12-09. The earlier latency figures (A* replanning 3.1 / 19.7 µs;
  LRTA* 2.3 / 2.9 and 2.0 / 2.6 µs; LSS-LRTA* 5.9 / 41.0, 5.7 / 52.4, 5.8 / 49.0 µs; maxima up to about 37 ms)
  had no logged runs behind them. They are replaced by the core_eval_timing runs of 2026-12-09: 360 runs from
  the clean commit c9f16e4 (code unchanged since the Phase-1 door fix, 4ec4370), `--timing --workers 4`, on
  Vaenkatakrishnan's Windows 11 machine, the one that timed every other agent. All 360 runs are ok and levelled
  off in Phase 1, with Phase-2 success 1.0, and the timing-vs-detailed check gives 0 differences. The run times
  above are Jimil's own measurements and are unchanged.)*
