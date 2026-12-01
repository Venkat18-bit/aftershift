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
