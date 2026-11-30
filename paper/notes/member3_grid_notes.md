# Member 3 notes: simulator core (sim/grid.py, agents/base.py)

Taken over from Jimil Patel with the team's agreement; Jimil reviews.

## Step 1: Observation and Transition records (agents/base.py)
**What:** `ACTIONS = ("up", "down", "left", "right")` plus two frozen dataclasses.
`Observation(cell, adjacent_doors, at_goal)` is the robot's percept; `Transition(prev_cell, action,
new_cell, cost, blocked, slipped, observation, done)` is the full result of one move.

**Paper paragraph:** The environment gives each agent a percept in the sense of AIMA Ch. 2: the
agent sees its own grid cell, whether it is at the goal, and the open/closed status of only those
doors in its cell or one of its four neighbouring cells. It never sees distant doors or future
changes, which makes the task partially observable. After every action the simulator returns a
transition record with the previous and new cell, the chosen action, the cost paid, whether and why
the move was blocked (wall or closed door), whether the move slipped sideways, the new percept, and
whether the episode has ended. All agents receive exactly the same records, so the comparison
between algorithms is fair, and the logger stores the same fields for every agent.

**Design decisions:**
- Frozen dataclasses: an agent cannot edit what the simulator reported.
- `ACTIONS` is a tuple, not a set, so loops over actions (and tie-breaking) run in the same order on every machine.
- `action` is the action the agent chose, not the direction actually taken after a slip.
- `Observation` holds a dict, so it cannot be a dictionary key; agents build their own state key.

## Step 2: GridWorld (sim/grid.py)
**What:** `GridWorld(map_name, cost=1.0, penalty=1.0, slip_prob=0.0, max_steps=None, seed=0)` with
`reset()`, `step(action)`, `set_door()`, `door_states()` and read-only `map_data`, `start`, `goal`,
`steps`, `max_steps`.

**Transition model (what the paper's MDP description should say):** for a chosen action a,
P(intended direction) = 1 − p and P(each perpendicular direction) = p/2. If the resulting cell is a
wall or a closed door, the robot stays in place and pays c + penalty; otherwise it moves and pays c.
The episode ends at G or after T steps.

**Paper paragraph:** The simulator is a 2D grid world in which a closed door is an impassable cell
and an open door is ordinary floor. Each move costs c. With probability p the move slips to one of
the two perpendicular directions with equal probability, and the slipped move is executed normally,
so it too can be blocked. A move into a wall or a closed door fails: the robot stays put and pays
c plus a penalty. An episode ends when the robot reaches the goal or after T steps. Door states
persist across episodes and are changed only by the disruption schedule between episodes, so
the environment is non-stationary from the agents' point of view. All randomness comes from a single
seeded NumPy generator, so every run is exactly reproducible.

**Design decisions:**
- **penalty = 1.0** by default: a failed move costs 2c, clearly worse than moving but not dominating episode cost.
- **T = 4 · rows · cols** by default (900 on 15×15, 2500 on 25×25): far above the longest optimal route
  on our maps (36), room for early exploring learners, and scales with map size.
- **Canonical, independent `adjacent_doors`:** built in sorted door-id order (not file order) and as a
  fresh dict on every observation. So `(obs.cell, tuple(obs.adjacent_doors.items()))` is a canonical
  state key for ADP/Q-learning (the same percept always gives the same key), and an agent that edits
  the dict can never affect the simulator. `door_states()` uses the same sorted order and also returns a copy.
- **One uniform draw per step** for the slip test (plus one draw only when slipping), all from
  `numpy.random.default_rng(seed)`: same seed + same actions → identical transitions.
- Leaving the grid counts as a wall (our maps have a wall border, so this is only a safety net).
- Doors are not reset by `reset()`; only entering a closed door is blocked (a robot already on a
  door that closes can still step off).
- `step()` after `done` raises `RuntimeError`; unknown action raises `ValueError`; unknown door raises `KeyError`.
- `max_steps=None` always resolves to a finite number (4 · rows · cols); `max_steps < 1` raises `ValueError`.
- No extra constructor parameter for tests: the two-door test map is swapped in with pytest's
  `monkeypatch` on `sim.grid.load_map`, so the `GridWorld` signature stays exactly as agreed.

## Step 3: tests (tests/test_grid.py)
**What is checked (on map1_corridors unless noted):** the straight route (12 × right) reaches G in
12 steps at cost 12 with `done`; a move into a wall stays put and costs cost + penalty with
`blocked="wall"`; a closed door A blocks (`"door"`) and passes once reopened; doors are visible only
when adjacent (none at S, A from (7,6) and when standing on A, in its correct state); with
slip_prob = 1 every move goes to one of the two perpendicular directions and both occur; slip_prob = 0
is deterministic regardless of seed; slip_prob = 0.1 with the same seed reproduces identical
transitions and a different seed differs; the episode ends at `max_steps` (as a failure,
`at_goal=False`) and `step()` after that raises; `reset()` returns to S and keeps door states;
unknown door ids raise; observations are sorted by door id and are fresh dicts (two-door test map).

**Paper sentence:** The simulator is covered by unit tests that check route costs, blocked moves into
walls and closed doors, the adjacent-door observation rule, the slip model, the step limit, and exact
reproducibility under a fixed random seed.
