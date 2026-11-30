# Member 3 notes: experiment infrastructure (schedules, oracle, logging, runner, metrics)

The experiment infrastructure was planned as Member 2's shared work; Member 3 built it so the core
experiments could start. Changes to `sim/` and `logging_utils/` were agreed with the team.

## Disruption schedules (sim/schedules.py)
A schedule describes one disruption scenario on one map: which doors change and when. The change
time is counted from the change itself (Phase-2 episode 0 is the first episode after it), so the same
saved scenario serves every agent, however long that agent's Phase 1 lasts. A schedule may also
override the map's starting doors for Phase 1. Every schedule is checked against its map before use:
each change must alter a door and must alter the best route cost, so no disruption is invisible.
Scenarios are saved as JSON in `experiments/configs/schedules/` and are identical for all methods.

| Test | Map 1 (corridors) | Map 2 (offices) | Map 3 (dead ends) |
|---|---|---|---|
| Blocked route (close A) | 12 → 18 | 18 → 36 | 22 → 32 |
| New shortcut | A closed in Phase 1, opened: 18 → 12 | open B: 18 → 6 | open B: 22 → 18 |
| Repeated changes (extension) | toggle A every 10, 25 or 50 episodes (200 Phase-2 episodes) | same | same |

**Seeds.** Evaluation seeds 0–9 produce the reported results; development seeds 100–109 are used
only for tuning, so tuning never sees an evaluation scenario. Each run seed is split with NumPy's
`SeedSequence` into three independent streams: the simulator (slips), the agent (e.g. MCTS rollouts),
and the change time.

**Seeded change time τ.** After Phase 1 has levelled off, each run adds a seeded number of extra
stable episodes, between 0 and 20, before the change. This is the team plan's unknown change time τ.
Within each seed set the numbers are all different: a seeded random permutation of 0–20 is drawn once
per set, and the i-th seed gets its i-th value (evaluation seeds 0–9: 14, 18, 19, 15, 0, 12, 8, 17, 9, 5;
development seeds: 15, 14, 13, 11, 8, 10, 7, 18, 12, 1). Independent draws were used at first, but they
repeated values (two pairs of evaluation seeds shared τ). At p = 0, equal τ means identical runs, so ten
seeds would have been only eight independent runs, and the confidence intervals would have been too
narrow. Distinct τ does not by itself guarantee distinct runs: an agent whose estimates no longer
change during stable episodes would behave the same after the change whatever τ was. The analysis
should therefore check for identical Phase-2 trajectories across seeds and report the number of
distinct runs. It matters most without slips: the
simulator, ADP and Q-learning are then deterministic, so without τ all ten seeds would produce
identical runs. With τ, each seed carries a different amount of old experience into Phase 2, which
varies exactly the effect the experiments measure (old counts mixing with new ones). Agent
tie-breaking is unchanged. τ is recorded in each run's settings file.

## Oracle reference (experiments/oracle.py, stand-in for the A* oracle)
**Definition:** oracle cost = c · (fewest moves from S to G on the current true map), and
h*(s) = c · (fewest moves from s to G) for every cell s, which satisfies the shortest-path Bellman equation
h*(s) = c + min over neighbours s′ of h*(s′) (tested on all maps).

The oracle is the best possible route on the true current map, including the door states no agent can
see. It is a benchmark with an information advantage, not a competitor; excess cost is measured
against it. Until Member 1's A* (`agents/astar.py`) is finished, a stand-in computes it with the map
checker's breadth-first search. Every move costs the same, so breadth-first search finds the same
optimal cost as A*. The stand-in has the same interface the A* will provide (`oracle_cost`,
`oracle_cost_to_go`), and the tests describe that interface, so the A* can be swapped in with one
import. An optimal route never bumps into a wall or a closed door, so the penalty never appears in the
oracle cost. With slips, no policy can guarantee the oracle cost: the oracle is then a lower bound, and
excess cost includes unavoidable slip cost. The cost-to-go from every cell is used by the
within-episode recovery metric.

## Run logging (logging_utils/run_logger.py)
Every run (one agent, map, scenario and seed) is stored in its own folder under `results/`, in the
formats the team plan requires:
- **Settings (JSON):** map, scenario, seed, change time τ, agent parameters, Git commit (with an
  uncommitted-changes flag), and Python/NumPy versions.
- **Steps (gzip-compressed CSV):** for every step, the position before and after, the chosen action,
  whether the move was blocked (wall or door), whether it slipped, the doors observed, cost, and
  computation time.
- **Episodes (CSV):** success, total cost, steps, blocked moves (wall and door), the true door states,
  the oracle cost and the excess cost.
- **Agent internals (compressed NumPy):** each agent's own log at the end of Phase 1, just before the
  change and at the end, plus its counters after every episode (e.g. value-iteration sweeps, Q updates).
- **Metrics (JSON).**

Every file reads back exactly with the standard library and NumPy. Floats are written in Python's
exact round-trip form; agent internals must be numeric, so no pickled objects are stored. For timing
runs, detailed logging is switched off: no per-step file and no internals file are written, so disk
writes do not distort the measured computation time.

## Design decisions (and why)
- **Logger only stores, runner decides.** The logger has no knowledge of agents or phases beyond
  column names, so every agent's runs produce the same files. The data the metrics need (step times,
  the Phase-2 trace) stays in the runner's memory even when detailed logging is off.
- **Compressed step file.** A full sweep would produce roughly 300 MB of plain CSV; gzip reduces it
  about tenfold and still opens with any standard tool. It is written with a fixed timestamp, so two
  identical runs give byte-identical files.
- **Change time relative to the change, not absolute.** Phase-1 length differs between agents (it
  stops when performance levels off), so an absolute episode number would put the change at
  different points of learning for different agents.
- **Map 1 shortcut through a Phase-1 override, not a map edit.** All of map 1's doors start open; the
  schedule closes A during Phase 1 and opens it at the change. The map file and its tests stay as they
  were, and every map gets both core tests.
- **Repeated changes listed explicitly.** The JSON lists every toggle instead of a rule, so the exact
  scenario can be read straight from the file.
- **Independent seed streams.** Switching slips on does not change τ, and an agent's own randomness
  does not change the simulator's, so results with and without slips use the same change times.
