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

## Experiment runner: two phases (experiments/runner.py, experiments/registry.py)
Every agent runs through the same protocol on the same saved scenario:
1. **Phase 1, stable building:** a fixed 200 episodes for every agent.
2. **Pre-change:** the seeded extra stable episodes (0–20).
3. **The change**, at episode τ = 200 + extra.
4. **Phase 2:** a fixed number of episodes (100 for single changes, 200 for repeated changes).

All measurements are taken in Phase 2. Doors change only between episodes. The agent is created once
and keeps everything it has learned across the phases. Agents are created by name from a registry, so
any agent written to the shared interface is added with one line. Per-step computation time is
measured by the runner as the time spent in the agent's decision plus the time spent processing the
result. That counts planning wherever an agent does it (MCTS while choosing, ADP after the move,
during value iteration) and excludes the simulator and logging.

**Levelled-off rule (used as a measurement).** With window W = 10, an agent counts as levelled off
after n ≥ 2W Phase-1 episodes when (1) all of the last W episodes reached the goal, (2) the mean cost of
the last W is within 5% of the mean of the W before, and (3) the coefficient of variation of the last W
costs (std/mean) is at most 0.25. The rule never uses the oracle, so it treats all agents alike and
also works with slips. Because an agent can look flat for a while and then explore again, the
measurement looks back over the whole of Phase 1. It records the first episode at which the rule
held, the episode from which it held until the end of Phase 1 (the "levelled-off" point; its
environment steps are the Phase-1 learning cost), and whether it held at the end of Phase 1
(`phase1_converged`). A run with `phase1_converged = false` is flagged: that agent had not levelled
off before the change.

### What map-based agents are told before the run (RunEnv; integration fix, 2026-12-08)
*(Added by Vaenkatakrishnan Srinivasan, who is finishing the integration because the teammates are
unavailable. This changes shared code (`experiments/registry.py`, `experiments/runner.py`) and Member 1's
`agents/astar.py` and `agents/lrta.py`.)*

**Problem (integration review).** The map-based agents started from the map **file's** door states. These are
not always the Phase-1 doors: in map 1's new-shortcut scenario the schedule closes door A for Phase 1 while
the file says A is open. Each of A* replanning, LRTA*, LSS-LRTA*, MCTS and pure MC therefore believed A open
at the start, corrected the belief once on the first Phase-1 trip, and the planners paid 10 extra on that trip
(5 moves to A, 5 back). MCTS and pure MC also took slip probability, move cost and penalty from their own
parameters (default 0 / 1 / 1), separately from the simulator's settings.

**Fix.** The runner now builds
`RunEnv(phase1_doors = schedule.door_states(map_data, None), slip_prob, cost, penalty)` from the schedule and
the experiment config, and the registry passes it to every factory: `factory(seed, map_data, run_env, **params)`.
- `phase1_doors` are the doors **before** the change, the "initial map" of the team plan ("Who knows what"). The
  RunEnv never holds a later change, so no agent learns anything about the disruption.
- MCTS and pure MC build their BeliefMap from all four fields.
- A* replanning, LRTA* and LSS-LRTA* start `DoorBelief` from `phase1_doors` and plan with the run's `cost`. Their
  planning model is deterministic, so they do not use `slip_prob` or `penalty`.
- ADP and Q-learning learn without a map and ignore the RunEnv.
- `slip_prob`, `cost` and `penalty` are no longer accepted as agent parameters (ValueError), so an agent's
  model can no longer disagree with the simulator it runs in.
- No settings.json field changed: `doors_phase1` and `env` were already logged.

**Effect.** Only map 1 new shortcut changes, and only for the map-based agents: they no longer make a Phase-1
belief correction, and the planners' first Phase-1 trip is optimal. LRTA*'s Phase-1 costs are unchanged
(it reads only the doors next to it). Every other scenario is unchanged because there the Phase-1 doors equal
the file's doors and 0 / 1 / 1 equals the core runs' settings.

**Tests** (`tests/test_runner.py`, `tests/test_mcts.py`):
- On map 1 new shortcut all five map agents start with A closed, make 0 Phase-1 belief corrections (1 with
  the file's doors), and the four planners have Phase-1 excess 0, 0, 0.
- The factory receives exactly `schedule.door_states(map, None)`, which differs from the after-change doors,
  and the run's slip_prob, cost and penalty.
- The move-model keys are rejected as agent params, and the ADP and Q-learning factories ignore the RunEnv.

**Identity checks** (seed 0, all 6 core scenarios, rerun into a scratch folder and compared with `results/core_eval`;
only measured times and git/oracle-label metadata ignored):
- My 4 agents: 24 runs, **0 differences** (7,536 episode rows, 191,840 step rows, all agent-log arrays).
- MCTS and pure MC: 12 runs. The 10 runs outside map 1 new shortcut have **0 differences**, so the saved runs
  (made from uncommitted code at commit a186a8d, on macOS) reproduce exactly from the committed code on Windows.
  On map 1 new shortcut all 90 differences come from Phase-1 episode 0 (cost 18 instead of 28, 0 belief
  corrections instead of 1) and what follows from it: Phase-1 totals, the levelled-off episode (20 instead of 21)
  and MCTS's tree sizes. Every Phase-2 episode cost and success is identical.

**Paper sentence.** Agents that plan on a map are given the building as it is during Phase 1 (layout and door
states) and the simulator's move model, and nothing about later changes; afterwards they learn door states
only by observing adjacent doors.

## Metrics (experiments/metrics.py)
All metrics are computed after the change. With repeated changes, each change starts a segment that
lasts until the next change; a recovery that has not happened within its segment is reported as not
recovered (censored). Thresholds θ = 5%, 10% (main) and 20%. An episode is **θ-good** if it reaches the
goal with cost ≤ (1 + θ) · oracle cost.

- **Recovery in episodes (b):** the smallest k ≥ 0 such that episodes k, …, k+4 after the change are
  all θ-good (5 consecutive). k = 0 means performance was never lost.
- **Recovery in steps (a):** the number of environment steps from the change until the agent starts
  the final near-optimal stretch that leads straight into the sustained recovery of (b). A step t of
  an episode that reaches the goal is near-optimal if the cost paid from t to the goal is
  ≤ (1 + θ) · h*(s_t), where h* is the oracle's cost-to-go. The stretch is looked for in the last bad
  episode before recovery (episode k − 1; episode 0 if k = 0). If that episode failed, recovery starts
  with episode k. If (b) never recovers, (a) is undefined.
- **Excess cost** (sum and mean over episodes of cost − oracle cost), **success rate**, **blocked-move
  attempts** (walls and doors separately), and the **first episode after the change** (cost, steps,
  excess, success). In the scratch runs most of the adaptation cost fell in that one episode.
- **Latency:** mean, median, 95th percentile and maximum of per-step computation time after the
  change.
- **Learning and planning cost:** environment steps and wall-clock time per phase; for every counter
  in the agent's own log (value-iteration sweeps, Q updates, and later LRTA* updates or MCTS
  simulations), its value at the end of Phase 1 and its increase after the change. No agent-specific
  code is needed. Phase 1's total and excess cost, and the levelled-off measurement, are also
  reported.

## Running experiments and reproducibility (experiments/runner.py, experiments/configs/)
An experiment is described by one configuration file: the scenarios, the agents with their parameters,
the seed set and the phase lengths. One command runs every combination and can run them in parallel:
`python -m experiments.runner --config experiments/configs/core_eval.json --workers 4`.

| Config | Purpose | Agents | Scenarios | Seeds | Runs |
|---|---|---|---|---|---|
| core_eval | reported core results | plain, door-memory and recency-weighted ADP (λ = 0.95); Q-learning | 3 maps × 2 tests | eval 0–9 | 240 |
| core_dev | tuning only | as core_eval, plus recency-weighted ADP with λ = 0.99 | same | dev 100–109 | 300 |
| repeated_eval | extension | as core_eval | 3 maps × 3 periods | eval 0–9 | 360 |
| tune_dev | tuning sweep (see "Tuning") | ADP versions with N_e = 1, 3, 5 (plus recency λ = 0.99 at N_e = 1); Q-learning with α = 0.2, 0.5, 1.0 | 3 maps × 2 tests | dev 103, 107, 109 | 234 |
| smoke | pipeline check | plain ADP, Q-learning | 2 | 1 | 4 |

LRTA*, LSS-LRTA*, A* replanning, MCTS and pure Monte Carlo are added to these files by their owners.
The agent parameters in `core_eval` were tuned on development seeds (see "Tuning"): N_e = 1 for all
ADP versions, λ = 0.95 for recency-weighted ADP, and α = 1.0 (N_e = 1) for Q-learning.

**Reproducibility, tested:** the same configuration and seed give identical step and episode logs
(apart from the measured computation times) when run twice, when run sequentially or in parallel, and
when run in two separate Python processes with different string-hash seeds. That covers both with and
without slips. Different seeds give different runs. Each experiment folder keeps a copy of the
configuration used, and a table with one row per run (and one per run and change) for the analysis.

## Run time (measured, 2026-11-30)
- **One evaluation seed** of the core experiments (4 agents × 3 maps × 2 tests = 24 runs, 4 parallel
  workers, detailed logging): 8 min 44 s, 5.8 MB of logs. That gives about 1.5 hours and 60 MB for all
  10 seeds.
- **Where the time goes:** the ADP versions. The longest single run (plain ADP, blocked route on
  map 2) took about 520 s under parallel load, mostly in its long first episode after the change.
  Q-learning needs about 1 s per run.
- **Logging cost:** detailed logging adds about 15% wall time (25.2 s against 22.0 s for one run).
  Latency figures for the paper should come from timing runs.
- **Results and storage:** results are stored in the repository (`results/`), with a README that
  describes every file and how to rerun any run.

## Tuning (development seeds only), rule fixed before any tuning run
Written on 2026-11-30, before any tuning run was made. The team plan (section 5) asks for the same
tuning budget for every method and tuning on development scenarios only. Evaluation seeds are never run
or read for tuning.

**Grid** (3 values per method):

| Method | Tuned parameter | Values | Fixed |
|---|---|---|---|
| ADP, plain | N_e | 1, 3, 5 | |
| ADP, door-memory | N_e | 1, 3, 5 | |
| ADP, recency-weighted | N_e | 1, 3, 5 | λ = 0.95 |
| ADP, recency-weighted (second stage) | λ | 0.95, 0.99 | N_e = the value chosen above |
| Q-learning, plain | α | 0.2, 0.5, 1.0 | N_e = 1 |

**Deviation from "same tuning budget":** recency-weighted ADP gets 4 configurations (three N_e values,
then λ = 0.99 at the chosen N_e) while every other method gets 3. The decay is the parameter that defines
this method, so comparing the two ends of the plan's range (0.95–0.99) was judged worth one extra
configuration. The constraint N_e < 1/(1−λ) holds for every combination (the bound is 20 at λ = 0.95).

**Runs:** all 6 core scenarios (3 maps × blocked route / new shortcut), p = 0, the same phase settings as
`core_dev` (200 Phase-1 episodes + seeded 0–20, 100 Phase-2 episodes). Three development seeds, chosen
by a rule fixed before any run: **103, 107 and 109** (τ_extra = 11, 18 and 1), which are the middle,
highest and lowest change times in the development set. At p = 0 the runs differ only through τ, which
sets how much old experience an agent carries into Phase 2, so the seeds should span it. Seeds 100–102
(τ_extra = 15, 14, 13) would have given three nearly identical runs. Config:
`experiments/configs/tune_dev.json` (explicit seed list, so `settings.json` records `seed_set = custom`;
the selection script checks every seed against `DEV_SEEDS` and stops on any other seed).
Each tuned value has 6 × 3 = 18 runs.

**Selection rule** (`analysis/select_tuning.py`), applied separately to each method:
1. **Reject** a value if any of its 18 runs has `phase1_converged = false`, failed, or is missing. An
   agent that had not levelled off before the change does not give a valid recovery measurement.
2. Among the values left, **choose the lowest mean relative Phase-2 excess**. For each run:
   rel = Phase-2 total excess cost / (oracle cost after the change × number of Phase-2 episodes),
   then rel is averaged over the 18 runs. The oracle cost after the change is the first Phase-2
   episode's cost minus its excess cost. This is exact, since excess = cost − oracle, and it is constant
   over Phase 2 because the core tests have one door change.
3. **Ties go to the smaller value** (means equal to within 1e-9).
4. If every value is rejected, nothing is chosen: the placeholder stays and the case goes to the team.
   A group in which some value has no runs at all is skipped as "not run yet" rather than choosing
   among the rest, so a stage that has not been run (e.g. λ = 0.99 before stage 2) can never shrink
   the grid. Runs that are only partly missing are covered by step 1 (the value is rejected).
5. **Two stages for recency:** N_e is chosen first at λ = 0.95. Then λ = 0.95 and λ = 0.99 are compared
   at that N_e with the same rule, so a tie keeps 0.95.

Reported next to each value, for reference only: the std of relative excess, the mean raw Phase-2
excess cost, the mean Phase-1 total cost, and how many runs converged (k/18).

**Why relative excess:** oracle costs after the change range from 6 to 36 across the scenarios (see the
schedule table), so a mean of raw excess would mostly be decided by map 2. Dividing by the oracle cost
makes each scenario count equally.

**Expected run time (estimate, not yet measured):** about 29 s of wall time per ADP run at 4 workers,
from the core-seed measurement above, and about 1 s per Q-learning run. That gives about 78 min for
stage 1 (162 ADP runs) plus about 9 min for stage 2 (18 runs), roughly 1.45 h in total at N_e = 1 rates.
Larger N_e explores more in Phase 1 and may take longer. One seed is therefore run first and timed, and
the full sweep continues only if the projected total stays near 1.5 h.

**Measured run time** (`--workers 4`, detailed logging, 2026-11-30):

| Part | Runs | Wall time |
|---|---|---|
| Stage 1, seed 109 (timed first) | 72 | 1027 s (17 min) |
| Stage 1, seed 103 | 72 | 1322 s (22 min) |
| Stage 1, seed 107 | 72 | 1160 s (19 min) |
| Stage 2, `adp_recency_0.99_ne1` | 18 | 247 s (4 min) |
| **Total** | **234** | **3756 s (63 min)** |

All 234 runs completed, with no failures, and take about 55 MB on disk. The estimate above was too
pessimistic: an ADP run took about 17 s of sweep wall time on average, not 29 s, because the earlier
measurement had another job running beside it. Larger N_e cost little extra time. The slowest single
runs were plain ADP on map 2's blocked route (about 290–310 s).

### Tuning results
Output of `python -m analysis.select_tuning --experiment tune_dev`, after both stages. Each value has
18 runs (6 scenarios × 3 development seeds). "rel. excess" = Phase-2 excess / (oracle cost after the
change × 100 episodes).

**ADP plain: N_e**

| N_e | runs | converged | mean rel. excess | std rel. excess | mean raw Phase-2 excess | mean Phase-1 cost | decision |
|---|---|---|---|---|---|---|---|
| 1 | 18/18 | 18/18 | 0.9070 | 0.6033 | 1667.2 | 4196 | **chosen** |
| 3 | 18/18 | 18/18 | 0.9240 | 0.6020 | 1706.1 | 5094 | |
| 5 | 18/18 | 18/18 | 0.9666 | 0.6205 | 1843.7 | 5778 | |

**ADP door-memory: N_e**

| N_e | runs | converged | mean rel. excess | std rel. excess | mean raw Phase-2 excess | mean Phase-1 cost | decision |
|---|---|---|---|---|---|---|---|
| 1 | 18/18 | 18/18 | 0.5518 | 0.6766 | 632.4 | 4766 | **chosen** |
| 3 | 18/18 | 18/18 | 0.7223 | 0.6094 | 1084.2 | 6702 | |
| 5 | 18/18 | 18/18 | 0.8908 | 0.5994 | 1530.4 | 8710 | |

**ADP recency-weighted, stage 1: N_e (λ = 0.95)**

| N_e | runs | converged | mean rel. excess | std rel. excess | mean raw Phase-2 excess | mean Phase-1 cost | decision |
|---|---|---|---|---|---|---|---|
| 1 | 18/18 | 18/18 | 0.4756 | 0.7213 | 425.7 | 4196 | **chosen** |
| 3 | 18/18 | 18/18 | 0.5095 | 0.7011 | 519.4 | 5448 | |
| 5 | 18/18 | 18/18 | 0.5521 | 0.6801 | 655.9 | 6144 | |

**ADP recency-weighted, stage 2: λ (N_e = 1)**

| λ | runs | converged | mean rel. excess | std rel. excess | mean raw Phase-2 excess | mean Phase-1 cost | decision |
|---|---|---|---|---|---|---|---|
| 0.95 | 18/18 | 18/18 | 0.4756 | 0.7213 | 425.7 | 4196 | **chosen** |
| 0.99 | 18/18 | 18/18 | 0.5370 | 0.6851 | 592.0 | 4196 | |

**Q-learning plain: α (N_e = 1)**

| α | runs | converged | mean rel. excess | std rel. excess | mean raw Phase-2 excess | mean Phase-1 cost | decision |
|---|---|---|---|---|---|---|---|
| 0.2 | 18/18 | 15/18 | 1.9720 | 1.4724 | 5029.3 | 19837 | rejected: 3 not converged |
| 0.5 | 18/18 | 18/18 | 1.0970 | 0.7121 | 2395.6 | 10545 | |
| 1.0 | 18/18 | 18/18 | 0.7748 | 0.6162 | 1389.0 | 7233 | **chosen** |

**Choices (now in `core_eval.json`):**

| Method | Chosen | Before tuning (placeholder) |
|---|---|---|
| ADP plain | N_e = 1 | N_e = 1 |
| ADP door-memory | N_e = 1 | N_e = 1 |
| ADP recency-weighted | N_e = 1, λ = 0.95 | N_e = 1, λ = 0.95 |
| Q-learning plain | α = 1.0 (N_e = 1) | α = 0.5 |

These are tuning measurements on development seeds, not results. The hypotheses are tested on the
evaluation seeds only. Observations, none of which changed a choice:
- **Every choice lies at the edge of its grid, and none could improve by extending it.** N_e = 0
  would leave the exploration function nothing to explore with, and α = 1 is the top of α's range
  (0, 1].
- **α = 1 suits p = 0.** With deterministic moves, keeping only the latest estimate loses nothing. With
  slips (the extension) α should be retuned.
- **For plain ADP, N_e barely matters.** The difference between N_e = 1 and 3 is 0.017 in mean relative
  excess. The std of about 0.6 mostly reflects differences between scenarios, and all values were run
  on the same scenario and seed pairs. For door-memory and recency-weighted ADP, relative excess rises
  steadily with N_e.
- **Identical Phase-1 costs are expected.** Plain and recency-weighted ADP at N_e = 1 have the same
  Phase-1 cost (4196), and so do λ = 0.95 and 0.99. At p = 0, decayed counts still give probability 1 to
  the single observed outcome. With N_e = 1, exploration stops after the first try, where the decayed
  count is also 1. So behaviour differs only after the change. At N_e = 3 the decayed counts reach 3
  later, and the Phase-1 costs differ (5094 against 5448).

**The `dirty` flag of the tuning runs (bug, fixed afterwards).** All 234 tuning runs record
`git.dirty = true` in `settings.json`. This came from a bug in the flag rather than from changed code.
`git_info()` in `logging_utils/run_logger.py` used `git status --porcelain`, which also lists untracked
files, and the runner creates the experiment folder under `results/` (with its `config.json`) before
the first run starts. As a result, every sweep into a new results folder was marked dirty. What
actually ran:
- **Stage 1** (216 runs, seeds 109, 103 and 107) ran from a clean working tree at commit `2dc664c`. The
  only untracked path was `results/tune_dev/` itself.
- **Stage 2** (18 runs, `adp_recency_0.99_ne1`) also ran from code at `2dc664c`, plus one genuinely
  uncommitted edit: the added `adp_recency_0.99_ne1` entry (and description) in `tune_dev.json`. That
  edit was committed afterwards in `2cc6142`, and every run's `settings.json` records its full agent
  parameters anyway.

The fix excludes `results/` from the check (`git status --porcelain -- . ":(exclude)results"`).
Modified, staged, deleted or untracked code and config files still count as dirty, including a new,
uncommitted agent file. A test in `tests/test_run_logger.py` covers both cases on a throwaway git
repository. The tuning runs were not rerun: the flag affects only the provenance record, not any result.

## Open items
- **ADP with slips (to investigate after the core experiments; slips are an extension).** In one
  check run (map 3, new-shortcut scenario, p = 0.1, N_e = 1, seed 1000, 4 + 3 + 3 episodes), plain
  ADP timed out after 900 steps in every episode, at about 28 s per episode, while Q-learning
  reached the goal from the fourth episode and took well under a second. Two separate questions:
  (1) why it is slow: a guess, not checked, is that with slips the same state–action pair keeps
  producing outcomes the model has not seen, so the "surprising outcome" rule reruns value
  iteration almost every step; (2) why it never reaches the goal. Until this is understood, ADP
  runs with slips would take hours, and the reproducibility tests use ADP without slips (Q-learning
  covers slips).
- **Retune with slips.** The parameters were tuned at p = 0 (see "Tuning"). In particular, α = 1.0
  suits deterministic moves only. Runs with slips (the extension) need their own tuning on the
  development seeds.
- **The oracle is a stand-in** until Member 1's A* is available (one import to swap).

## Design decisions (and why)
- **Labels separate agent versions.** Each agent entry has a label that names its results folder, so
  the same algorithm with different parameters (recency-weighted ADP with λ = 0.95 and λ = 0.99) is
  stored and compared side by side.
- **Timing runs go to a separate folder**, so they never overwrite the detailed logs.
- **A failed run does not stop a sweep.** It is recorded with its error in the summary table, and
  the command reports failure at the end.
- **Within-episode recovery is anchored to episode recovery (change from the plan's literal
  wording).** The team plan (section 5) defines recovery (a) as "steps within an episode until back
  within 10% of oracle cost". Read literally, as "the first step from which the rest of the episode
  is within 10% of the oracle's remaining cost", it is meaningless: the last steps before the goal are
  always optimal (from the cell next to the goal, one move is the oracle's cost-to-go), so every
  successful episode would count as recovered at some step, even for an agent that never discovers a
  new shortcut. In a test on map 3 (a fixed-route agent that never sees the opened door B),
  it would have reported recovery 12 steps into the first episode, although every episode cost 22
  instead of 18. Requiring the near-optimal stretch to lead straight into five good episodes makes
  that case "not recovered", as it should be.
- **Fixed Phase-1 length instead of "train until performance levels off" (deviation from the
  plan's wording).** The plan's wording suggests stopping Phase 1 when the rule fires. In check runs
  (one seed, p = 0; not results) that would have given ADP about 25 Phase-1 episodes and Q-learning
  60–160. The experiments measure count mixing, which depends on how much old experience an agent
  carries into Phase 2, so unequal Phase-1 lengths would confound the comparison. A fixed 200
  episodes gives every agent the same amount of old experience, and the levelled-off measurement
  checks that each agent had levelled off well before the change (in the check runs ADP levelled off
  after 22–25 episodes and Q-learning after 138–164, all well before 200).
- **Spread condition (3) added after a check run.** With only conditions (1) and (2), Q-learning on
  map 2 counted as levelled off at episode 22 with recent costs 38, 354, 50, 538, 56: two equally
  chaotic windows have similar means. The spread condition rejects that. A slow, steady learner can
  still look flat for a while (map 1 Q-learning met the rule temporarily at episode 37), which is why
  the measurement uses the point from which the rule holds until the end of Phase 1, not the first
  time it holds.
- **Latency measured by the runner, not by each agent.** It is the same for every agent without
  extra code; the agents' own timing arrays are still saved with their internals.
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
