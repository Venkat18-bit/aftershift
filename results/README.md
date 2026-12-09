# Results

Logged run data for every algorithm in AfterShift, kept so the professor and TAs can inspect any run
and rerun it exactly. Everything here is produced by `experiments/runner.py`. Nothing is edited by
hand.

- Design: `docs/AfterShift_Team_Context.md` (sections 3, 5 and 6).
- Notes behind every choice described here: `paper/notes/member3_experiments_notes.md`.

## Contents

- [Folder layout](#folder-layout)
- [Files of one run](#files-of-one-run)
- [How a run works](#how-a-run-works)
- [Metrics (summary.json, summary.csv)](#metrics-summaryjson-summarycsv)
- [How to rerun](#how-to-rerun)
- [Reading the files](#reading-the-files)
- [Analysis (figures and statistics)](#analysis-figures-and-statistics)
- [Run time](#run-time)
- [Open items and limitations](#open-items-and-limitations)

## Folder layout

```
results/
└── <experiment>/                   one experiment config, e.g. core_eval (…_timing for timing runs)
    ├── config.json                 copy of the experiment config that was run
    ├── summary.csv                 one row per run: all metrics, flattened (see "Metrics")
    ├── segments.csv                one row per run and door change (repeated-change runs have several)
    └── <map>/<test>/<agent label>/seed_<n>/      one run
        ├── settings.json
        ├── episodes.csv
        ├── steps.csv.gz            (detailed runs only)
        ├── agent_log.npz           (detailed runs only)
        └── summary.json
```

- **`<map>`:** `map1_corridors`, `map2_offices` or `map3_deadends` (`sim/maps/`).
- **`<test>`:** `blocked_route`, `new_shortcut` or `repeated`.
- **`<agent label>`:** the label from the config, e.g. `adp_recency_0.95`. The same algorithm with
  different parameters gets a different label.

`summary.csv` and `segments.csv` are rebuilt from every run folder after each sweep. Rerunning a
subset, or adding another agent's runs later, never drops the other rows.

## Files of one run

### settings.json — everything needed to reproduce the run

| Field | Meaning |
|---|---|
| `experiment`, `config`, `agent_label`, `seed_set` | which experiment config produced this run (`seed_set` is `eval`, `dev` or `custom`) |
| `map`, `schedule`, `schedule_file` | the map and the full disruption scenario (copied in, not only referenced) |
| `seed`, `derived_seeds` | the run seed and the three independent streams derived from it: `env` (slips), `agent` (the agent's own randomness), `tau` |
| `agent` | registry name, Python class and parameters |
| `env` | `slip_prob`, move `cost`, `penalty` for a failed move, `max_steps` per episode |
| `phase1_rule`, `phase2_episodes` | the phase settings |
| `tau_extra`, `tau` | seeded extra stable episodes, and the index of the first episode after the change (see "How a run works") |
| `phase1_episodes`, `phase1_first_levelled`, `phase1_levelled_after`, `phase1_converged`, `phase1_steps_to_level` | the Phase-1 levelled-off measurement (see "How a run works") |
| `doors_phase1`, `doors_after_change` | door states before and right after the change, e.g. `A=1;B=0` (1 = open) |
| `oracle` | which oracle was used: the A* oracle in `agents/astar.py` (runs made before it was merged say "BFS stand-in"; both give identical costs) |
| `git` | `commit` hash and `dirty` (uncommitted changes when the run started) |
| `environment` | Python, NumPy and OS versions |
| `detailed_logging` | false for timing runs |
| `status` | `complete`; `running` means the run was interrupted |

### episodes.csv — one row per episode (always written)

| Column | Meaning |
|---|---|
| `episode` | index over the whole run, from 0 |
| `phase` | `phase1`, `prechange` (the seeded extra stable episodes) or `phase2` |
| `phase2_episode` | episodes since the change (0 = first episode after it); empty before the change |
| `doors` | true door states during the episode, `A=1;B=0` |
| `success` | 1 if the goal was reached before the step limit |
| `total_cost`, `steps` | cost paid and steps taken |
| `blocked_wall`, `blocked_door` | failed moves into a wall or into a closed door |
| `oracle_cost` | best possible route cost on the true map this episode |
| `excess_cost` | `total_cost − oracle_cost` |
| `step_time_sum`, `step_time_max` | computation time of the agent this episode (seconds; see `total_step_time`) |

### steps.csv.gz — one row per step (detailed runs only)

This is gzip-compressed CSV. It opens with any gzip tool, or with Python's `gzip` + `csv` modules.

| Column | Meaning |
|---|---|
| `episode`, `phase`, `step` | which step (`step` from 0 within the episode) |
| `row`, `col` | robot cell before the step (row 0 is the top) |
| `action` | the action the agent chose (`up`, `down`, `left`, `right`) |
| `new_row`, `new_col` | robot cell after the step (unchanged if the move failed) |
| `blocked` | empty, `wall` or `door` |
| `slipped` | 1 if the move went sideways |
| `observation` | doors the robot sees after the step, `A=1;B=0` (empty if none adjacent) |
| `at_goal` | 1 if the robot is on the goal |
| `cost` | cost of the step (move cost, plus the penalty if the move failed) |
| `total_step_time` | seconds in the agent's `act()` plus `observe()`, measured by the runner. Simulator and logging time are excluded, so planning counts wherever an agent does it. |

### agent_log.npz — algorithm internals (detailed runs only)

This is a compressed NumPy archive. Load it with `numpy.load(path)`; no pickle is needed. It holds
each agent's own `log()` output, so its keys depend on the agent. For ADP: `vi_runs`, `total_sweeps`,
`model_states`, `n_sa_mean`, `decision_time`, …. For Q-learning: `q_updates`, `q_states`, …. Prefixes:

| Prefix | When |
|---|---|
| `p1_<key>` | at the end of Phase 1 |
| `pre_<key>` | just before the change |
| `end_<key>` | at the end of the run |
| `ep_<key>` | the agent's scalar counters after every episode (one value per episode) |

### summary.json — the metrics of the run

Described in "Metrics" below.

## How a run works

1. **Phase 1 — stable building.**
   - Every agent runs the same fixed number of episodes, 200 in the core experiments.
   - The doors are as in the map file, with any override from the schedule.
     - Map 1's new-shortcut test closes door A during Phase 1, because all of map 1's doors start open.
   - Phase 1 is fixed rather than stopped "when performance levels off": count mixing depends on how
     much old experience an agent carries into Phase 2, so every agent gets the same amount.
2. **Pre-change.**
   - The run continues with `tau_extra` more stable episodes, a number from 0 to 20 taken from the
     seed. The seeds of a seed set all get **different** values.
   - Without this, runs without slips would be identical across seeds. The simulator, ADP and
     Q-learning are deterministic, so the ten seeds would not be ten independent runs.
3. **The change.**
   - It happens before episode `tau` = 200 + `tau_extra`.
   - Doors only ever change between episodes.
4. **Phase 2.**
   - A fixed number of episodes follows: 100 for single changes, 200 for repeated changes.
   - All metrics are measured here.

**Levelled-off measurement.** With window W = 10, Phase 1 counts as levelled off after n episodes
when:
- all of the last 10 episodes reached the goal,
- the mean cost of the last 10 is within 5% of the mean of the 10 before them, and
- std/mean of the last 10 costs is at most 0.25.

An agent can look flat for a while and then explore again, so the rule is applied looking back over
the whole of Phase 1:
- `phase1_levelled_after` — the episode count from which the rule held until the end of Phase 1.
- `phase1_steps_to_level` — its environment steps: the Phase-1 learning cost.
- `phase1_converged` — whether the rule held at the end of Phase 1. **A run with
  `phase1_converged = false` had not levelled off before the change; check before using it.**

**Seeds.** Evaluation seeds 0–9 (`core_eval`, `repeated_eval`) are the reported results.
Development seeds 100–109 (`core_dev`, `tune_dev`) are for tuning only and are never reported.

**Oracle.** The oracle is the best route cost on the true current map, including doors the robot
cannot see. It is a benchmark with an information advantage, not a competitor. With slips it is a
lower bound.

## Metrics (summary.json, summary.csv)

Thresholds θ = 5%, 10% (main) and 20%. An episode is **θ-good** if it reaches the goal with
cost ≤ (1 + θ) × oracle cost. Phase 2 is split into one segment per door change; core tests have one
segment.

| Key | Meaning |
|---|---|
| `recovery_episodes.<θ>` | smallest k ≥ 0 such that episodes k … k+4 after the change are all θ-good; 0 = performance never dropped; empty = not recovered within the segment |
| `recovery_steps.<θ>` | steps after the change until the agent starts the final near-optimal stretch that leads straight into that recovery (see below); empty if not recovered |
| `first_phase2_episode.*` | cost, steps, excess cost and success of the first episode after the change |
| `phase2.*` | success rate, total and mean excess cost, blocked moves (wall, door, total), environment steps, number of episodes |
| `latency_phase2.*`, `latency_phase1.*` | mean, median, 95th percentile and max of `total_step_time` (seconds per step) |
| `phase1.*` | Phase-1 total and excess cost, and the levelled-off measurement |
| `learning_cost.env_steps.*`, `learning_cost.wall_time.*` | environment steps and wall-clock seconds per phase |
| `learning_cost.agent_phase1.*` | the agent's own counters at the end of Phase 1 |
| `learning_cost.agent_phase2_delta.*` | how much each counter grew during Phase 2 (e.g. value-iteration sweeps, Q updates) |
| `segments` (in `segments.csv`) | the recovery, excess, success, blocked-move and first-episode metrics for each segment |

**How `recovery_steps` is counted.** A step t of an episode that reaches the goal is near-optimal if
the cost paid from t to the goal is at most (1 + θ) × the oracle's cost from that cell. The step
counted is the first such step in the last bad episode before recovery (episode k − 1; episode 0 if
k = 0), plus all steps before that episode. If that episode failed, the count runs to the start of
episode k.

This differs from the literal wording "steps within an episode until back within 10% of oracle cost".
The last steps before the goal are always optimal, so read literally, every successful episode would
count as recovered, even for an agent that never finds a new shortcut.

Exact definitions are in `experiments/metrics.py`. In the CSV, booleans in `steps.csv.gz` and
`episodes.csv` are 1/0, and empty cells mean "none" (not recovered, or not applicable).

## How to rerun

These commands run from the repository root, with the virtual environment active. They work the same
on Windows and macOS.

```bash
pip install -r requirements.txt
pytest                                                     # all tests, about a minute

python -m sim.schedules --write-defaults                   # (re)write the scenario files (already committed)
python -m experiments.runner --config experiments/configs/smoke.json --workers 2      # pipeline check

python -m experiments.runner --config experiments/configs/core_eval.json --workers 4  # core results
python -m experiments.runner --config experiments/configs/core_eval.json --list       # list its runs
```

**Rerun one run** from its `settings.json`. Use `config`, `agent_label`, `map`, `schedule.test` and
`seed`:

```bash
python -m experiments.runner --config experiments/configs/core_eval.json \
    --only agent=adp_plain --only map=map2_offices --only test=blocked_route --only seed=3
```

To reproduce exactly, check out the commit in `settings.json → git.commit` first. A rerun gives
identical `steps.csv.gz` and `episodes.csv` contents, apart from the measured computation-time
columns. This is tested across processes, with parallel workers, and with and without slips. The
internals in `agent_log.npz` also contain the agents' own timing arrays, which differ between runs.

**Timing runs.** Add `--timing` to the command. Detailed logging (steps and internals) is switched
off, so disk writes do not distort the measured computation time. Results go to
`results/<experiment>_timing/`. Latency for the paper comes from timing runs.
`results/core_eval_timing/` holds the timing runs of `core_eval`: the same 720 runs, seeds and
parameters. Apart from the measured times, their results match the detailed runs exactly (0
differences in 720 runs and 224,424 episodes; checked by the analysis command, see below). The 100
MCTS / pure MC runs whose detailed version was made on macOS and timing version on Windows differ
only in `settings.json → environment`, which is counted separately.

**Experiment configs** are in `experiments/configs/`:

| Config | What it runs |
|---|---|
| `core_eval.json` | the core results: 3 maps × 2 tests × 10 evaluation seeds, 12 agents (720 runs); ADP plain, door-memory and recency-weighted (λ = 0.95), all with N_e = 1, and Q-learning (α = 1.0, N_e = 1); A\* replanning, LRTA\* (grid-distance and zero start), LSS-LRTA\* (k = 10, 30, 100; grid-distance start); MCTS (1,000 simulations per move, C = 10) and pure Monte Carlo (1,000 simulations). The parameters were tuned with `tune_dev` and `tune_dev_mcts`; Member 1's agents have none |
| `core_dev.json` | the same on development seeds, plus recency-weighted ADP with λ = 0.99, for tuning |
| `tune_dev.json` | the tuning sweep: 3 development seeds (103, 107, 109) × 6 scenarios; N_e ∈ {1, 3, 5} for the ADP versions, α ∈ {0.2, 0.5, 1.0} for Q-learning, plus λ = 0.99 at the chosen N_e. Select with `python -m analysis.select_tuning --experiment tune_dev` |
| `tune_dev_mcts.json` | MCTS tuning: the same 3 development seeds × 6 scenarios; C ∈ {1, 10, 100} at 1,000 simulations per move, plus pure Monte Carlo for reference. Select with `python -m experiments.select_mcts_tuning` (chose C = 10; tables in `paper/notes/member2_notes.md`, step 8) |
| `repeated_eval.json` | the repeated-changes extension |
| `smoke.json` | a one-minute pipeline check |

Scenario files are in `experiments/configs/schedules/`. To add an agent:
1. Register it with one line in `experiments/registry.py`.
2. Add an entry to the `agents` list of a config.

## Reading the files

```python
from logging_utils.run_logger import (read_settings, read_episodes, read_steps,
                                      read_agent_log, read_summary, decode_doors)
run = "results/core_eval/map2_offices/blocked_route/adp_plain/seed_0"
settings = read_settings(run)           # dict
episodes = read_episodes(run)           # list of dicts, typed values
steps = read_steps(run)                 # list of dicts, typed values
internals = read_agent_log(run)         # dict of NumPy arrays
summary = read_summary(run)             # dict
```

## Analysis (figures and statistics)

The tables, hypothesis tests and figures of an experiment are rebuilt with one command (code in
`analysis/`; NumPy and Matplotlib only):

```bash
python -m analysis.make_figures --experiment core_eval
```

- It reads `results/<experiment>/` without changing it, and writes into
  `results/<experiment>/analysis/`. Every figure (PNG) has the CSV of the numbers drawn in it.
  Two runs give byte-identical files.
- Runs that failed or had not levelled off in Phase 1 are left out and listed by the command.
- **Each method against its own base** (team plan section 5). `families.csv` lists the algorithm
  families of `analysis/families.py`:
  - LRTA\* and LSS-LRTA\* vs A\* replanning;
  - MCTS vs pure Monte Carlo;
  - the ADP versions vs Q-learning.

  It also gives whether each family ran (`ok`, `partial`, or `skipped` = not run yet).
  `table_paired_vs_family_base.csv` holds the per-seed paired differences, method − base, with the
  same statistics as `table_paired_vs_plain.csv`. `table_family_summary.csv` puts each agent's own
  statistics next to its difference to the base.
- **Hypotheses.** `hypotheses_h1.csv` and `hypotheses_h1_k.csv` (H1, Member 1),
  `hypotheses_h3.csv` and `hypotheses_h4.csv` (H3, H4, the ADP versions), and `hypotheses.md`
  with all verdicts in words.
- Means are given with a 95% t-CI, the spread, and **n_distinct**, the number of different
  Phase-2 runs among the seeds. At p = 0 several seeds can produce the same run.
- **Timing runs.** If `results/<experiment>_timing/` exists (another folder can be given with
  `--timing-experiment`), the command first compares it with the detailed runs. It compares
  every run's `summary.csv` row, segments, `episodes.csv` rows and `settings.json`, exactly,
  except the measured-time columns and the run's name, commit and logging flag.
  - The result is written to `timing_consistency.csv`, and every difference to
    `timing_differences.csv`. **Any difference stops the command.**
  - One exception: `settings.json → environment`, where the run was made (OS, Python, NumPy). Its
    differences are counted in their own row of `timing_consistency.csv` and do not stop the
    command. They are not behaviour, and any effect of the machine would show in the compared
    values.
  - If the runs match, figure 6 (`fig6_latency.png`) is built from the timing runs.
    `fig6_latency_detailed.png` shows the detailed runs for comparison, and
    `table_latency_timing_vs_detailed.csv` puts the two side by side.
  - Without a timing folder, figure 6 is skipped and the rest is built as usual.
- Definitions, results, caveats and figure captions are in
  `paper/notes/member3_analysis_notes.md`.
- **Dashboard.** `streamlit run app/dashboard.py` shows these results, and replays any logged
  run, without changing anything here (`app/README.md`).

## Run time

These are measurements, not estimates, taken on the lead's Windows laptop (32 logical cores) on
2026-11-30, with the 4 agents currently in `core_eval`.

- **One evaluation seed** (24 runs, `--only seed=0 --workers 4`, detailed logging): **8 min 44 s**
  wall time, and 5.8 MB on disk. Another test job was running at the same time, so this is an upper
  bound.
- **Full `core_eval`** (10 seeds, 240 runs, `--workers 4`): about **1.5 hours**, and about 60 MB.
- **Where the time goes.** The ADP versions take almost all of it; Q-learning takes about 1 s per
  run.
  - The longest single run is plain ADP on map 2's blocked route: about 520 s under parallel load.
    Its first episode after the change is long, and value iteration runs on a large model.
  - Per-run times grow when many runs share the machine. One run took 25 s alone and 65 s inside the
    4-worker sweep. More workers therefore help less than linearly; measure before raising
    `--workers` a lot.
- **Tuning sweep `tune_dev`** (234 runs, `--workers 4`): **63 min** wall time in total and about
  55 MB. Each development seed of stage 1 (72 runs) took 17–22 min.
- **Logging overhead.** The same run took 25.2 s with detailed logging and 22.0 s with `--timing`
  (one run), so detailed logging adds roughly 15% wall time. Use `--timing` runs for latency.
  Over all of `core_eval`, the ADP versions' median and 95th-percentile step times were mostly
  5–30% higher with detailed logging (`table_latency_timing_vs_detailed.csv`).
- **The other 8 agents** (A\* replanning, LRTA\*, LSS-LRTA\*, MCTS and pure Monte Carlo) were added
  after this measurement. Their run times are in `paper/notes/member1_notes.md` and
  `paper/notes/member2_notes.md`.

## Open items and limitations

- **The oracle** is the A\* oracle of `agents/astar.py` (`experiments/oracle.py` imports it). Runs
  made before the swap say "BFS stand-in" in `settings.json → oracle`; both give the same optimal
  costs on these maps, because every move costs the same.
- **Agent parameters were tuned at p = 0** on development seeds (`tune_dev`, rule and tables in the
  notes, section "Tuning"): N_e = 1 for all ADP versions, λ = 0.95, and α = 1.0 for Q-learning.
  α = 1.0 suits deterministic moves only, so runs with slips need their own tuning.
- **`git.dirty` in runs made before the fix is unreliable.** Until the fix, untracked files under
  `results/` also counted, so every sweep into a new folder was marked dirty, including all `tune_dev`
  runs. Since the fix, `results/` is excluded and only code and config changes count. The notes record
  what the `tune_dev` runs actually ran from.
- **ADP with slips is very slow and was not yet investigated.** In one check run every episode timed
  out. Slips are an extension.
- **All 12 agents are in `core_eval`** (since 2026-12-09). Runs with slips and repeated changes
  (needed for H2 and H5) have not been made.
