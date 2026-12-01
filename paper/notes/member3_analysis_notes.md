# Member 3 notes: analysis of the core experiments (plots and statistics)

Shared job of Member 3: the statistics and figures for `results/core_eval` (team plan section 5).
Code in `analysis/`, output in `results/core_eval/analysis/`, rebuilt by one command:
`python -m analysis.make_figures --experiment core_eval`. Only the standard library, NumPy and
Matplotlib are used (no SciPy). No result or config file is changed by the analysis.

## Honesty statement (written before the analysis code was run)
Before writing the analysis, a quick read-only look at `summary.csv` and the step logs showed:
recovery (b) is the same in all 10 seeds of every agent × scenario cell; no agent recovers in any
new-shortcut run; in the new-shortcut runs the opened door is never observed in Phase 2; and many
cells have only one distinct Phase-2 trajectory across the 10 seeds. **The H3 edge-case rules and
the H4 operational definition below were fixed after that look**, not before the runs. They are
simple and stated in full. **Confirmed after the H3/H4 code ran: no edge-case rule decided any
seed.** In all 30 H3 seed comparisons (and the 60 comparisons for recency ADP and Q-learning) both
agents recovered and plain ADP's recovery was above 0. So every H3 outcome is the plain comparison
r ≤ 0.5 · p. H4's definition did not affect its verdict either: the door was never observed, so
the "within 5 episodes" and "≤ 2 of 10" thresholds were never applied. The hypotheses
themselves are tested exactly as written in the team plan.

## Statistics (analysis/stats.py)

**Mean, 95% confidence interval and spread** over the n = 10 evaluation seeds of one agent and
scenario:
- mean x̄ = (1/n) Σ xᵢ
- sample standard deviation s = √( Σ (xᵢ − x̄)² / (n − 1) )
- 95% CI: x̄ ± t₀.₉₇₅,ₙ₋₁ · s / √n, with t₀.₉₇₅,₉ = 2.262 for n = 10
- spread: s, min and max, always reported with the mean (never only the best run)

SciPy is not allowed, so t₀.₉₇₅,df comes from a fixed table (df 1–30, standard 3-decimal values).
Above df 30 the normal value 1.960 is used; no analysis here needs it.

**Distinct runs (reported next to every CI).** At p = 0 the simulator, the ADP versions and
Q-learning are deterministic. The seeds differ only through the seeded change time τ, so two seeds
can produce exactly the same Phase-2 trajectory. Ten identical runs are one observation. Their CI
has zero width, but that does not mean there is no uncertainty. Every CI is therefore printed with
n_distinct, the number of different Phase-2 trajectories among its seeds. The flag reads:
- "CI not informative" when n_distinct = 1;
- "CI likely too narrow" when 1 < n_distinct < n.

**Paired comparisons against plain ADP.** Every agent ran the same scenario with the same seed
(same τ), so the comparison uses per-seed differences dᵢ = xᵢ(agent) − xᵢ(plain ADP). It reports
their mean, a t-CI and a percentile bootstrap CI. A pairing with a missing partner is an error,
never skipped silently.

**Percentile bootstrap** (Efron and Tibshirani 1993), for the paired differences:
1. Draw B = 10,000 resamples of size n with replacement.
2. Compute the mean of each resample.
3. The CI runs from the 2.5th to the 97.5th percentile of those means.

The generator is NumPy's `default_rng(5100)`, so reruns give identical intervals. With n = 10 the
bootstrap is itself rough, so it is shown beside the t-CI, not instead of it.

**H3 rule, per seed** (team plan: "after a blocked route, door-memory ADP needs ≥ 50% fewer
episodes than plain ADP in ≥ 8 of 10 seeds"). Recovery (b) at θ = 10%, with NR = not recovered
within the 100 Phase-2 episodes:

| Door-memory | Plain | Seed counts for H3? | Why |
|---|---|---|---|
| r | p (both recovered) | if r ≤ 0.5 · p | "≥ 50% fewer", exactly 50% included |
| NR | anything | no | the agent never recovered |
| r | NR | yes | r is finite, plain needs more than 100 |
| 0 | 0 | yes | 0 ≤ 0.5 · 0: neither lost performance |

H3 holds for a scenario if at least 8 of the 10 seeds count. It is tested separately on each of
the three blocked-route maps. The same rule is reported for recency ADP and Q-learning against
plain ADP (those are comparisons, not hypotheses of the plan).

**H4 operational definition** (confirmed by the owner): an agent *uses the shortcut soon* in a
run if it enters the opened door's cell within 5 episodes after the first Phase-2 step at which
it observes that door open. *Plain ADP rarely does* means it does so in at most 2 of 10 seeds. A
run in which the agent never observes the door is counted separately as **never seen**. In such a
run H4's condition never arises, so the run neither confirms nor refutes H4.

Tests: `tests/test_analysis_stats.py` (hand-worked examples, e.g. x = 1…5 gives half-width
2.776 · 0.7071 = 1.963; x = [0, 10] gives the bootstrap CI [0, 10]; every H3 edge case).

## Reading the runs (analysis/load.py)
`load_experiment(results/<experiment>)` gives one record per run, from `summary.csv` and the run's
own files (read with the shared readers in `logging_utils/run_logger.py`; nothing is written):
- **Exclusions:** a run with `status` other than `ok`, with `phase1.converged = false` (it had not
  levelled off before the change, so its recovery is not a valid measurement), or without
  `episodes.csv` is listed with its reason and left out of every statistic. In `core_eval`: none
  of the 240 runs is excluded.
- **Relative excess** = Phase-2 excess / (oracle cost after the change × Phase-2 episodes), the
  same measure as the tuning rule (`analysis.select_tuning.relative_excess`, reused), so every
  scenario counts equally whatever its oracle cost (6 to 36).
- **Change window (figure 1):** episode costs and oracle costs from 20 episodes before the change
  to Phase-2 episode 29, across Phase 1, the pre-change episodes and Phase 2. It is aligned on
  `settings.tau` and checks that episode τ really is Phase-2 episode 0.
- **Trajectory fingerprint (distinct runs):** a hash of the sequence (Phase-2 episode, row, column,
  action) over all Phase-2 steps. Episodes are counted from the change, so two seeds with different
  τ but the same behaviour after it count as one run. Runs without a step file (timing runs) fall
  back to the (cost, steps) sequence of their Phase-2 episodes, which can only merge more runs,
  never split identical ones.
- **Latency:** the Phase-2 `total_step_time` values (time in the agent's `act()` + `observe()`).
- **Opened door (H4):** for the door opened at the change, the first Phase-2 episode in which the
  robot observes it open (it sees adjacent doors after each step) and the first in which it enters
  the door's cell. `None` = never.

Tests: `tests/test_analysis_load.py`. Fake runs are written with the real `RunLogger`, so the
tests use the same file formats as the runner. They cover the window alignment, NaN padding, the
τ check, relative excess, fingerprints (same behaviour with different τ gives one run; one changed
action gives two), Phase-2-only step times, door seen/used detection, and exclusions.

## Tables (analysis/tables.py, analysis/make_figures.py)
`python -m analysis.make_figures --experiment core_eval` writes into `results/core_eval/analysis/`.
Two runs of the command give byte-identical files: values are written with 10 significant digits
and the bootstrap seed is fixed.
- **`table_stats.csv`**: one row per agent, scenario and metric. It has n_seeds and n_used; for
  recovery metrics also n_not_recovered. It then has n_distinct and its basis, the mean, the 95%
  t-CI, the spread (std, min, max) and the honesty note.
  - Metrics: relative excess, Phase-2 excess total, first-episode cost / steps / success,
    recovery (b) episodes and (a) steps at 5/10/20%, Phase-2 success rate, blocked moves,
    Phase-2 latency mean and median, and the Phase-1 levelled-off steps and total cost.
  - **Recovery statistics use only the recovered seeds.** The not-recovered seeds are counted in
    n_not_recovered, never averaged in as a number.
  - For Phase-1 metrics there is no trajectory fingerprint, so n_distinct counts distinct
    values, which is a lower bound on distinct runs.
- **`table_paired_vs_plain.csv`**: for every other agent and scenario, the per-seed differences
  dᵢ = agent − plain ADP. It reports their mean, the t-CI, the bootstrap CI, the spread and the
  per-seed list.
  - Recovery differences use only the seeds where both agents recovered.
  - n_distinct counts distinct (agent run, plain run) pairs.
- **Identical values give exactly zero spread** (`mean_ci`). Computed naively, the mean of ten
  equal floats can differ from them in the last bit, which printed as std ≈ 1e-16.

**Observations when the tables were first built (facts of the logged runs, to be interpreted in
the results section):**
- **Plain ADP's first-episode cost and excess after a blocked route are lower bounds.** Its
  first Phase-2 episode timed out at the 900-step limit in all 30 blocked-route runs
  (first-episode success 0 on all three maps), so its cost (about 905) is cut off by the limit.
  Its true cost to reach the goal would be at least as high. The same holds for its Phase-2
  excess total and relative excess, which include that episode and its other timeouts. Plain
  ADP's Phase-2 success rate is 0.98 / 0.95 / 0.99 (maps 1 / 2 / 3); every other agent has 1.0
  and reached the goal in its first Phase-2 episode.
  - **This makes comparisons against plain ADP conservative wherever the other agent does
    better.** Plain ADP's true cost is at least the logged one, so the logged advantage of
    door-memory ADP, recency ADP or Q-learning over it is a lower bound on the true advantage.
  - **Where an agent does worse than plain ADP, the logged gap is an upper bound instead.** In
    `core_eval` that is Q-learning's relative excess on map 3 (+0.151 against plain ADP): the
    true gap could be smaller.
  - **Recovery (b) is not affected.** A timed-out episode is not θ-good either way, so the
    episode count is exact.
- **New shortcut:** every agent has the same relative excess in all runs: 0.5 on map 1, 2.0 on
  map 2 and 0.222 on map 3. That equals (old route cost − new oracle cost) / new oracle cost:
  (18 − 12)/12, (18 − 6)/6 and (22 − 18)/18. So every agent keeps its old route for all 100
  episodes, and the paired differences are exactly 0.
- **Distinct runs:** Q-learning gives 1 distinct run per scenario, and every new-shortcut cell
  gives 1. The ADP blocked-route cells give 2–4, except plain ADP on map 3, which gives 10. So
  most CIs are flagged.
- **Phase-1 learning cost** (steps until levelled off) is identical across seeds, because
  Phase 1 is deterministic at p = 0 and τ only adds episodes after it. Plain and recency ADP
  have equal Phase-1 cost, as expected (see the tuning notes).

## Hypotheses H3 and H4 (analysis/hypotheses.py)
Output: `hypotheses_h3.csv`, `hypotheses_h4.csv` and `hypotheses.md`. The markdown is generated
from the two CSVs; nothing in it is typed by hand.

**H3, result** (recovery (b) at 10%, door-memory / plain ADP, the same in all 10 seeds of each map):

| Map | Door-memory | Plain | Seeds passing (need ≥ 8) | H3 |
|---|---|---|---|---|
| map 1, corridors | 4 | 3 | 0/10 | does not hold: door-memory needs one episode *more* |
| map 2, offices | 2 | 5 | 10/10 | holds (60% fewer) |
| map 3, dead ends | 4 | 4 | 0/10 | does not hold: equal |

**H3 holds on 1 of 3 blocked-route maps (map 2).** The recovery counts are identical across seeds
although the runs are not: there are 4, 4 and 10 distinct (door-memory, plain) run pairs. "10 of
10 seeds" on map 2 therefore rests on 4 distinct pairs, not 10 independent ones.

Same comparison for the other agents against plain ADP. These are comparisons, not hypotheses of
the plan:
- **Recency ADP:** passes on map 1 (1 vs 3) and map 2 (1 vs 5), but not on map 3 (3 vs 4, only
  25% fewer).
- **Q-learning:** fails everywhere. It needs 17 / 26 / 30 episodes against plain ADP's 3 / 5 / 4.

**H4, result: untested.** In all 60 new-shortcut runs (4 agents × 3 maps × 10 seeds) no agent
observed the opened door in Phase 2, so none used it. Every agent kept its old route for all 100
Phase-2 episodes, and none recovered. H4's condition, "after seeing it", never arose. The data
therefore neither confirm nor refute H4. What they do show: none of the four agents discovers a
shortcut it cannot see.
- **Possible explanation, not yet checked against the logs:** the team plan's own note on H4,
  "the exploration function stops after N_e tries". With N_e = 1, an agent's learned route never
  passes next to the closed door, so it has no reason to go there again. Checking this would mean
  reading the Phase-1 steps, i.e. whether and when each agent was next to the door while it was
  closed.
- **Untested threshold:** the door-memory part of the verdict ("uses it soon" in ≥ 8 of 10 seeds,
  mirroring H3) is a proposal that has not been needed yet. It applies only if a later run sees
  the door.

Tests: `tests/test_analysis_hypotheses.py`. They cover the 8/10 threshold, each edge case being
recorded, blocked-route-only H3 rows, H4 counts with the 5-episode limit (a gap of 5 counts as
soon, 6 as late), the untested / holds / does-not-hold verdicts, and the generated markdown.

### Summary for the paper (hypotheses)
H3 was partly supported. After a blocked route, door-memory ADP recovered (5 consecutive episodes
within 10% of the oracle) in 2 episodes against plain ADP's 5 on map 2, in all 10 seeds. On map 1
it was slower (4 vs 3), and on map 3 equal (4 vs 4). H3 holds on 1 of 3 maps. Recency-weighted
ADP recovered fastest on every map (1, 1, 3 episodes), and Q-learning slowest (17, 26, 30). H4
could not be tested: in no new-shortcut run did any agent come next to the opened door, so no
agent ever discovered the shortcut, and all four kept their old route.

### Summary for the paper (statistics)
For each agent and scenario we report the mean over 10 evaluation seeds with a 95% Student-t
confidence interval, the standard deviation, minimum and maximum. Because runs without slips are
deterministic, seeds differ only through the change time, and several seeds can give identical
runs. We therefore state the number of distinct runs next to every interval. Comparisons with
plain ADP are paired by seed: we report the mean per-seed difference with t and percentile
bootstrap (10,000 resamples) intervals.
