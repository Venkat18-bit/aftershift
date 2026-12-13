# Member 3 notes: analysis of the core experiments (plots and statistics)

Shared job of Member 3: the statistics and figures for `results/core_eval` (team plan section 5).
Code in `analysis/`, output in `results/core_eval/analysis/`, rebuilt by one command:
`python -m analysis.make_figures --experiment core_eval`. Only the standard library, NumPy and
Matplotlib are used (no SciPy). No result or config file is changed by the analysis. Two runs of
the command give byte-identical output files.

## Contents
- [Storyline for the presentation and paper](#storyline-for-the-presentation-and-paper)
- [Outputs](#outputs)
- [Key results (core_eval, p = 0)](#key-results-core_eval-p--0)
- [Honesty statement](#honesty-statement-first-written-before-the-analysis-code-was-run-updated-after-step-4)
- [Statistics](#statistics-analysisstatspy) · [Reading the runs](#reading-the-runs-analysisloadpy) ·
  [Tables](#tables-analysistablespy-analysismake_figurespy) ·
  [Paired comparisons](#paired-comparisons-against-plain-adp-results) ·
  [Families](#families-each-method-against-its-own-base-analysisfamiliespy) ·
  [Hypotheses](#hypotheses-h3-and-h4-analysishypothesespy) ·
  [H1](#hypothesis-h1-analysishypothesespy) ·
  [Figures 1–3](#figures-13-analysisplotspy) · [Figures 4–6](#figures-46-analysisplotspy)
- [Timing runs: consistency check](#timing-runs-consistency-check-analysistimingpy)
- [Limitations and open items](#limitations-and-open-items)

## Storyline for the presentation and paper
Core message (`core_eval`, all 12 agents, p = 0; rewritten 2026-12-09 for the 12-agent results).
Every number is from `table_stats.csv`, `table_family_summary.csv`,
`table_paired_vs_family_base.csv` (each method − its base), `table_paired_vs_plain.csv`,
`door_visibility.csv` or `fig6_latency.csv`. Maps are listed in the order 1 / 2 / 3.

**With the map, replanning recovers within about one episode; without it, a learned model helps, but only if it can forget.**
- **Who knows what** (`experiments/registry.py`, team plan section 3).
  - **Given the map:** A\* replanning, LRTA\*, LSS-LRTA\*, MCTS and pure Monte Carlo are given the
    building's layout and the Phase-1 door states before the run, never a later change.
  - **Learn it:** ADP and Q-learning get no map; they learn the layout from their own moves.
  - Every agent sees only the doors next to the robot.
  - The comparison is therefore between agents with different information, not only different
    algorithms.
- **With the map, replanning recovers within about one episode.** After a blocked route, A\* replanning, LSS-LRTA\*
  k = 100, MCTS and pure Monte Carlo recover in 1 / 1 / 0 episodes.
  - Their first episode after the change costs 28 / 60 / 32 against the oracle's 18 / 36 / 32.
  - Their Phase-2 relative excess is at most 0.007.
  - All four have the same values for recovery (a) and (b), first-episode cost, Phase-2 excess and
    relative excess on all three blocked-route maps.
- **Learning the cost-to-go on top of the map is slower** (Member 1, `table_family_summary.csv`).
  - No LRTA\* or LSS-LRTA\* variant beats A\* replanning, its base, in any scenario: every paired
    difference on the five paired metrics is ≥ 0.
  - LRTA\* (grid start) needs 3 / 11 / 4 episodes. LSS-LRTA\* gets closer to A\* replanning as k
    grows (map 2: 5 / 3 / 1 episodes for k = 10 / 30 / 100; H1).
- **Without the map, the model helps.** After a blocked route, every ADP version recovers 13–27
  episodes faster than Q-learning, its model-free base (recovery (b) at 10%: ADP 1–5 episodes,
  Q-learning 17 / 26 / 30).
  - Even the fastest learner pays far more for its first episode than the map-based agents:
    recency ADP 123 / 193 / 112 against 28 / 60 / 32.
- **Without forgetting, it pays for the change.** Plain ADP keeps counting old and new
  experience together. Its first episode after the change costs more than Q-learning's on all
  three maps (+779 / +407 / +790; it times out at 900 steps in every run). Its total Phase-2
  excess cost is higher than Q-learning's on maps 1 and 2 (relative excess +0.69 / +0.26), but
  lower on map 3 (−0.15). Plain ADP's costs are lower bounds (timeouts), so the true gaps on maps 1
  and 2 are at least this large.
- **Door memory and recency weighting fix the total cost.** Both beat Q-learning on every map in
  Phase-2 excess cost, in episodes to recover and in steps to recover. The weakest case is
  door-memory ADP on map 1: relative excess −0.036, from 2 distinct run pairs.
- **The first episode is only partly fixed.**
  - Door-memory ADP's first episode costs far less than plain ADP's (−635 / −258 / −404), but still
    more than Q-learning's on every map (+144 / +149 / +386).
  - Recency ADP's first episode is about equal to Q-learning's on maps 1 and 3 (−3 / −2) and
    cheaper on map 2 (−305).
- **Why "forgetting" is the likely cause.** Recency ADP differs from plain ADP only by decaying old
  counts, and its Phase-1 learning cost is identical (on average 814 steps to level off over the six scenarios, figure 5). It recovers faster
  on every map (1 / 1 / 3 episodes against 3 / 5 / 4). This is consistent with count mixing as the
  cause, but no experiment isolates it.
- **No agent finds a new shortcut** (`door_visibility.csv`, all 12 agents, 360 new-shortcut runs).
  - The robot sees a door only from its own cell or a neighbouring one. In every run, the closest
    the robot comes to the opened door after the change is 2 cells (grid distance), so no agent
    ever sees it open. None recovers (NR 10/10 everywhere).
  - All 12 agents keep the same old route, with the same excess in every new-shortcut scenario
    (relative excess 0.5 / 2.0 / 0.22).
  - **The map-based planners never even stood next to the closed door in Phase 1** (0 of 30 runs
    each for A\* replanning, LSS-LRTA\*, MCTS and pure Monte Carlo): their map said it was closed,
    so they planned around it from the start.
  - **LRTA\*, the ADP versions and Q-learning met it closed in Phase 1** (30 of 30 runs each) and
    then learned to avoid it.
  - Either way, the change happens where no agent looks. Local observation plus a confident belief
    hides an improvement from every method in this study, model-based, model-free and
    planning-based alike.

**Caveats (say these with the message):**
- **Equal episodes, not equal computation.** Every agent gets the same number of episodes, but a
  step costs very different time (figure 6, timing runs; ranges are over the 6 scenarios).
  - **MCTS and pure Monte Carlo:** median 16–40 ms per step (1000 simulations per move).
  - **ADP:** median 12–15 µs, but its mean is 220–3000× larger (2.8–40 ms) because value iteration
    reruns.
  - **The rest:** A\* replanning, LRTA\*, LSS-LRTA\* and Q-learning stay below 17 µs on average.
  - The plan's equal-computation comparison is not made.
- **The map is an information advantage, not a better learner.** The map-based agents' fast
  recovery comes from being given the layout; A\* replanning learns nothing but door states.
- **The tree search adds nothing measurable here.** MCTS and pure Monte Carlo (its base, same
  simulations without a tree) are identical on the five paired metrics in every scenario (all
  paired differences 0). Only their time per step differs a little.
  - These are p = 0 scenarios, where the slip model the tree search plans with never comes into
    play.
  - The hypotheses that would test it (H2 with slips, H5 with repeated changes) have no runs yet.
- **H1 is mixed** (Member 1's hypothesis; section "Hypothesis H1").
  - LSS-LRTA\* needs fewer trips than LRTA\* in 8 of 9 testable comparisons (not k = 10 on map 3:
    4 vs 4).
  - Fewer trips with larger k holds on all 3 blocked-route maps. More time per decision with larger
    k holds in only 1 of 6 scenarios.
  - The grid-distance start beats the zero start on maps 1 and 2 but not on map 3, where the zero
    start recovers in 0 episodes and the grid start in 4.
- **H3 holds on map 2 only, in episodes** (door-memory 2 vs plain 5; map 1: 4 vs 3; map 3: 4 vs 4).
  In steps to recover (a), door-memory ADP beats plain ADP on all three maps (−1431 / −3934 / −1358
  steps), because plain ADP's few bad episodes are very long.
- **H4 is untested.** No agent came next to the opened door (see above). The recovery comparisons
  are about blocked routes only.
- **Few distinct runs.** At p = 0 the seeds differ only through τ.
  - The ADP comparisons rest on 2–4 distinct run pairs (map 3: up to 10).
  - Member 1's agents are deterministic and give one distinct run per cell (d = 1).
  - The CIs are far narrower than the real uncertainty.

## Outputs
All in `results/core_eval/analysis/`; every figure has the CSV of the numbers drawn in it.

| File | What it holds |
|---|---|
| `table_stats.csv` | mean, 95% t-CI, std, min, max and n_distinct per agent × scenario × metric |
| `table_paired_vs_plain.csv` | per-seed differences against plain ADP, t and bootstrap CIs |
| `families.csv` | each algorithm family (`analysis/families.py`): its agents, its base, status (ok / partial / skipped) |
| `table_paired_vs_family_base.csv` | the same paired statistics, each method against its own base (LRTA\*/LSS-LRTA\* − A\* replanning, MCTS − pure MC, ADP versions − Q-learning) |
| `table_family_summary.csv` | per family, scenario and agent: own mean, CI, d, NR next to the paired difference to the base |
| `hypotheses_h1.csv`, `hypotheses_h1_k.csv` | H1 (Member 1): LSS-LRTA\* vs LRTA\*, grid vs zero start; trips and time against k |
| `hypotheses_h3.csv`, `hypotheses_h4.csv`, `hypotheses.md` | H3 and H4 (ADP versions and Q-learning), tested as written; `hypotheses.md` also has H1 |
| `door_visibility.csv` | why no agent finds the new shortcut (door seen / bumped / closest approach), all 12 agents |
| `fig1_change_window_main.png`, `fig1_change_window_all.png` + `.csv` | episode cost around the change |
| `fig2_relative_excess.png` + `.csv` | Phase-2 relative excess cost |
| `fig3_first_episode_cost.png` + `.csv` | first Phase-2 episode cost, with the oracle |
| `fig4_recovery.png` + `table_recovery.csv` | recovery (a) steps and (b) episodes, NR shown as such |
| `fig5_tradeoff.png` + `.csv` | Phase-1 learning cost vs Phase-2 relative excess |
| `fig6_latency.png` + `.csv` | computation time per step, from the `--timing` runs (`results/core_eval_timing`) |
| `fig6_latency_detailed.png` + `.csv` | the same from the detailed-logging runs (box plots), for comparison |
| `table_latency_timing_vs_detailed.csv` | the same latency statistics from both experiments, with ratios |
| `timing_consistency.csv`, `timing_differences.csv` | timing runs vs detailed runs: what was compared, every difference (none; the platform field is counted separately) |

## Key results (core_eval, p = 0)
Logged results from the 720 evaluation runs (12 agents × 6 scenarios × 10 seeds); details and
caveats in the sections below. The 12-agent results first, then the ADP / Q-learning results,
which are unchanged by the rebuild (every one of their rows is byte-identical).
- **Agents given the map recover from a blocked route within about one episode.** A\* replanning, LSS-LRTA\*
  k = 100, MCTS and pure Monte Carlo need 1 / 1 / 0 episodes, with relative excess ≤ 0.007.
  The learners need 1–30 (recency ADP 1 / 1 / 3, Q-learning 17 / 26 / 30).
- **H1 is mixed** (section "Hypothesis H1").
  - LSS-LRTA\* beats LRTA\* in 8 of 9 testable comparisons.
  - Larger k means fewer trips on all 3 maps, but more time per decision in only 1 of 6
    scenarios.
  - Grid-distance start beats zero start on maps 1 and 2, not on map 3.
- **Each method vs its base:**
  - no LRTA\*/LSS-LRTA\* variant beats A\* replanning (all differences ≥ 0; LSS-LRTA\* k = 100
    equals it);
  - MCTS equals pure Monte Carlo on all five paired metrics in all 6 scenarios.
- **No agent of the 12 finds the new shortcut:** closest approach 2 cells in all 360 runs, so the
  opened door is never seen.
- **H3 holds on 1 of 3 blocked-route maps** (map 2: door-memory ADP recovers in 2 episodes vs
  plain ADP's 5, in 10/10 seeds; map 1: 4 vs 3; map 3: 4 vs 4).
- **H4 is untested:** no agent ever comes next to the opened door, so no agent finds the
  shortcut. The step logs show why (see "Why no agent finds the shortcut").
- **Recency-weighted ADP adapts fastest** to a blocked route on every map (1 / 1 / 3 episodes;
  116 / 138 / 178 steps). Q-learning is slowest in episodes (17 / 26 / 30).
- **Plain ADP's first episode after a blocked route times out in all 30 runs.** Its costs are
  therefore lower bounds, and comparisons against it are conservative where the other agent does
  better.
- **ADP levels off in Phase 1 after 2.9–4.4× fewer environment steps than Q-learning.** In the
  `--timing` runs an ADP step's median time is 12–15 µs, but its mean is 220–3000× larger,
  because value iteration reruns. A Q-learning step takes 4–10 µs at the median, mean and 95th
  percentile alike.
- **The timing runs behaved exactly like the detailed runs.** All 720 runs, 224,424 episode rows:
  0 differences outside the timing columns (see the consistency check). The 100 MCTS / pure MC
  runs whose detailed and timing versions ran on different platforms (macOS / Windows) are counted
  separately; the platform is not a behaviour field.
- **Most CIs rest on few distinct runs** (often 1–4 of 10 seeds), because runs at p = 0 are
  deterministic and differ only through τ.

## Honesty statement (first written before the analysis code was run; updated after step 4)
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
    and the Phase-1 levelled-off steps and total cost. Latency is not in this table: it comes
    from the timing runs (`fig6_latency.csv`), so there is only one set of latency numbers.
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

## Paired comparisons against plain ADP (results)
From `table_paired_vs_plain.csv`, blocked routes: per-seed differences agent − plain ADP
(negative = better than plain ADP). They show the mean difference, the 95% t-CI, and the number
of distinct (agent, plain) run pairs. Bootstrap CIs agree with the t-CIs to the shown precision.
New-shortcut differences are exactly 0 for every agent and metric, because all agents behave
identically there.

| Map | Agent | Relative excess: mean diff (95% t-CI) | Recovery (a) steps at 10%: mean diff (95% t-CI) | Distinct pairs |
|---|---|---|---|---|
| map 1 | door-memory ADP | −0.728 (−0.729, −0.727) | −1430 | 4 |
| | recency ADP | −0.926 (−0.927, −0.926) | −1700 | 4 |
| | Q-learning | −0.693 (−0.693, −0.692) | −1140 | 4 |
| map 2 | door-memory ADP | −1.02 (−1.02, −1.02) | −3930 (−3940, −3930) | 4 |
| | recency ADP | −1.16 (−1.16, −1.16) | −4360 | 4 |
| | Q-learning | −0.255 (−0.256, −0.255) | −908 | 4 |
| map 3 | door-memory ADP | −0.387 (−0.397, −0.376) | −1360 (−1390, −1320) | 10 |
| | recency ADP | −0.508 (−0.519, −0.498) | −1660 (−1690, −1620) | 10 |
| | Q-learning | **+0.151** (0.140, 0.162) | **+735** (700, 769) | 10 |

How to read it:
- Where no interval is given, the CI collapses to the mean (zero width): the differences are the
  same in every seed. Maps 1 and 2 have only 4 distinct pairs, so their intervals are far too
  narrow to stand for real uncertainty (flagged in the CSV). Only map 3 has 10 distinct pairs.
- Plain ADP's costs are lower bounds (timeouts). So every negative difference understates the
  advantage, and the two positive ones (Q-learning on map 3) may overstate the disadvantage.
- **In steps (a), door-memory ADP beats plain ADP on all three maps**, by 1360–3930 steps. That
  includes maps 1 and 3, where H3, which is defined in episodes (b), does not hold. H3's verdict
  stands as tested. The difference arises because plain ADP's few bad episodes are very long
  (timeouts), which an episode count does not see.

## Families: each method against its own base (analysis/families.py)
The team plan (section 5) compares "each algorithm vs its base version". The table above compares
every agent with plain ADP only. `analysis/families.py` defines one family per member, and the
analysis and the dashboard both use it:

| Family | Member | Methods (registry names) | Base | Own hypotheses |
|---|---|---|---|---|
| member1 | Jimil Patel | `lrta`, `lss_lrta` (every search-space size) | `astar_replan` | H1 |
| member2 | Shrishail Patil | `mcts` | `pure_mc` | none (H2, H5 are cross-member) |
| member3 | Vaenkatakrishnan Srinivasan | `adp_plain`, `adp_door_memory`, `adp_recency` | `qlearning_plain` | H3, H4 |

- **Registry names, not labels.** A family takes every config entry whose `agent` is one of its
  methods, so all LSS-LRTA* sizes (one label each) belong to member 1's family.
  - The base must be exactly one configuration; two labels for the base is an error.
- **Status per experiment** (`families.csv`):
  - *ok*: the base and every method ran;
  - *partial*: the base and some methods ran, and the note names the missing ones;
  - *skipped*: the base or all methods are missing ("not run yet"), so no comparison is made and
    the command prints the family.
  - Agents in no family (e.g. `qlearning_door_memory`) are listed as *outside*, never dropped.
  - In `core_eval`, all three families are *ok* since all 12 agents ran (2026-12-09); before
    that, members 1 and 2 were *skipped*.
- **Statistics:** exactly those of `table_paired_vs_plain.csv`, from the same function
  (`tables.paired_rows` with `base` = the family's base). The per-seed difference is method − base.
  Recovery differences use only seeds where both recovered. The table has two extra columns,
  `family` and `member`; a test checks the rest is identical to calling `paired_rows` directly.
- Adding the two new files left every earlier output byte-identical (checked with `git status`
  after the rebuild; the timing check still gives 0 differences).

**Member 3 results, blocked routes** (`table_paired_vs_family_base.csv`; ADP version −
Q-learning; negative = better than Q-learning). These show the mean difference and the 95% t-CI.
Where no interval is given, the CI has zero width.

| Map | Agent | Relative excess | Recovery (b) episodes at 10% | Recovery (a) steps at 10% | Distinct pairs |
|---|---|---|---|---|---|
| map 1 | plain ADP | **+0.693** (0.692, 0.693) | −14 | **+1143** | 4 |
| | door-memory ADP | −0.036 (−0.037, −0.034) | −13 | −288 (−289, −287) | 2 |
| | recency ADP | −0.234 (−0.235, −0.233) | −16 | −560 (−561, −559) | 4 |
| map 2 | plain ADP | **+0.255** (0.255, 0.256) | −21 | **+908** | 4 |
| | door-memory ADP | −0.766 (−0.767, −0.766) | −24 | −3026 (−3027, −3025) | 4 |
| | recency ADP | −0.903 (−0.903, −0.902) | −25 | −3454 (−3454, −3453) | 4 |
| map 3 | plain ADP | −0.151 (−0.162, −0.140) | −26 | −735 (−769, −700) | 10 |
| | door-memory ADP | −0.537 (−0.538, −0.536) | −26 | −2093 (−2095, −2091) | 4 |
| | recency ADP | −0.659 (−0.660, −0.659) | −27 | −2394 (−2395, −2393) | 4 |

New shortcut: every difference is exactly 0 (all agents keep their old route), and recovery has no
seed where both recovered (none does).

What it shows (facts of the logged runs):
- **Every ADP version recovers in fewer episodes than Q-learning on every map**, 13–27 fewer
  (recovery (b): Q-learning needs 17 / 26 / 30).
- **Door-memory and recency ADP beat Q-learning on every map in excess cost and in steps (a).**
  On map 1 door-memory's lead in relative excess is small (−0.036), on 2 distinct pairs.
- **Plain ADP is worse than Q-learning on maps 1 and 2** in relative excess and steps, and better on
  map 3, although it recovers in fewer episodes on all three. Its few bad episodes are long (the
  first one times out at 900 steps on every map), which an episode count does not see. Why map 3
  differs was not analysed.
- **First episode after the change:** door-memory ADP costs more than Q-learning on every map
  (+144 / +149 / +386); recency ADP is about equal on maps 1 and 3 (−2.8, −1.8) and cheaper on map 2
  (−305).

How to read it:
- **The lower-bound direction flips compared with the vs-plain table.** Plain ADP is now the
  method, not the base. Its logged costs are lower bounds (its first Phase-2 episode timed out in
  all 30 blocked-route runs), so the true plain − Q difference is at least the logged one.
  - Positive differences (maps 1, 2) understate how much worse plain ADP is.
  - The negative one (map 3) may overstate its advantage.
  - Recovery (b) is exact either way.
  - No other agent timed out in Phase 2, so the other rows are not affected.
- **Q-learning has 1 distinct run per scenario**, so the distinct pairs equal the ADP version's
  distinct runs (2–10). The intervals of maps 1 and 2 and most of map 3 are far too narrow to stand
  for real uncertainty (flagged in the CSV).
- **Equal environment experience, not equal computation.** Both agents get the same episodes, but
  ADP's mean computation per step is 220–3000× its median because of value-iteration reruns (figure 6),
  while Q-learning stays below 10 µs. The plan's equal-computation comparison is not made here.

**Member 1 results, blocked routes** (`table_paired_vs_family_base.csv`; method − A\* replanning;
positive = worse than A\* replanning). Every seed gives the same difference (d = 1: Member 1's
agents are deterministic), so there are no intervals.

| Map | Agent | Relative excess | Recovery (b) episodes | Recovery (a) steps | First-episode cost |
|---|---|---|---|---|---|
| map 1 | LRTA\* (grid) | +0.014 | +2 | +62 | 0 |
| | LRTA\* (zero) | +0.038 | +16 | +356 | 0 |
| | LSS-LRTA\* k = 10 / 30 / 100 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| map 2 | LRTA\* (grid) | +0.139 | +10 | +868 | +52 |
| | LRTA\* (zero) | +0.152 | +20 | +1274 | +18 |
| | LSS-LRTA\* k = 10 | +0.024 | +4 | +238 | +32 |
| | LSS-LRTA\* k = 30 | +0.006 | +2 | +100 | +16 |
| | LSS-LRTA\* k = 100 | 0 | 0 | 0 | 0 |
| map 3 | LRTA\* (grid) | +0.155 | +4 | +578 | +316 |
| | LRTA\* (zero) | +0.088 | 0 | 0 | 0 |
| | LSS-LRTA\* k = 10 | +0.013 | +4 | +124 | 0 |
| | LSS-LRTA\* k = 30 | +0.004 | +2 | +38 | 0 |
| | LSS-LRTA\* k = 100 | 0 | 0 | 0 | 0 |

- **No variant beats A\* replanning** on any of these metrics; LSS-LRTA\* k = 100 equals it
  everywhere. A larger search space moves LSS-LRTA\* towards A\* replanning on maps 2 and 3; on
  map 1 every size already equals it.
- **Map 3 reverses the start estimates:** LRTA\* with the zero start recovers at once (0 episodes,
  first episode at the oracle cost), and the grid-distance start pays +316 in its first episode.
  This is consistent with `member1_notes.md`'s observation that "the dead ends on map 3 make
  Manhattan distance a poor guide" (A\* with it expands 41 cells there, against 48 with h = 0).
  No experiment here isolates the cause.
- New shortcut: every difference is exactly 0. All six agents keep the same route and none
  recovers.

**Member 2 results** (MCTS − pure Monte Carlo). Every paired difference on all five paired
metrics is exactly 0, in all 6 scenarios. That holds on maps 1 and 3 too, where the 10 seeds give
10 distinct run pairs (their trajectories differ, their costs do not).
- With p = 0 and 1000 simulations per move, the tree adds nothing measurable over the same
  simulations without one. Both behave like A\* replanning on blocked routes (1 / 1 / 0
  episodes).
- The plan's MCTS hypotheses need slips (H2) or repeated changes (H5), and neither has runs yet.

Tests: `tests/test_analysis_families.py` covers resolution (ok, partial, skipped, several LSS-LRTA*
sizes in one family, a two-label base as an error, agents outside every family) and the paired rows
(method − family base by hand: 3 − 2 = +1; −1, 0, +1 → mean 0, s = 1). It also checks that the
rows equal `paired_rows` plus the two family columns.

`table_family_summary.csv` puts each agent's own statistics (mean, CI, d, NR, first episodes that
timed out) next to these differences. The Per-member dashboard page shows it.

### Summary for the paper (families)
Each method is compared with its own base version, paired by seed.
- **Member 1:** no LRTA\* or LSS-LRTA\* variant improved on A\* replanning after a blocked route.
  LSS-LRTA\* with k = 100 matched it exactly; smaller search spaces and LRTA\* needed up to 20 more
  episodes to recover.
- **Member 2:** MCTS and pure Monte Carlo gave identical costs and recovery in every scenario.
- **Member 3:** after a blocked route, all three
ADP versions recovered in 13–27 fewer episodes than Q-learning, their model-free base, on every map.
Door-memory and recency-weighted ADP also paid less excess cost and needed fewer steps to recover
on every map. Plain ADP paid more than Q-learning on two of three maps (relative excess +0.69 and
+0.26). Those are lower bounds, because its first episode after the change timed out. The
comparison is at equal environment experience; per step, ADP computes far more than Q-learning.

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

**H4, result: untested.** In all 120 new-shortcut runs (4 agents × 3 maps × 10 seeds) no agent
observed the opened door in Phase 2, so none used it. Every agent kept its old route for all 100
Phase-2 episodes, and none recovered. H4's condition, "after seeing it", never arose. The data
therefore neither confirm nor refute H4. What they do show: none of the four agents discovers a
shortcut it cannot see.
*(Edited by Vaenkatakrishnan Srinivasan, 2026-12-13: the run count read "60"; 4 agents × 3 maps ×
10 seeds is 120, as `hypotheses_h4.csv` shows (12 rows of 10 seeds). Nothing else changed.)*
- **Threshold for the door-memory part** (confirmed by the owner): "uses it soon" in at least 8 of
  10 seeds, the same as H3. It was not applied here, because no run saw the door.

**Why no agent finds the shortcut: evidence from the step logs** (`analysis/door_check.py`,
output `door_visibility.csv`, one row per new-shortcut run). Every number below is identical in
all 10 seeds of each agent and map. Phase 1 is deterministic at p = 0, and Phase 2 is a single
distinct run per cell.

| Map (door) | Agent | Episodes next to the closed door | Bumps into it (episodes) | Closest approach in Phase 2: moves (grid distance) |
|---|---|---|---|---|
| map 1 (A) | plain ADP | 1 (ep. 2) | 1 (2) | 6 (3) |
| | door-memory ADP | 2 (ep. 2, 6) | 2 (2, 6) | 6 (3) |
| | recency ADP | 1 (ep. 2) | 1 (2) | 6 (3) |
| | Q-learning | 7 (ep. 2–35) | 7 (2, 6, 11, 16, 21, 25, 35) | 6 (3) |
| map 2 (B) | plain ADP | 3 (ep. 1–3) | 5 (1, 2, 3) | 3 (3) |
| | door-memory ADP | 2 (ep. 1, 3) | 2 (1, 3) | 3 (3) |
| | recency ADP | 3 (ep. 1–3) | 5 (1, 2, 3) | 3 (3) |
| | Q-learning | 10 (ep. 1–24) | 11 (1, 3, 4, 5, 8, 11, 14, 18, 21, 24) | 3 (3) |
| map 3 (B) | plain ADP | 1 (ep. 0) | 1 (0) | 2 (2) |
| | door-memory ADP | 2 (ep. 0, 1) | 2 (0, 1) | 2 (2) |
| | recency ADP | 1 (ep. 0) | 1 (0) | 2 (2) |
| | Q-learning | 5 (ep. 0–9) | 5 (0, 4, 5, 6, 9) | 2 (2) |

"Moves" is the fewest moves from any cell visited in Phase 2 to the door cell on the true map.
"Grid distance" is |Δrow| + |Δcol|. The robot sees only doors next to it (distance 1).

What this shows:
1. **Every agent found the door closed early in Phase 1 and stopped going there.** Each agent
   was next to the door and bumped into it, but only in the first few episodes: by episode 6 for
   the ADP versions and by episode 35 for Q-learning. It never came back in the remaining Phase-1
   episodes or the 0–20 pre-change episodes.
   - The ADP versions bumped 1–5 times. That fits N_e = 1: each state–action pair into the door
     is tried about once, after which the model records "blocked" with certainty and the
     exploration function no longer treats it optimistically.
   - The exact count depends on how many distinct states lead into the door, which was not
     analysed further.
   - Q-learning, which has no model, bumped 5–11 times before its Q-values steered it away.
2. **After the change no agent came within sight of the door.** Their routes pass 6, 3 and 2 moves
   from it on maps 1, 2 and 3 (grid distance 3, 3, 2). On maps 1 and 2 the closest cell is the
   start S itself.
   - Since observations are local, an agent can learn that the door opened only by walking next
     to it. Nothing in what it has learned makes that worthwhile: in every learned model or
     Q-table the door is blocked.
   - So the change is invisible to every agent on these maps. That is the plan's own remark on H4
     ("the exploration function stops after N_e tries"), now backed by the logs.
3. **This also explains why door memory cannot help here.** Its state stores the *last-seen*
   status of each door. Door B was last seen closed (in Phase 1) and is never seen again, so the
   door-memory state stays in the "closed" part of the model. Separating old and new experience
   requires new experience of the door, and the agent gets none.

Possible follow-ups (team decision, not done): a new-shortcut test where the opened door is next
to the old route, so the change can be seen; or a larger N_e or a periodic exploration bonus.
Either is a design change, not a fix.

Tests: `tests/test_analysis_hypotheses.py`. They cover the 8/10 threshold, each edge case being
recorded, blocked-route-only H3 rows, H4 counts with the 5-episode limit (a gap of 5 counts as
soon, 6 as late), the untested / holds / does-not-hold verdicts, and the generated markdown.

### Summary for the paper (hypotheses)
H3 was partly supported. After a blocked route, door-memory ADP recovered (5 consecutive episodes
within 10% of the oracle) in 2 episodes against plain ADP's 5 on map 2, in all 10 seeds. On map 1
it was slower (4 vs 3), and on map 3 equal (4 vs 4). H3 holds on 1 of 3 maps. Recency-weighted
ADP recovered fastest on every map (1, 1, 3 episodes), and Q-learning slowest (17, 26, 30). H4
could not be tested: in no new-shortcut run did any agent come next to the opened door, so no
agent ever discovered the shortcut, and all four kept their old route. The step logs show why.
Every agent bumped into the closed door in its first few Phase-1 episodes (ADP 1–5 times, by
episode 6; Q-learning 5–11 times, by episode 35) and never returned. After the change, their
routes passed 2–6 moves from the door, while the robot sees only doors next to it. With local
observations and N_e = 1, a door learned to be closed is never re-checked. The change is therefore
invisible to all four agents, including door-memory ADP, whose memory of the door stays "closed".

## Hypothesis H1 (analysis/hypotheses.py)
H1 is Member 1's hypothesis (Jimil Patel). The analysis code was written by Vaenkatakrishnan
Srinivasan (analysis owner) on 2026-12-09, from Member 1's `core_eval` entries
(`lrta_manhattan`, `lrta_zero`, `lss_lrta_k10/k30/k100`; k = 1 is identical to `lrta_manhattan`,
see `member1_notes.md`). For Jimil to confirm.

**Statement (team plan, section 5, word for word):** "After a change, LSS-LRTA\* returns within 10%
of oracle cost in fewer trips than LRTA\*; larger search spaces need fewer trips but more time per
decision; grid-distance start beats zero."

**How it is tested.** "Trips to return within 10% of oracle cost" = recovery (b) at θ = 10%
(episodes until 5 consecutive episodes within 10% of the oracle), the same measure as H3. "After a
change" = all 6 scenarios. Three parts, each reported separately:
- **H1a, LSS-LRTA\* vs LRTA\*:** each LSS-LRTA\* size against LRTA\* with the same grid-distance
  start (`lrta_manhattan`). Per seed: *pass* if LSS-LRTA\* needs strictly fewer episodes. A tie is
  not "fewer". If LSS-LRTA\* recovered and LRTA\* did not, the seed passes; if LSS-LRTA\* did not
  recover, it fails. If neither recovered, the seed is counted as "condition does not arise".
  A comparison **holds** on a scenario if ≥ 8 of the 10 seeds pass. It is **untested** if no seed
  has the condition.
- **H1b, larger search spaces:** k = 1 (`lrta_manhattan`), 10, 30, 100, per scenario.
  - **Fewer trips:** the recovery-(b) mean over recovered seeds must not increase with k. More
    not-recovered seeds counts as more trips; equal means do not break the order.
  - **More time per decision:** the **pooled mean** seconds per decision from the `--timing` runs
    must increase with k. Median and 95th percentile are shown next to it.
  - Every place where the order breaks is named (e.g. "k = 100 vs k = 30").
- **H1c, grid-distance vs zero start:** `lrta_manhattan` vs `lrta_zero`, using the same seed rule as
  H1a. Phase-1 learning cost of both is reported as context, not as part of the verdict.

**Rules fixed after a first look at the logged data (honesty record).** H1 states no threshold
and does not say which latency statistic is "time per decision". Both rules were fixed on
2026-12-09, **after a first look at the logged data**, as the H3 edge-case rules were:
1. **≥ 8 of 10 seeds.** H1 states no threshold, so we reuse the ≥ 8 of 10 bar of H3/H4 for
   consistency.
2. **Pooled mean latency** for "time per decision". The mean includes the planning steps; the
   median of A\* replanning and LSS-LRTA\* is about 1 µs because most steps only follow a planned
   path.

What had been seen when the rules were fixed:
- `member1_notes.md`'s latency table: means 4.7 / 11.1 / 12.2 / 11.1 µs for k = 1 / 10 / 30 / 100,
  so k = 100 was already known not to be slower than k = 30;
- its single-seed recovery episodes on map 2 (11 / 5 / 3 / 1);
- the earlier observation (honesty statement above) that recovery (b) is the same in all 10 seeds
  of every agent × scenario cell.

The per-seed H1 outcomes had not been computed. The rules were not changed after the H1 code ran.

**Consequence of identical seeds.** Member 1's agents are deterministic and there are no slips, so
recovery (b) has one value per cell (d = 1). The ≥ 8 of 10 rule is therefore effectively
all-or-nothing here: every comparison is 10/10 or 0/10.

Output:
- `hypotheses_h1.csv`: H1a and H1c, one row per scenario and comparison, with the per-seed
  outcomes;
- `hypotheses_h1_k.csv`: H1b, one row per scenario;
- the "## H1" section of `hypotheses.md`, generated from the two CSVs.

Tests: `tests/test_analysis_h1.py` (every edge case, the k ordering with a named break, latency
rows, the markdown).

**Results** (`hypotheses_h1.csv`, `hypotheses_h1_k.csv`, `hypotheses.md`; rebuilt 2026-12-09).
Recovery (b) at 10%, episodes, maps 1 / 2 / 3, blocked route (identical in all 10 seeds):

| Agent | k | Map 1 | Map 2 | Map 3 | Mean µs per decision (map 1 / 2 / 3, blocked route) |
|---|---|---|---|---|---|
| LRTA\* (grid distance) | 1 | 3 | 11 | 4 | 5.5 / 4.6 / 4.6 |
| LSS-LRTA\* | 10 | 1 | 5 | 4 | 12.5 / 11.2 / 9.5 |
| LSS-LRTA\* | 30 | 1 | 3 | 2 | 16.4 / 9.5 / 8.7 |
| LSS-LRTA\* | 100 | 1 | 1 | 0 | 16.1 / 9.6 / 7.7 |
| LRTA\* (zero) | 1 | 17 | 21 | 0 | |

- **H1a (LSS-LRTA\* needs fewer trips than LRTA\*): holds in 8 of 9 testable comparisons.**
  - Holds for every size on maps 1 and 2, and for k = 30 and 100 on map 3.
  - Does not hold for k = 10 on map 3, a tie: 4 vs 4 episodes in all 10 seeds.
- **H1b, trips: holds on all 3 blocked-route maps.** Trips never increase with k (map 3:
  4, 4, 2, 0 has a tie between k = 1 and k = 10).
- **H1b, time per decision: holds in 1 of 6 scenarios** (map 1 new shortcut).
  - The step from k = 1 to k = 10 increases the pooled mean time per decision in every scenario.
  - Beyond k = 10 it does not keep rising: it falls at least once in 5 of 6 scenarios (e.g. map 2
    blocked route: 11.2 µs at k = 10, 9.5 at k = 30).
  - The median stays at about 1 µs for every size (most steps only follow a planned path).
  - A likely reason is that a larger search plans further ahead and so plans less often. How
    often each agent planned is not logged, so this is not measured.
- **H1c (grid-distance start beats zero): holds in 2 of 3 testable comparisons.**
  - Map 1: 3 vs 17 episodes; map 2: 11 vs 21.
  - **Map 3 goes the other way:** the zero start recovers in 0 episodes, the grid start in 4.
- **Untested in every new-shortcut scenario** (9 H1a and 3 H1c comparisons): no agent recovered,
  because no agent ever sees the opened door.

**Summary for the paper (H1).** A larger local search space helped LRTA\*-style learning recover
from a blocked route: LSS-LRTA\* needed fewer episodes than LRTA\* in 8 of 9 comparisons, and fewer
with no increase of k ever needing more. On the time side, mean time per decision rose from k = 1
to k = 10 in every scenario, but not consistently beyond (it fell at least once in 5 of 6). The
grid-distance start was better than the zero start on two maps and worse on the dead-end map.
Both H1 rules were fixed after a first look at the data (above). Member 1's agents are
deterministic, so every verdict rests on one distinct run per cell.

## Figures 1–3 (analysis/plots.py)
Each figure is written as a PNG next to the CSV of exactly the numbers drawn in it (its table
view). Reruns give byte-identical PNGs and CSVs.

**Conventions, the same in every figure** (12 agents since 2026-12-09):
- **Colour:** one hue per family, a shade per agent (Member 1 blues, Member 2 oranges, Member 3
  magentas). The base is darkest and dashed (details and measured separation in "Limitations and
  open items").
- **Other cues:** every agent has its own marker. Every figure has a legend or names on the axis,
  and a CSV.
- **Statistics:** means carry 95% t-CIs. Values cut off by the 900-step limit are marked as lower
  bounds (hatched bars; an × on a line).
- **Bar charts (figures 2–4):** horizontal. Agents run down the y-axis in config order, grouped by
  family. **d = n_distinct**, and NR k/n where it applies, are printed in a column to the right of
  each panel, one line per agent, so the labels can never overlap.

**Figure 1, `fig1_change_window_main.png` (map 2, blocked route) and `fig1_change_window_all.png`
(all six scenarios).**
- What it shows: episode cost from 20 episodes before the change to Phase-2 episode 29, one line
  per agent (mean over the 10 seeds with the CI band), and the oracle as a dashed step.
- The main figure has one panel per family (ADP versions vs Q-learning; LRTA\*/LSS-LRTA\* vs A\*
  replanning; MCTS vs pure Monte Carlo) on a shared y-axis, so 12 lines never share one panel.
  The all-scenarios version keeps all 12 lines per panel (appendix).
- Log y-axis only when the drawn costs span more than 10× (the blocked routes, about 12 to 900).
  The new-shortcut panels are linear from 0.
- A panel where all agents' means coincide says "all agents identical: lines overlap" (the three
  new-shortcut panels), so a single visible line is not mistaken for missing agents.
- The CI bands are mostly invisible because the seeds give near-identical runs (n_distinct in
  the CSV).
- Main figure, as drawn:
  - **ADP panel:** after the change plain ADP times out in Phase-2 episodes 0–4, then follows the
    new route at oracle cost. Door-memory and recency ADP spike in episode 0 and are at oracle
    cost by episodes 2 and 1. Q-learning stays well above the oracle for about 25 episodes.
  - **Member 1 panel:** A\* replanning and LSS-LRTA\* k = 100 are at the oracle from episode 1.
    LRTA\* (both starts) takes 11 and 21 episodes.
  - **Member 2 panel:** MCTS and pure Monte Carlo coincide ("all agents identical").

**Figure 2, `fig2_relative_excess.png`.** Phase-2 relative excess (excess / (oracle cost after
the change × 100 episodes)), one panel per scenario (rows = test, columns = map), the same x-axis
in every panel. Plain ADP's blocked-route bars are hatched: some of its Phase-2 episodes timed
out, so these are lower bounds.

**Figure 3, `fig3_first_episode_cost.png`.** Cost of the first episode after the change, with the
oracle cost after the change as a dashed line, one panel per scenario. Each panel has its own
x-axis: the blocked-route costs reach about 900, while the new-shortcut costs are 18–22. Plain
ADP's blocked-route bars are hatched, because that episode timed out in all 30 runs.

Change made while building the figures:
- **`mean_ci`: the mean of identical values is now that value itself** (step 3's version set
  the spread to 0 but kept the computed mean, which differed in the last bit, e.g.
  0.6881250000000001, and gave an interval inverted by 1e-16). A test with two such values from
  `core_eval` covers it. The tables are unchanged at 10 significant digits.
- **The loader keeps per-episode success in the change window** (`window_success`), so figure 1
  can mark timeouts.

Tests: `tests/test_analysis_plots.py` and `tests/test_analysis_palette.py`. They check the family
shades and the caps (no invented colour), the measured colour separation, that no two d-labels
overlap, the change
window means and timeout counts, the refusal of differing oracle costs across seeds, the bar
data's lower-bound and distinct counts, and that every figure file is written.

## Figures 4–6 (analysis/plots.py)

**Figure 4, `fig4_recovery.png` + `table_recovery.csv`.** Recovery at θ = 10%:
(b) episodes until 5 consecutive episodes are within 10% of the oracle (top row), and (a) steps
until the final near-optimal stretch (bottom two rows), each for both tests. Columns are the
maps; the x-axis is shared within a measure.
- Bars are the mean over the **recovered** seeds, with t-CI. The column on the right gives the
  mean, d = distinct runs and NR k/n.
- **"Not recovered" is never drawn as a number.** A seed that never recovered within the 100
  Phase-2 episodes gets a grey hatched bar to the end of the axis, labelled "NR k/n →"; the
  legend says the bar length is not a value.
  - For (b), not recovered means the true value is above 95: recovery k needs episodes k … k+4
    inside the 100 episodes, so k ≤ 95. The table writes this in `censored_above`.
  - `table_recovery.csv` has all three thresholds (5, 10, 20%) for both measures.
- As drawn: on the blocked route, recency ADP needs the fewest steps on every map (116 / 138 /
  178), then door-memory ADP (388 / 566 / 479). Plain ADP needs 1819 / 4500 / 1837 and
  Q-learning 676 / 3592 / 2572. Every new-shortcut cell is NR 10/10, for all 12 agents.
- The map-based agents need the fewest steps: A\* replanning, LSS-LRTA\* k = 100, MCTS and pure
  Monte Carlo 4 / 13 / 0. LRTA\* with the grid start needs 66 / 881 / 578.
- **Recovery (a) ranks plain ADP differently from (b).** On map 1, plain ADP's (b) of 3
  episodes beats door-memory's 4, yet its (a) of 1819 steps is about 4.7× door-memory's 388.
  Plain ADP's few bad episodes are very long (timeouts at 900 steps).

**Figure 5, `fig5_tradeoff.png` + `fig5_tradeoff.csv`.** One large marker per agent:
- x = Phase-1 learning cost (environment steps until levelled off);
- y = Phase-2 relative excess;
- small faint markers are the per-scenario means.
- **CI basis changed from the plan** (the plan said "CI over 60 runs"). The large markers are the
  mean of the 6 scenario means, which equals the mean of all 60 runs because each scenario has
  10 seeds, and their CI is a t-interval over the **6 scenario means** (df = 5).
  - Phase 1 is identical across seeds at p = 0, so the 60 runs hold only 6 distinct Phase-1
    values. A t-CI with n = 60 would count each scenario 10 times and be about 3× too narrow.
  - The CSV records the basis (`ci_basis`, `ci_units`).
- As drawn:

| Agent | Phase-1 steps to level (95% CI over scenarios) | Phase-2 rel. excess (95% CI over scenarios) |
|---|---|---|
| plain ADP | 814 (678–951) | ≥ 0.91 (0.23–1.58) |
| door-memory ADP | 1237 (1098–1376) | 0.55 (−0.20–1.31) |
| recency ADP | 814 (678–951) | 0.48 (−0.33–1.28) |
| Q-learning | 3600 (2562–4638) | 0.77 (0.09–1.46) |
| A\* replanning | 367 (290–444) | 0.46 (−0.36–1.28) |
| LRTA\* (grid distance) | 633 (370–896) | 0.51 (−0.28–1.29) |
| LRTA\* (zero start) | 1590 (1340–1840) | 0.50 (−0.29–1.29) |
| LSS-LRTA\* k = 10 | 383 (286–481) | 0.46 (−0.35–1.28) |
| LSS-LRTA\* k = 30 | 382 (284–480) | 0.46 (−0.36–1.28) |
| LSS-LRTA\* k = 100 | 367 (290–444) | 0.46 (−0.36–1.28) |
| MCTS | 367 (290–444) | 0.46 (−0.36–1.28) |
| pure Monte Carlo | 367 (290–444) | 0.46 (−0.36–1.28) |

- **With 12 agents** (2026-12-09):
  - The agents given the map level off in Phase 1 after the fewest steps: 367 for A\* replanning,
    LSS-LRTA\* k = 100, MCTS and pure Monte Carlo, the same value for all four.
  - LRTA\* with the zero start needs the most among them (1590).
  - Several agents sit on the same point, so the figure has no labels next to the markers; the
    legend names each marker.
  - The Phase-2 axis cannot rank them: every agent's interval over the scenarios spans about
    −0.36 to 1.3.
- **What it supports:** the model-based agents (ADP) level off after fewer environment steps
  than model-free Q-learning: 4.4× fewer for plain and recency ADP, 2.9× for door-memory ADP.
  That gap is clear, and the intervals do not overlap.
- **What it does not support on its own:** a ranking of Phase-2 excess. The y-intervals over
  scenarios overlap widely, because the new-shortcut scenarios (identical for every agent) and the
  blocked routes are pooled. The agent comparison belongs in the paired per-seed differences
  against plain ADP (`table_paired_vs_plain.csv`), per scenario.
- Door memory costs Phase-1 steps: 1237 against plain ADP's 814, because its state space is
  larger. Plain and recency ADP have identical Phase-1 costs (see the tuning notes).

**Figure 6, `fig6_latency.png` + `fig6_latency.csv`: from the `--timing` runs.** Phase-2
computation time per step (`total_step_time` = time in the agent's `act()` + `observe()`; MCTS
plans in `act()`, ADP in `observe()`, so both are counted). Log scale, one panel per scenario.
- **Why the timing runs:** detailed logging writes every step to disk during the run and adds
  about 15% wall time. `results/core_eval_timing` holds the same 720 runs with per-step logging
  off, and they behaved identically (see the consistency check below).
- The tick labels name the agents (short names); the legend explains only the four statistics.
- **What a timing run keeps** is not every step's time, only per run the number of Phase-2 steps
  nᵢ and that run's mean, median, 95th percentile and max. Over the 10 seeds of one agent and
  scenario:
  - mean, pooled exactly: Σ nᵢ · meanᵢ / Σ nᵢ (= total time / total steps);
  - max, pooled exactly: the largest of the per-run maxima;
  - median and 95th percentile **cannot** be pooled from per-run values. They are reported as
    the median over the seeds of each run's median (and p95), with the min–max across seeds
    drawn as a vertical bar. This was the owner's choice; the alternative, logging per-step
    times in timing runs, would change shared logging code and need another 1.5 h sweep.
- Markers per agent: ○ median, △ 95th percentile, ◇ mean, ▽ max.
- As measured (ranges over the 6 scenarios; the median's seed range in brackets):

| Agent | median | mean | 95th percentile | max |
|---|---|---|---|---|
| plain ADP | 12–14 µs (10–15) | 2.8–40 ms | 13–241 ms | 1.75 s |
| door-memory ADP | 13–15 µs (12–17) | 7.8–31 ms | 37–155 ms | 1.99 s |
| recency ADP | 13–15 µs (12–18) | 3.3–18 ms | 16–83 ms | 0.98 s |
| Q-learning | 4.4–6.3 µs (3.4–27) | 5.1–9.8 µs | 5.4–9.7 µs | 15 ms |
| A\* replanning | 1.0–1.2 µs (0.9–1.6) | 5.5–7.6 µs | 1.9–83 µs | 0.82 ms |
| LRTA\* (grid distance) | 4.0–4.9 µs (3.5–5.5) | 4.2–5.5 µs | 5.1–7.9 µs | 0.53 ms |
| LRTA\* (zero start) | 3.2–3.9 µs (3.0–5.6) | 3.5–4.4 µs | 4.3–5.5 µs | 0.56 ms |
| LSS-LRTA\* k = 10 | 1.1–1.3 µs (0.9–1.9) | 9.1–14 µs | 72–88 µs | 0.43 ms |
| LSS-LRTA\* k = 30 | 1.0–1.3 µs (0.9–4.7) | 8.7–16 µs | 2.9–200 µs | 1.4 ms |
| LSS-LRTA\* k = 100 | 0.95–1.2 µs (0.9–1.8) | 7.7–16 µs | 1.4–240 µs | 1.2 ms |
| MCTS | 16–36 ms (13–37) | 17–41 ms | 38–96 ms | 1.01 s |
| pure Monte Carlo | 17–40 ms (14–42) | 17–42 ms | 32–95 ms | 0.72 s |

(The first four rows are from the 4-agent build and unchanged: their rows are byte-identical.
Rows 5–12 added 2026-12-09 from the 12-agent rebuild; same timing machine for every agent, see
`member2_notes.md` and `member1_notes.md`.)
- **MCTS and pure Monte Carlo are the slowest per step,** with median and mean close together:
  every step runs 1000 simulations. A\* replanning and LSS-LRTA\* have a median of about 1 µs
  (most steps follow a planned path) and a mean 5–15× higher (the planning steps).
- **For ADP the mean is 220–3000× the median** (per scenario: plain 241–3000, door-memory
  571–2107, recency 224–1339; Q-learning 1–2). Most steps only look up the policy (about
  13 µs); a few steps rerun value iteration on the learned model, and those dominate the total.
  Q-learning has no planning step: its mean and median are close, and it is faster at every
  statistic shown.

**`fig6_latency_detailed.png` + `.csv`: the detailed-logging runs, for comparison.** The box
plots of the earlier figure 6, unchanged: all Phase-2 steps of the 10 seeds pooled, box 25th–75th
percentile, line median, whiskers 5th–95th, ◇ mean, • max. `table_latency_timing_vs_detailed.csv`
applies the timing-run statistics above to both experiments and gives the ratio detailed / timing
per agent and scenario (ranges over the 6 scenarios):

| Agent | mean | median | 95th percentile | max |
|---|---|---|---|---|
| plain ADP | 0.83–1.37 | 0.93–1.22 | 0.81–1.14 | 0.84–2.74 |
| door-memory ADP | 1.08–1.26 | 1.07–1.26 | 1.03–1.24 | 0.46–1.65 |
| recency ADP | 1.18–2.19 | 1.15–1.31 | 1.12–1.27 | 0.84–1.55 |
| Q-learning | 0.88–3.16 | 0.72–1.67 | 1.02–3.84 | 0.06–59.5 |

- Steps in the detailed runs were mostly slower: for the ADP versions the median and 95th
  percentile were typically 5–30% higher, in line with the ~15% wall-time overhead. The effect is not uniform, though: some ratios are below 1,
  and the max (a single step) varies by up to 60× for Q-learning, whose steps take microseconds.
  So per-step time carries measurement noise of this order (machine load was not controlled),
  and the latency numbers should be read to about one significant figure. Orders of magnitude
  and the ADP-vs-Q-learning comparison are the same in both experiments.

Tests: `tests/test_analysis_plots.py`. They cover recovery counts and censoring (k ≤ 95), "not
recovered in any seed", the trade-off rows (pooled vs per scenario, with a CI over scenario means
checked by hand: 12.706 × 200 for means 600 and 1000), pooling of latency over seeds, and that
all 15 files of figures 1–6 are written. The timing-run latency rows are tested in
`tests/test_analysis_timing.py`: weighted mean, for example n = 1, 3, 2 with means 1, 2, 1.5
gives 10/6, not 1.5; max of maxima; seed median and range; and the detailed / timing ratios.

## Timing runs: consistency check (analysis/timing.py)
Latency comes from `results/core_eval_timing` and everything else from `results/core_eval`. That
is valid only if both ran the same episodes. At p = 0 the runs are deterministic, so they must
match exactly. `python -m analysis.make_figures --experiment core_eval` checks this every time it
runs (`compare_experiments`). **It stops with an error if any difference is found**, so figure 6
can never be built from runs that behaved differently.
- **What is compared:** the raw text of the CSV cells, so the match is exact, with no tolerance:
  - `summary.csv` per run: all columns except the measured times (`latency_*` mean, median, p95
    and max, and `learning_cost.wall_time.*`); `latency_*.n`, the step count, is compared;
  - `segments.csv` per run and segment: all columns;
  - each run's `episodes.csv`, row by row: all columns except `step_time_sum` and
    `step_time_max` (costs, steps, success, doors, oracle, excess, blocked moves);
  - each run's `settings.json`: all keys except `experiment`, `git` and `detailed_logging`, which
    name the run rather than describe its behaviour, and (since 2026-12-09) `environment`. The
    seeds, τ and agent parameters are therefore compared.
- **`environment` (where the run was made) is counted, not treated as an error** (2026-12-09).
  - It holds the OS, Python and NumPy versions. The 12-agent rebuild stopped on 100 differences,
    all in this one field: the MCTS / pure MC detailed runs were made on macOS, their timing runs
    on Windows (same Python 3.14.7 and NumPy 2.5.4; `member2_notes.md` had already recorded
    this).
  - The machine cannot change a run without also changing the compared summary, segment and
    episode values, and those match exactly.
  - So the check now counts these differences in their own row of `timing_consistency.csv`
    ("100 (not an error)") and lists the platforms of each side, instead of stopping.
  - Any other `settings.json` difference still stops the build (test:
    `test_any_other_settings_difference_still_stops_the_build`).
- **Result** (`timing_consistency.csv`, `timing_differences.csv`). Before 2026-12-09 the check
  covered 240 runs (the 4 ADP / Q-learning agents) and found 0 differences; the 12-agent rebuild:

| File | Compared | Columns | Differences |
|---|---|---|---|
| summary.csv | 720 runs | 105 | 0 |
| segments.csv | 720 segments | 30 | 0 |
| episodes.csv | 224,424 episodes | 11 | 0 |
| settings.json | 720 runs | all but 3 metadata keys and `environment` | 0 |
| settings.json `environment` | 720 runs | platform, Python, NumPy | 100 (not an error: macOS vs Windows) |

  So episode costs, steps, success, recovery metrics (both kinds at 5/10/20%), blocked moves,
  first-episode values and Phase-1 levelling are identical in every run. Only measured times
  differ.
- **The two experiments were made at different commits:** d43e717 for the detailed runs and
  43e3157 for the timing runs, both with `git.dirty = false`. To show that no code that affects
  a run changed in between:

  ```
  git diff --stat d43e717 43e3157 -- agents sim experiments logging_utils
  ```

  The output is **empty**: no agent, simulator, runner, metric, config, schedule or logging file
  changed. The 8 commits in between (`git log --oneline d43e717..43e3157`: f2e5ac7, the
  `core_eval` results, then analysis steps 1–7 and the merge of PR #9) touch only `analysis/`,
  `tests/`, `paper/` and `results/` (`git diff --name-only d43e717 43e3157`). The identical results are therefore the
  expected outcome, not a coincidence.
- **The 12-agent runs come from more commits** (`timing_consistency.csv`, 2026-12-09):
  - detailed runs at 4ec4370, a186a8d (dirty), c9f16e4 and d43e717;
  - timing runs at 15d8737, 43e3157, 4ec4370 and c9f16e4.

  The paragraph above covers the ADP / Q-learning runs only. The teammates' runs are documented
  in their notes: `member1_notes.md` (A\*, LRTA\*, LSS-LRTA\*) and `member2_notes.md`, "Provenance
  of the MCTS / pure MC runs", which includes the a186a8d (dirty) detailed runs and their exact
  reproduction from committed code. For every run, the exact match of all compared values is
  itself the evidence that detailed and timing runs behaved the same.

Tests: `tests/test_analysis_timing.py`, on small fake experiment folders. Folders that differ
only in timing columns and metadata give 0 differences. A changed episode cost is reported with
its run, row and column, a changed recovery value in both runs, and a missing run as a missing
run.

### Figure captions (draft, for the paper)
- **Figure 1.** Episode cost around a blocked route on map 2, one panel per algorithm family
  (mean of 10 evaluation seeds, 95% t-interval band; log scale; dashed line = the family's base).
  - The black dashed step is the oracle, the best route on the true map. × marks episodes that
    hit the 900-step limit, whose cost is therefore a lower bound.
  - A\* replanning, LSS-LRTA\* (k = 100), MCTS and pure Monte Carlo, which are given the map, are at
    the oracle from the second episode.
  - LRTA\* takes 11 (grid-distance start) and 21 (zero start) episodes.
  - Among the learners, plain ADP needs five timed-out episodes before it abandons the blocked
    route, door-memory and recency-weighted ADP adapt within one or two episodes, and Q-learning
    approaches the oracle only after about 25.
- **Figure 2.** Phase-2 excess cost relative to the oracle, per agent and scenario (mean, 95%
  t-interval; d = number of distinct runs among the 10 seeds, right column). Hatched: includes
  timed-out episodes (lower bound). In the new-shortcut tests all 12 agents are identical: none of
  them finds the shortcut.
- **Figure 3.** Cost of the first episode after the change, per agent and scenario, with the
  oracle cost after the change (dashed). Hatched: the episode hit the 900-step limit (lower
  bound).
- **Figure 4.** Recovery at θ = 10%: (b) episodes until five consecutive episodes are within 10%
  of the oracle, and (a) environment steps until the final near-optimal stretch (mean over
  recovered seeds, 95% t-interval; right column: mean, d, NR k/n). Grey hatched bars (NR): not
  recovered within 100 episodes; their length is not a value. No agent recovers after a new
  shortcut.
- **Figure 5.** Phase-1 learning cost against Phase-2 excess cost, one large marker per agent
  (mean of six scenario means); small markers are single scenarios.
  - The error bars are a 95% t-interval over the six scenario means: they show how much the agent
    varies across the six scenarios, not uncertainty from the seeds.
  - The agents given the map level off after the fewest steps (367 for four of them), and the ADP
    versions after 2.9–4.4× fewer steps than Q-learning.
  - Phase-2 excess cannot be ranked at this level of pooling (see the paired comparisons).
- **Figure 6.** Computation time per step after the change (time in the agent's act() and
  observe(); log scale), measured in runs without per-step logging.
  - ○ median and △ 95th percentile: median over the 10 seeds of each run's value, bar = range
    across seeds. ◇ mean and ▽ maximum: over all steps of the 10 seeds.
  - MCTS and pure Monte Carlo take 16–42 ms per step (1000 simulations each).
  - ADP's median step takes 12–15 µs, but value-iteration reruns make its mean 220–3000× larger.
  - A\* replanning, LRTA\*, LSS-LRTA\* and Q-learning stay below 17 µs on average.
- **Figure 6 (detailed runs, for comparison; appendix).** The same measurement in the runs with
  per-step logging, all steps of the 10 seeds pooled (box 25–75%, whiskers 5–95%, ◇ mean,
  • max). ADP's median and 95th-percentile step times were mostly 5–30% higher than in the
  timing runs, with the same orders of magnitude.

### Summary for the paper (statistics)
For each agent and scenario we report the mean over 10 evaluation seeds with a 95% Student-t
confidence interval, the standard deviation, minimum and maximum. Because runs without slips are
deterministic, seeds differ only through the change time, and several seeds can give identical
runs. We therefore state the number of distinct runs next to every interval. Comparisons with
plain ADP are paired by seed: we report the mean per-seed difference with t and percentile
bootstrap (10,000 resamples) intervals.

## Limitations and open items
- **Few distinct runs.** At p = 0 the runs are deterministic, and the seeds differ only through
  τ. Many cells have 1–4 distinct Phase-2 runs out of 10 seeds, so their CIs describe very few
  independent observations. Every CI states n_distinct. Runs with slips (the extension) would
  give genuinely random seeds.
- **Plain ADP's costs are lower bounds** (timeouts at 900 steps in its first blocked-route
  episode). Comparisons are conservative where the other agent is better, and upper bounds where
  it is worse (Q-learning, map 3).
- **H4 could not be tested** with these scenarios: no agent ever sees the opened door. Possible
  follow-ups (team decision): a shortcut door next to the old route, or more exploration.
- **Latency median and 95th percentile are not pooled percentiles.** Timing runs keep per-run
  statistics only, so these two are medians over the seeds of each run's value; mean and max are
  exact over all steps. Medians and 95th percentiles of the ADP versions differ by up to about
  30% between the two experiments. Means differ by up to 2.2× (recency ADP, one scenario), and
  the max and Q-learning's microsecond steps differ more. Read the latency to about one
  significant figure.
- **Rules fixed after a first look:** the H3 edge-case rules and the H4 definition (see the
  honesty statement). None of them affected a verdict. The two H1 rules (≥ 8 of 10 seeds; the
  pooled mean as "time per decision") were also fixed after a first look at the logged data
  (section "Hypothesis H1").
- **Figure 5 deviates from the plan:** its CI is over the 6 scenario means instead of the 60 runs
  (see figure 5).
- **The oracle is Jimil Patel's A\*** (`experiments/oracle.py` imports `agents/astar.py`); the
  earlier breadth-first-search stand-in is gone. (Updated 2026-12-09.)
- **All 12 agents are in `core_eval`** (since 2026-12-09). The analysis takes any agent in the
  config's agent list (12 colours, see below). There are four exceptions:
  - `BASE_AGENT` for the paired comparisons against plain ADP: `table_paired_vs_plain.csv` now
    also lists the teammates' agents against plain ADP, which is a cross-method comparison, not a
    base comparison;
  - H3/H4, which name the ADP versions and use only the ADP family and Q-learning;
  - H1, which names Member 1's labels (`lrta_manhattan`, `lrta_zero`, the `lss_lrta` entries);
  - the label check (`check_registry_names`), since colours and families are read from the labels.
- **Members 1 and 2 still need to confirm** their family definitions, display names and the H1
  analysis (written by the analysis owner from their config entries).
- **Equal computation is not compared.** MCTS takes milliseconds per step, LSS-LRTA\* microseconds,
  and every agent gets the same episodes. The plan's equal-time comparison would need new runs.
- **Done (2026-12-09): agent colours for 12 agents.** One hue per family (`analysis/plots.py`
  `FAMILY_SHADES`): Member 1 blues, Member 2 oranges, Member 3 magentas. The family's base gets the
  darkest shade and a dashed line, and the members get lighter shades in config order.
  - Every agent has its own marker (12), every marker has a thin dark edge, and the lightest shades
    get a thicker line and an outlined bar for printing.
  - Measured with `analysis/palette_check.py` (OKLab ΔE, Machado 2009 colour-vision simulation):
    closest pair inside a family ΔE 12.5 (Member 1), 29.9 (Member 2), 15.1 (Member 3); ≥ 11.0
    under simulated protan/deutan/tritan.
  - **Member 1's six shades stay below the usual ΔE 15**, so identity never rests on colour alone:
    a marker per agent, a legend or axis names in every figure, and the CSV.
  - Agents of no family use the old 8-slot `PALETTE`; more than 8 of them, or more than 12 agents,
    is refused rather than given an invented colour.
  - The dashboard uses neutral dark ink as its accent colour, so no slot is taken by the
    interface.
