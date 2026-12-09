# Member 3 notes: the dashboard (app/)

Team plan section 7. Code in `app/`, run with `streamlit run app/dashboard.py` from the repository
root (`app/README.md`: how to run, extend and test it). Libraries: Streamlit 1.67, Matplotlib,
NumPy (course rules: no other libraries, no AI services).

## What it is, and what it is not
- **It only reads saved results.** It never runs an agent or changes a file under `results/`.
  The replay reads each run's logs (`steps.csv.gz`, `episodes.csv`, `settings.json`). The
  internals come from `agent_log.npz`. Every statistic is read from the CSVs of
  `python -m analysis.make_figures`; nothing is recomputed in the dashboard, so it cannot disagree
  with the paper's tables.
- **It shows the same conventions as the paper's figures** (`analysis/plots.py`):
  - one colour per agent (one hue per family, a shade per variant, the base darkest and dashed),
    plus its own marker;
  - d = distinct runs next to every interval;
  - NR k/n for seeds that never recovered, never averaged in;
  - hatching for lower bounds (an episode hit the 900-step limit).
- **It is a reading aid, not a source of results.** Everything it shows is already in the logged
  runs and the analysis CSVs.

## Pages
- **Overview (landing page).**
  - The research question, read from `docs/AfterShift_Team_Context.md`.
  - Four key numbers, read from the analysis CSVs and checked against the notes: ADP recovers
    13–27 episodes faster than Q-learning; H3 holds on 1 of 3 maps; plain ADP's first episode
    times out in 30 / 30 runs; ADP levels off 2.9–4.4× sooner.
  - The storyline with its caveats, read from `member3_analysis_notes.md`. If the notes change,
    the page changes with them.
- **Replay.** One scenario and seed, replayed by several agents side by side on a shared timeline:
  episode k (counted from the change) and step t.
  - Each card shows the grid, the route so far, the true door states (closed = red with its
    letter), the counters (cost, steps, wall and door bumps), a progress bar and the status.
  - A finishing order ranks the agents that reached the goal in the episode shown.
  - Below the cards, the episode cost around the change, one line per agent, with the oracle.
  - Default: map 2 blocked route, seed 0, the first episode after the change, one representative
    per method (A\* replanning, LSS-LRTA\* k = 30, MCTS, plain ADP, recency ADP, Q-learning). All
    12 agents can be added.
- **Behind the scenes.** One agent's logged internals, per episode, around the change.
  - **ADP** has its own view:
    - value-iteration runs (and how many were triggered by a new state or a changed model),
      sweeps and capped runs;
    - the model size, pairs tried, pairs below N_e and N(s,a) min / mean / max;
    - the steps of the shown episode in which value iteration ran.
  - Every other agent gets the generic view: every key and per-episode counter its `log()` saves
    (A\* replanning: replans and expansions; LRTA\*/LSS-LRTA\*: H updates, raised and lowered
    values, search sizes; MCTS: simulations and tree size; Q-learning: Q updates and states).
- **Comparison.** One metric and scenario across any set of agents: mean with 95% t-CI, d, NR
  k/n, and lower-bound marks, as a bar chart and a table.
  - Latency comes from the timing runs. It has no t-interval: the median over the seeds' medians,
    with their range, and the pooled mean and maximum. The page says why.
  - H2 and H5 are shown as "not tested yet", with what they would need (runs with slips;
    repeated-change runs).
- **Per member.** One algorithm family next to its own base: LRTA\*/LSS-LRTA\* vs A\* replanning,
  MCTS vs pure Monte Carlo, the ADP versions vs Q-learning.
  - Its own replay of the family's agents.
  - The key metrics and the paired differences to the base.
  - The member's hypotheses: H1 (both tables), H3 and H4, with the verdict lines of
    `hypotheses.md`.
- **Results.** The analysis output as the paper uses it:
  - all 8 figures, each with its caption read from the notes' "Figure captions" section and a
    download of the CSV drawn in it;
  - `hypotheses.md`;
  - the key tables, with filters for the full statistics table.

## What is and isn't logged (what the dashboard cannot show)
- **Logged:** every step (cell, action, result, observed doors, cost, computation time), every
  episode, and each agent's own counters and end-of-phase snapshots.
  - LRTA\* and LSS-LRTA\* save their full H table (15 × 15) at the end of Phase 1, just before the
    change and at the end of the run, so an H-value heat map would need a new view, not new runs.
- **Not logged:**
  - ADP's values U(s), its policy, its learned model P(s′ | s, a) and the count N(s, a) of each
    state, so there is no value or exploration-count map for ADP;
  - which single steps ran a *triggered* rather than a scheduled value iteration (only the
    per-episode count is saved);
  - Q-learning's Q table;
  - MCTS's tree contents (only its size and reuse).
  - Showing any of these needs new logging (a change to the shared `logging_utils/`, with team
    agreement) and new runs. The ADP page says this in a "What is and isn't logged" box.
- **Timing runs** (`core_eval_timing`) keep no step logs, so they cannot be replayed. Their
  latency appears on the Comparison and Results pages.

## Checks on the real data
- **The replay's final counters equal the episode log for every episode of every run:** steps,
  cost, wall bumps, door bumps and success. That is 720 runs and 224,424 episodes of `core_eval`
  (12 agents), with 0 mismatches. Checked on 2026-12-09 with `app.replay.frame` at the end of each
  episode against `episodes.csv`.
- **ADP's per-step value-iteration flags** (`end_vi_time_step` > 0) sum to the logged `vi_runs`
  counter in every ADP run checked: 180 runs, 56,106 episodes, 0 differences.
- **The headless tests** (`tests/test_app_dashboard.py`) run every page on the committed results.
  They check the defaults and, among other numbers, the finishing order and costs at the change
  on map 2, seed 0, against `episodes.csv` (run episode 214). With all 12 agents, A\* replanning,
  LSS-LRTA\* k = 100, MCTS and pure Monte Carlo reach the goal in 60 steps, and plain ADP times out
  at 900.
- **Speed:** drawing 4 replay panels takes about 0.2–0.3 s, under the 0.5 s playback tick (measured
  during development).

## Summary for the paper
We built a dashboard (Streamlit, Matplotlib) that only reads the saved runs and the analysis
tables.
- **Replay** shows the same logged scenario and seed for several agents side by side, step by
  step, so a disruption can be watched as it happens. For example, after a blocked route on map 2,
  A\* replanning and MCTS reach the goal in 60 steps, while plain ADP's first episode after the
  change times out at the 900-step limit.
- **Behind the scenes** shows each agent's logged internals around the change, such as ADP's
  value-iteration reruns.
- **Comparison, Per member and Results** show the paper's statistics, figures and hypothesis
  verdicts, read from the same files.
- The replay reproduces the episode log exactly: 720 runs, 224,424 episodes, 0 mismatches.
- Quantities that were not logged (ADP's values and policy, Q-learning's Q table, MCTS's tree) are
  not shown, and the dashboard says so.
