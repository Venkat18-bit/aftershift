# AfterShift — Team Context for Claude

> **How to use this file:** paste it (or upload it) at the start of a Claude chat, then say what you want to work on. It describes the final, agreed state of our CS5100 project. Earlier ideas listed at the end were dropped and should not be revived unless the team decides so.

---

## 1. Course and team

- **Course:** CS5100 Foundations of Artificial Intelligence, Fall 2026, Northeastern University (Boston). Professor: Chris Amato.
- **Team (3 members, one algorithm each):**

| Member | Name | Algorithm (owner) | Base comparison | Shared work | Lead role |
|---|---|---|---|---|---|
| 1 | Jimil Patel | LRTA\* and LSS-LRTA\* | A\* replanning from scratch (also builds A\* and the oracle) | **Simulator core:** grid, movement, slips, what the robot observes | **Presentation** |
| 2 | Shrishail Patil | Monte Carlo Tree Search (UCT) | Pure Monte Carlo search (no tree) | **Logging, experiment runner, disruption schedules** | **Paper editor** |
| 3 | Vaenkatakrishnan Srinivasan | Active ADP with an exploration function (plain, door-memory, recency-weighted) | Q-learning | **Map files** (3 building layouts and door positions), **results plots and statistics** | **Dashboard** |

**Everyone:** builds the dashboard view for their own algorithm, writes their own paper section (method, results, analysis), and presents their own part.

**Why this split:** after LSS-LRTA\* was added, Member 1's algorithm work grew, so the simulator is split three ways in week 1 (core by Member 1, maps by Member 3, disruption schedules by Member 2). Every shared job and every final deliverable has one clear owner. A lead makes sure their deliverable comes together on time; they don't do all of it alone.

- **Deadlines:** proposal 10/26/2026 (submitted; professor gave feedback, already incorporated). Presentations Dec 2–14 (check our exact slot). **Final paper and code: Dec 15, 2026, midnight. No extensions.**
- **Coding starts:** Thursday, November 5, 2026.
- **Final paper:** AAAI format, official author kit at https://aaai.org/authorkit27/, with a link to our code. Suggested sections: Abstract, Introduction, Background, Related work, Project description, Experiments, Conclusion.

### Course rules we must follow
- Each person implements a **different sophisticated algorithm** and must be able to explain its equations, data structures, assumptions and failure cases.
- AI tools (Claude Code) may write code, including the algorithms, but only in small steps, explaining each piece (the AIMA equation it implements, every variable, why it is written this way) so the owner can explain it to the professor. The owner reviews and approves every change. No LLM calls, no API keys, no ready-made AI/planning/RL libraries.
- Algorithms must come from (or directly extend) the course textbook **Russell and Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. (AIMA)** or the syllabus. The professor approved LSS-LRTA\* as an extension.
- Syllabus topics: Search (uninformed, informed, adversarial), MDPs, Bayes nets, HMMs, RL, supervised learning, deep learning, deep RL, transformers/LLMs, alignment.

---

## 2. The project in one paragraph

**AfterShift: Comparing Real-Time Search, Monte Carlo Planning, and Model-Based Reinforcement Learning Under Unexpected Route Disruptions.** A delivery robot repeats the same delivery inside a building and knows an efficient route. Then the building changes: a door closes, a blocked shortcut opens, or changes repeat. We compare how three AI methods adapt, how fast, at what computational/learning cost, and when each fails. All three run in the same simulator on identical saved scenarios. We do **not** claim new algorithms; the contribution is a controlled, reproducible comparison, with each method compared against its own base version.

**Research question:** When a previously reliable route suddenly changes, which approach adapts fastest, how much does adaptation cost, and under what conditions does each fail?

---

## 3. Environment (simulator)

- 2D grid world, styled as a fictional campus building (not a real floor plan).
- One robot, one start `s`, one fixed goal `g`, several alternative corridors, a small number of changeable **doors** (at most 4).
- Four actions: up, down, left, right; each move costs `c > 0`.
- **Slips:** with probability `p = 0.1` a move slips sideways (also run with `p = 0`).
- A move into a closed connection fails: robot stays in place, pays cost and a penalty.
- Episode ends at `g` or after `T` steps (failure).
- **Observation rule:** the robot sees only the doors adjacent to its current cell; it never sees future changes.
- **Maps:** 3 saved layouts at 15×15 (core) and 3 at 25×25 (scaling extension).
- **Disruption schedules** saved with random seeds; development and evaluation scenarios kept separate.
- **No external dataset.** The simulator generates everything; experiments are exactly reproducible.

**Formal view:** grid graph `G_t = (V, E_t)`; doors `D ⊆ E` switch per schedule `σ`; minimize travel cost per episode over a sequence of episodes with an unknown change time `τ`. A non-stationary, partially observed MDP.

### Two-phase runs (fairness)
- **Phase 1 (stable building):** every agent adapts to the unchanged building (LRTA\* repeats trips until estimates settle; MCTS gets the initial map; ADP and Q-learning train until performance levels off). Phase 1 cost is recorded.
- **Phase 2 (change):** the disruption happens; **all measurements are taken after the change**.

### Who knows what

| | LRTA\*/LSS-LRTA\* | MCTS | ADP and Q-learning |
|---|---|---|---|
| Starts Phase 2 with | Distance estimates from Phase 1 | Map of the old building | Model/values from Phase 1 |
| Observes | Adjacent doors only | Same | Same |
| Future disruptions | Never | Never | Never |
| State | Robot cell + distance table | Robot cell + current map | Robot cell + adjacent door status; door-memory version adds last-seen status of every door |
| Knows slip probability | No | Yes (simulates slips) | No (learns it) |

**Oracle reference:** A\* on the *current true map* = best possible route. Labelled as a benchmark with an information advantage, not a competitor. "Excess cost" is relative to it.

---

## 4. The algorithms

### Member 1 — LRTA\* and LSS-LRTA\* (Jimil Patel)
- **LRTA\*** (Korf 1990; AIMA Ch. 4): keeps table `H(s)` (estimated distance to goal), initialized e.g. with grid distance. Each step: look at neighbours, update `H(s) ← min_a [c(s,a,s') + H(s')]`, move to the best neighbour. Learns over repeated trips.
- **LSS-LRTA\*** (Koenig and Sun 2009, added at the professor's request): before each move, run a bounded A\* search around the robot (local search space, e.g. 1, 10, 30, 100 cells), update `H` for every cell in that area at once (Dijkstra-style backup from the frontier), then move along the found path toward the frontier (stop early if a closed door is observed). Size 1 behaves like LRTA\* (correctness check).
- **Comparisons:** LRTA\* vs LSS-LRTA\* at several sizes; both vs A\* replanning from scratch. Also grid-distance vs zero starting estimates; accuracy of learned `H` vs true distances.
- **Measurements:** trips to return within 10% of oracle cost, extra distance while learning, time per decision.
- **Known pitfall:** LRTA\*-style methods only ever *raise* estimates; after a closed door reopens, cells near it may keep looking worse than they are (may miss reopened shortcut). Examine and report.

### Member 2 — Monte Carlo Tree Search with UCT (Shrishail Patil)
- **MCTS** (AIMA Ch. 5; UCT from Kocsis and Szepesvári 2006; survey Browne et al. 2012): before each move, simulate many futures from the current cell using the current map and slip probability; grow a tree toward promising moves using UCT; pick the best move; reuse the tree between moves.
- **Base comparison:** pure Monte Carlo search (same number of simulations, no tree).
- **Measurements:** route quality vs simulations per move, decision time, effect of exploration constant, value of tree reuse.
- **Known pitfall:** purely random rollouts rarely reach the goal on a 15×15 grid → use **goal-directed rollouts** (mostly move toward the goal, some randomness), cap rollout length, score unfinished rollouts by distance to goal.

### Member 3 — Active ADP with an exploration function (Vaenkatakrishnan Srinivasan)
- **ADP** (AIMA Ch. 22; value iteration from Ch. 17): learn a model from experience (visit counts → transition probabilities and costs), rerun value iteration every few steps (keeps it fast). The book's **exploration function** treats actions tried fewer than `N_e` times optimistically.
- **Base comparison:** Q-learning (Watkins and Dayan 1992; AIMA Ch. 22), same state representation.
- **Forgetting the old building (professor's feedback):** learners see only adjacent doors, so a plain count model can't tell "before change" from "after change" and mixes them. Three versions:
  - **Plain ADP** — ordinary counts (shows the mixing problem). *Core.*
  - **Door-memory ADP** — state adds last-seen status of every door (≤4 doors → ≤16× states), so before/after experience is kept separate. *Core.*
  - **Recency-weighted ADP** — multiply old counts by a decay factor (0.95–0.99) before each update. *Extension.*
- **Note for analysis:** Q-learning with a fixed learning rate already favours recent experience; plain ADP counts don't.
- **Measurements:** episodes to recover after each change, effect of `N_e`, computation per step, how often value iteration must be rerun.
- **No SARSA** (removed to keep workload lighter).

---

## 5. Experiments

### Tests
| Test | Change | Reveals |
|---|---|---|
| Blocked route | Close a door on the preferred route | How fast outdated behaviour is abandoned |
| New shortcut | Open a previously blocked door | Whether an improvement is discovered |
| Repeated changes | Toggle doors every 10, 25 or 50 episodes | When adaptation can't keep up |

Run one change first, then repeated changes; with and without slips.

### Metrics (pre-defined)
- **Recovery time:** (a) steps within an episode until back within 10% of oracle cost; (b) episodes until staying within 10% for 5 consecutive episodes. Check 5% and 20% thresholds too.
- Excess travel cost vs oracle; success rate; blocked-move attempts; decision latency; learning/planning cost (environment steps, estimate updates, simulations, value-iteration sweeps, wall-clock time).
- Each algorithm vs its base version.

### Fairness and statistics
- Identical saved scenarios for all methods.
- Compare at equal **computation time per decision** and equal **environment steps**; same tuning budget, tuning on development scenarios only.
- **10 random seeds**; report mean, 95% confidence intervals, and spread. Never only the best run. Report negative results honestly.

### Hypotheses (may turn out false — that's fine)
- **H1:** After a change, LSS-LRTA\* returns within 10% of oracle cost in fewer trips than LRTA\*; larger search spaces need fewer trips but more time per decision; grid-distance start beats zero.
- **H2:** With slips, MCTS achieves lower excess cost than LRTA\* given ≥1,000 simulations per move.
- **H3:** After a blocked route, door-memory ADP needs ≥50% fewer episodes than plain ADP (whose counts mix old/new building) in ≥8 of 10 seeds.
- **H4:** Door-memory ADP uses a newly opened shortcut soon after seeing it; plain ADP rarely does (partly because the exploration function stops after `N_e` tries).
- **H5:** At the highest change frequency, the learners don't fully recover between changes while MCTS does.

---

## 6. Logging requirement (must have)

**All run data of all three algorithms must be stored and logged so the professor can inspect it.**
- **Run settings** (JSON): map, schedule, seed, algorithm parameters, Git commit.
- **Every step:** position, action, blocked or not, observation, cost, decision time.
- **Every episode:** success/failure, total cost, steps, blocked-move attempts.
- **Algorithm internals:** LRTA\*/LSS-LRTA\* estimate updates (and local search area); MCTS simulations and per-move visit counts; ADP model, values, exploration counts.
- **Summaries:** recovery times, excess cost, success rates.
- Formats: CSV for step/episode tables, compressed NumPy for detailed traces, JSON for settings.
- Stored in `results/` in the GitHub repo, with a README explaining every file and how to rerun any experiment.
- Detailed logging is switched off during timing runs so it doesn't distort speed measurements.

---

## 7. Dashboard (Streamlit)

- Three synchronized panels (one per agent) replaying the same **logged** run.
- Closed doors turn red; routes update; live counters (cost, failed moves); before/after performance graph; play/pause/step timeline.
- Behind-the-scenes: LRTA\* estimate heat map with LSS-LRTA\* search area; MCTS simulations per move; ADP exploration counts.
- Results page with all plots and tables.
- Built **after** the core experiments; results never depend on it.

---

## 8. Scope

**Core (must finish):** 15×15 maps, no slips; LRTA\* + LSS-LRTA\* (with A\*); MCTS (with pure Monte Carlo); plain + door-memory ADP (with Q-learning); blocked-route and shortcut tests; logging and results tables.

**Extensions (only after core works):** slips; 25×25 maps; repeated changes; more LSS-LRTA\* sizes; recency-weighted ADP; full dashboard.

---

## 9. Tools, repo and workflow

- **Python, NumPy, Matplotlib, Streamlit**, all local, CPU only (no GPU needed). No LLMs, API keys or AI libraries.
- **Shared GitHub repository:** one branch per member, pull requests reviewed by a teammate before merging into `main`, changes to shared code need team agreement. Repo must be accessible to the professor/TAs by Dec 15 (public or shared).
- **Proposed layout (not built yet):**
```
aftershift/
├── README.md
├── requirements.txt
├── sim/
│   ├── grid.py         # grid, movement, slips, observations (Member 1)
│   ├── schedules.py    # disruption schedules and scenario saving (Member 2)
│   └── maps/           # 3 layouts at 15x15 (+3 at 25x25), door positions (Member 3)
├── agents/
│   ├── lrta.py         # LRTA* and LSS-LRTA* (Member 1)
│   ├── astar.py        # A* replanning + oracle (Member 1)
│   ├── mcts.py         # MCTS and pure Monte Carlo (Member 2)
│   ├── adp.py          # plain / door-memory / recency-weighted ADP (Member 3)
│   └── qlearning.py    # Q-learning baseline (Member 3)
├── logging_utils/      # run logging for all three algorithms (Member 2)
├── experiments/        # runner and configs (Member 2)
├── analysis/           # plots and statistics (Member 3)
├── app/                # Streamlit dashboard (lead: Member 3; each member adds their algorithm's view)
├── tests/              # correctness tests (each member tests their own code; cross-test a teammate's)
├── paper/              # AAAI paper (editor: Member 2; each member writes their section)
└── results/            # logged run data (for the professor)
```
- **Suggested shared agent interface:** every agent exposes something like `reset(observation)`, `act(observation) -> action`, `observe(transition)`, and `log()` so the simulator, logger and dashboard treat all agents the same. (To be agreed by the team.)

### Build order and timeline (starting Thursday, Nov 5)

We start about a week later than first planned, so the **core comes first** and extensions only if time allows.

| Dates | Work | Who |
|---|---|---|
| **Nov 5 – 11** | Repo skeleton, shared agent interface, simulator core, 3 map files, disruption schedules, logging, repeatability tests | Member 1 simulator core; Member 3 maps; Member 2 schedules and logging; all agree the interface on day 1 |
| **Nov 12 – 22** | Each algorithm and its base version on the stable maps | Each member their own |
| **Nov 23 – 28** | Correctness tests, first blocked-route and shortcut runs (note: Thanksgiving is Nov 26) | All |
| **Nov 29 – Dec 4** | Full core experiments with 10 seeds, plots and statistics; extensions only if the core is done | Member 2 runner; Member 3 plots |
| **Dec 5 – 15** | Dashboard, presentation, AAAI paper | Leads: Member 3 dashboard, Member 1 presentation, Member 2 paper |

If our presentation slot is early (Dec 2–4), have a basic dashboard and the first results ready before it.

**Correctness tests (week of Nov 23):**
- LRTA\* reaches the optimal route on a tiny map; LSS-LRTA\* with search size 1 behaves like LRTA\*
- MCTS approaches the oracle as simulations increase
- ADP value iteration matches the oracle when given the true model
- Q-learning solves a tiny maze

### Working together
- Weekly ~30-minute walkthrough: each member explains what they built and the key equation.
- Review each other's pull requests; write tests for each other's algorithms.
- Each member writes a half-page "how it works and why" explainer (becomes the paper's Background).
- Everyone should understand all three algorithms (the professor may ask anyone about any part).

---

## 10. References

- Browne, C. B., et al. 2012. A Survey of Monte Carlo Tree Search Methods. *IEEE Trans. Computational Intelligence and AI in Games* 4(1): 1–43.
- Hart, P. E.; Nilsson, N. J.; and Raphael, B. 1968. A Formal Basis for the Heuristic Determination of Minimum Cost Paths. *IEEE Trans. Systems Science and Cybernetics* 4(2): 100–107.
- Kocsis, L., and Szepesvári, C. 2006. Bandit Based Monte-Carlo Planning. In *ECML*, 282–293.
- Koenig, S., and Sun, X. 2009. Comparing Real-Time and Incremental Heuristic Search for Real-Time Situated Agents. *Autonomous Agents and Multi-Agent Systems* 18(3): 313–341.
- Korf, R. E. 1990. Real-Time Heuristic Search. *Artificial Intelligence* 42(2–3): 189–211.
- Russell, S., and Norvig, P. 2021. *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson. (Ch. 3 A\*; Ch. 4 LRTA\*; Ch. 5 MCTS; Ch. 17 value iteration; Ch. 22 ADP, exploration functions, Q-learning.)
- Sutton, R. S., and Barto, A. G. 2018. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- Watkins, C. J. C. H., and Dayan, P. 1992. Q-Learning. *Machine Learning* 8: 279–292.

---

## 11. Current status (as of November 3, 2026)

- Project idea, algorithms and roles: **final**.
- Proposal: revised two-page version includes the professor's feedback (LSS-LRTA\*; ADP forgetting). Check with the professor whether resubmission is needed.
- **Code: starts Thursday, November 5, 2026.**
- **First meeting (Nov 5):** agree the shared agent interface and the logging format, create the GitHub repo and branches, then split the simulator work (core, maps, schedules).

## 12. Dropped ideas (history only — don't revive without team agreement)

- Amazon Last-Mile routing with A\*, Minimax and Q-learning — dropped: professor said the travel-time data is static, so Minimax and Q-learning have no real role.
- Connect Four agents, BlindSpot (active sensing), Bluebikes rebalancing, MBTA trip planning — considered, not chosen.
- Earlier AfterShift versions with D\* Lite, Dyna-Q+ or Double DQN — replaced by AIMA-based algorithms (LRTA\*, MCTS, ADP).

---

## 13. Instructions for Claude when helping a team member

- Help build in small, testable steps; explain what each piece of code does and why.
- Claude may write code, including the algorithms, in small steps, explaining each piece (the AIMA equation it implements, every variable, why it is written this way). The owner of each algorithm reviews and approves every change and must understand it well enough to explain it to the professor.
- Stay within the decisions above (algorithms, state representations, metrics, logging requirement, core vs extensions) unless the team explicitly changes them.
- Keep the shared interface and logging format consistent across all three agents.
- Never invent experimental results; hypotheses are hypotheses until runs are logged.
