# AfterShift dashboard

A Streamlit dashboard over the saved results (team plan section 7). It **only reads** `results/`:
it never runs an agent and never writes a result. Every number on it comes from a run log
(the replay) or from the CSVs written by `python -m analysis.make_figures` (everything else).

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead).

## Run it

From the repository root, with the virtual environment active (Windows and macOS alike):

```bash
pip install -r requirements.txt                          # Streamlit 1.67 is pinned there
python -m analysis.make_figures --experiment core_eval   # only if results/core_eval/analysis/ is missing
streamlit run app/dashboard.py
```

The browser opens at `http://localhost:8501`. The theme (light, neutral dark-ink accent) is in
`.streamlit/config.toml`.

## Pages

| Page | What it shows | Where the numbers come from |
|---|---|---|
| **Overview** | research question, four key numbers, the storyline and its caveats | `docs/AfterShift_Team_Context.md`, `paper/notes/member3_analysis_notes.md`, analysis CSVs |
| **Replay** | the same scenario and seed replayed by several agents side by side: grid, route, doors, counters, a finishing order, and the episode cost around the change. Play / pause / step / jump to the change | each run's `steps.csv.gz`, `episodes.csv`, `settings.json` |
| **Behind the scenes** | one agent's logged internals per episode (for ADP: value-iteration runs, sweeps, model size, N(s,a)), plus "what is and isn't logged" | the run's `agent_log.npz` |
| **Comparison** | one metric across any agents, with 95% t-CIs, d = distinct runs, NR k/n; the status of H2 and H5 | `table_stats.csv`, `fig6_latency.csv` |
| **Per member** | one algorithm family next to its own base: replay, key metrics, paired differences, the member's hypotheses (H1, H3/H4) | `table_family_summary.csv`, `table_paired_vs_family_base.csv`, `hypotheses_*.csv`, `hypotheses.md` |
| **Results** | all figures with their captions (read from the notes), `hypotheses.md`, the key tables with downloads | `results/<experiment>/analysis/` |

Defaults: experiment `core_eval`, map 2 blocked route, seed 0, the first episode after the
change. The replay shows one representative per method by default (A\* replanning,
LSS-LRTA\* k = 30, MCTS, plain ADP, recency ADP, Q-learning, `app.replay.DEFAULT_REPLAY`); all
12 agents can be added in the sidebar. Timing experiments (`*_timing`) have no step logs and
cannot be replayed; the pages say so.

Conventions, the same as in the paper figures: one colour per agent (one hue per family, shades
for its variants, the base darkest and dashed), its own marker, d = distinct runs, NR k/n for
seeds that never recovered (never averaged in), hatched = lower bound (an episode hit the
900-step limit).

## How it is built

```
app/
  dashboard.py      entry point: navigation over the six pages
  data.py           find experiments and runs, load a run for replay (plain functions)
  replay.py         the shared timeline: frame(run, k, t), finishing order, default selection
  render.py         Matplotlib drawing: grid panel, episode-cost graph, bar chart, counter panels
  internals.py      per-episode counters from agent_log.npz
  results_data.py   rows from the analysis CSVs (no recomputation)
  story.py          title, research question, storyline and figure captions from the documents
  widgets.py        shared Streamlit pieces (pickers, the replay block, caching)
  pages/            one thin file per page
  views/            "behind the scenes" views, one per agent class
```

The logic lives in plain functions with pytest tests; the pages only lay them out. Run loading
and drawing are cached (`st.cache_data` / `st.cache_resource`).

## Extend it

**Add a "behind the scenes" view for your agent** (e.g. LRTA\*'s H table, MCTS's tree size):
1. Write `app/views/<yours>.py` with a function `view(ctx)`. `ctx` is an
   `app.internals.ViewContext`: the run, its `agent_log.npz`, the agent's name and colour, and the
   selected episode and range. Show only what your agent's `log()` actually saves.
2. Add one line to `VIEWS` in `app/views/__init__.py`, keyed by the agent's class name
   (`settings.json → agent.class`), e.g. `"LRTAStarAgent": lrta.view`.

An agent without its own view gets the generic view: every logged key and every per-episode
counter, so nothing logged is ever hidden. Today only ADP has its own view. LRTA\* and LSS-LRTA\*
already log their full H table (`h_table`), so a heat-map view would need no new runs.

**Add an agent or a parameter setting.** Register it and add it to a config
(`results/README.md`, "How to rerun"). Then:
- `analysis/plots.py`: give it a display name in `AGENT_NAMES` and a short form in
  `SHORT_NAMES`. Without them the label itself is shown.
- Its colour comes from its family automatically (next shade of the family's hue). A family has
  as many member shades as `FAMILY_SHADES` lists, minus one for the base; more agents than
  shades, more than 12 agents in total, or more than 8 agents outside every family is refused
  with a clear error rather than given an invented colour. The dashboard then colours only the
  selected agents.
- The label must read as its registry agent (`lss_lrta_k50` → `lss_lrta`):
  `analysis.plots.check_registry_names` stops `make_figures` otherwise.

**Add an algorithm family** (a method and its base version): add a `Family` to `FAMILIES` in
`analysis/families.py` and a shade list to `FAMILY_SHADES` in `analysis/plots.py` (check it with
`tests/test_analysis_palette.py`). The analysis and the Per-member page pick it up.

**Add a hypothesis result.** Write `results/<experiment>/analysis/hypotheses_<key>.csv` and a
`## <key>: …` section in `hypotheses.md` from `analysis/make_figures.py`. The Per-member page
shows it as tested as soon as the CSV exists, and the Comparison page does the same for H2 and
H5. Without the CSV a hypothesis is shown as "not tested yet", never with a verdict.

## Test it

```bash
pytest tests/test_app_*.py
```

The `test_app_*` files test the plain modules on small fake runs written with the real
`RunLogger` (`tests/app_fakes.py`). `tests/test_app_dashboard.py` runs every page headless
(`streamlit.testing.v1.AppTest`) on the committed `core_eval` results and checks the defaults and
numbers against the logs; it is skipped when `results/core_eval` is missing.
