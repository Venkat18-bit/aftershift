"""Comparison: one metric, one scenario, any set of agents, with 95% CIs and distinct runs.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Every number is read from the analysis CSVs (app/results_data.py); nothing is recomputed.
"""

import streamlit as st

from analysis.families import HYPOTHESES
from analysis.plots import MAIN_SCENARIO
from app import render, widgets
from app.data import default_choice, scenario_label
from app.replay import default_selection
from app.results_data import (ANALYSIS_DIR, DEFAULT_METRIC, METRICS, REQUIREMENTS, comparison,
                              display_rows, hypothesis_status)

widgets.header("Comparison")
st.caption("Pick a scenario, a metric and the agents. Means over the 10 evaluation seeds with "
           "95% Student-t intervals, from results/<experiment>/analysis/; d = distinct runs "
           "among the seeds (at p = 0 several seeds can give the same run).")

index = widgets.experiment_picker()
if index is None:
    st.stop()
analysis_dir = index.exp_dir / ANALYSIS_DIR
if not (analysis_dir / "table_stats.csv").is_file():
    st.info(f"No analysis for {index.exp_dir.name} yet. Build it with "
            f"`python -m analysis.make_figures --experiment {index.exp_dir.name}`.")
    st.stop()

c = st.columns([2, 2])
scenario = c[0].selectbox("Scenario", index.scenarios, format_func=scenario_label,
                          index=index.scenarios.index(default_choice(index.scenarios,
                                                                     MAIN_SCENARIO)),
                          key="cmp_scenario")
metrics = list(METRICS)
metric = c[1].selectbox("Metric", metrics, format_func=lambda m: METRICS[m]["label"],
                        index=metrics.index(DEFAULT_METRIC), key="cmp_metric")
try:
    names = {a: s[2] for a, s in render.styles_for(index.agents, index.agents).items()}
except ValueError:
    names = {}
agents = st.multiselect("Agents", index.agents, default=default_selection(index.agents),
                        key="cmp_agents", format_func=lambda a: names.get(a, a))

spec = METRICS[metric]
rows, missing = comparison(analysis_dir, scenario, metric, agents)
if missing:
    st.caption("No row for: " + ", ".join(names.get(a, a) for a in missing)
               + (" (latency comes from the timing runs; build them with --timing)."
                  if spec["source"] == "latency" else "."))
if rows:
    try:
        styles = render.styles_for(index.agents, [r["agent"] for r in rows])
    except ValueError as err:
        st.warning(f"{err}. Select fewer agents.")
        st.stop()
    left, right = st.columns([3, 2], gap="large")
    with left:
        widgets.show_figure(render.draw_ci_bars(
            rows, styles, spec["unit"] + (" (log scale)" if spec["source"] == "latency" else ""),
            title=f"{spec['label']} · {scenario_label(scenario)}",
            log=spec["source"] == "latency",
            interval_label="95% t-CI" if spec["source"] == "stats" else spec["interval"]),
            dpi=130)
    with right:
        if spec["source"] == "latency":
            st.markdown(
                "**Why no t-interval for latency.** Latency comes from the `--timing` runs, "
                "which keep per-run statistics only (count, mean, median, 95th percentile and "
                "max of each run), not every step. The mean and max over the 10 seeds are exact; "
                "a median or 95th percentile cannot be pooled, so the bar is the median of the "
                "10 runs' values, and the line is their range.")
        else:
            st.markdown(
                "**How to read it.** Bar = mean over the seeds; line = 95% t-interval; "
                "d = number of distinct runs among the seeds (a CI on few distinct runs is too "
                "narrow, see the note). Hatched = lower bound: some of those episodes hit the "
                "step limit. NR k/n = k of n seeds never recovered within the 100 Phase-2 "
                "episodes; it is never averaged in as a number.")
    st.dataframe(display_rows(rows, metric, names), hide_index=True)
else:
    st.info("No rows for this selection.")

st.divider()
st.markdown("#### Cross-member hypotheses")
for key in REQUIREMENTS:
    status = hypothesis_status(key, index.config, index.scenarios, analysis_dir)
    with st.container(border=True):
        st.markdown(f"**{key}.** {HYPOTHESES[key]}")
        if status["status"] == "tested":
            st.markdown(f":green-badge[analysis output present] see `{status['output']}`")
        else:
            st.markdown(":gray-badge[:material/hourglass_empty: not tested yet]")
        st.caption(f"Needs {status['needs']}. In {index.exp_dir.name}: "
                   + "; ".join(status["missing"]) + ".")
