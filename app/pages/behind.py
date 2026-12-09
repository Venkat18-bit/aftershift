"""Behind the scenes: what one agent's internals log (agent_log.npz) shows, episode by episode.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead); each member owns the view of
their own agent in app/views/.
"""

import streamlit as st

from app import widgets
from app.internals import ViewContext
from app.render import styles_for
from app.replay import cost_window, offset_range
from app.views import view_for

WINDOWS = ("around the change", "whole run")

widgets.header("Behind the scenes")
st.caption("One agent's own record of its computation (agent_log.npz of the run): only what the "
           "agent logged is shown. Pick the run in the sidebar.")

index = widgets.experiment_picker()
if index is None:
    st.stop()
if not index.detailed:
    st.info("This experiment has no agent logs (timing runs). Choose a detailed experiment such "
            "as core_eval.")
    st.stop()

scenario, seed = widgets.run_picker(index, key="behind")
available = index.agents_with_runs(scenario, seed)
label = st.sidebar.selectbox("Agent", available, key="behind_agent",
                             format_func=lambda a: styles_for(index.agents, [a])[a][2])
style = styles_for(index.agents, [label])[label]
info = index.run(scenario, label, seed)
run = widgets.cached_run(str(info.run_dir))
log = widgets.cached_agent_log(str(info.run_dir))
if log is None:
    st.info("This run has no agent_log.npz.")
    st.stop()

k_min, k_max = offset_range([run])
k = st.slider("Episode, counted from the change (0 = first episode after it)", k_min, k_max,
              value=0, key="behind_k")
window = st.radio("Episodes in the charts", WINDOWS, horizontal=True, key="behind_window")
k_from, k_to = cost_window(k, k_min, k_max, before=20, after=30) if window == WINDOWS[0] \
    else (k_min, k_max)

agent = run.settings.get("agent", {})
params = ", ".join(f"{p} = {v}" for p, v in agent.get("params", {}).items()) or "none"
st.markdown(f"### {style[2]}")
st.caption(f"{agent.get('class', '?')} · registry name {agent.get('name', '?')} · logged "
           f"parameters: {params}")
if info.problem:
    st.warning(f"This run is excluded from the statistics ({info.problem}).")

view_for(agent.get("class"))(ViewContext(run=run, log=log, label=label, name=style[2],
                                         color=style[0], k=k, k_from=k_from, k_to=k_to))
