"""Replay page: the same logged scenario and seed, replayed by every agent side by side.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)
"""

import streamlit as st

from app import widgets
from analysis.plots import AGENT_NAMES
from app.replay import default_selection

widgets.header("Replay")
st.caption("Pick a scenario and seed in the sidebar. Each panel replays one agent's logged run "
           "(results/<experiment>/…/steps.csv.gz) step by step; the counters are sums over the "
           "logged steps. Default: map 2, blocked route, seed 0, the first episode after the "
           "change.")

index = widgets.experiment_picker()
if index is None:
    st.stop()
if not index.detailed:
    st.info("This experiment has no step logs (timing runs), so it cannot be replayed. "
            "Choose a detailed experiment such as core_eval.")
    st.stop()

scenario, seed = widgets.run_picker(index, key="replay")
available = index.agents_with_runs(scenario, seed)
labels = st.sidebar.multiselect(
    "Agents", available, default=default_selection(available), key="replay_agents",
    format_func=lambda a: AGENT_NAMES.get(a, a),
    help="All agents of the experiment with a run of this scenario and seed (config order). "
         "Default: one representative per method; add any of the others.")

layout = widgets.layout_picker(key="replay")
widgets.replay_block(index, scenario, seed, labels, key="replay", layout=layout)
