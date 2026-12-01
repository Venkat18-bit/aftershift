"""AfterShift dashboard (team plan section 7). Entry point:

    streamlit run app/dashboard.py          (from the repository root, virtual environment active)

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead); each member can add a
"behind the scenes" view for their own agent.

The dashboard only READS saved results in results/ (it never runs agents or changes results).
Pages:
    Overview -- research question, key numbers from the analysis CSVs, the storyline (landing page)
    Replay   -- synchronized panels replaying the same logged run, one per agent
    Behind the scenes -- one agent's logged internals (agent_log.npz); a view per agent class
    Comparison -- one metric across agents with 95% CIs; status of the cross-member H2 and H5
    Per member -- one algorithm family next to its own base: replay, metrics, own hypotheses
    Results    -- the analysis figures with their captions, the hypotheses, the key tables
    (Behind the scenes, Comparison, Per member and Results follow in the next steps.)
Logic lives in plain, tested modules (app/data.py, app/replay.py, app/render.py); the pages and
app/widgets.py only lay it out.
"""

import sys
from pathlib import Path

# `streamlit run app/dashboard.py` puts app/ on the import path, not the repository root that
# holds analysis/, sim/ and logging_utils/. Add the root (pathlib: Windows and macOS alike).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AfterShift dashboard", layout="wide")

PAGES = Path(__file__).parent / "pages"
st.navigation([
    st.Page(PAGES / "overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page(PAGES / "replay.py", title="Replay", icon=":material/play_circle:"),
    st.Page(PAGES / "behind.py", title="Behind the scenes", icon=":material/memory:"),
    st.Page(PAGES / "comparison.py", title="Comparison", icon=":material/bar_chart:"),
    st.Page(PAGES / "member.py", title="Per member", icon=":material/groups:"),
    st.Page(PAGES / "results.py", title="Results", icon=":material/insert_chart:"),
]).run()
