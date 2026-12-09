"""Overview (landing page): the research question, the key numbers and the storyline.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Every text and number here is READ from the project's files at runtime (app/story.py,
app/results_data.py): the research question from the team document, the storyline from the
analysis notes, the numbers from the analysis CSVs. Nothing is typed into this page.
"""

import streamlit as st

from app import widgets
from app.results_data import ANALYSIS_DIR, key_numbers
from app.story import NOTES, TEAM_DOC, read_text, research_question, storyline

widgets.header("Overview")

question = research_question(read_text(TEAM_DOC))
if question:
    st.markdown(f"**Research question.** {question}")

index = widgets.experiment_picker()
if index is None:
    st.stop()

cards, missing = key_numbers(index.exp_dir / ANALYSIS_DIR)
if cards:
    st.markdown(f"#### Key numbers · {index.exp_dir.name}")
    for col, card in zip(st.columns(len(cards)), cards):
        with col:
            st.metric(card["label"], card["value"], border=True)
            st.caption(f"{card['detail']} Source: `{card['source']}`.")
if missing or not cards:
    st.caption(f"Not shown (their rows are not in {index.exp_dir.name}/{ANALYSIS_DIR}/): "
               + (", ".join(missing) if missing else "all")
               + ". Run `python -m analysis.make_figures --experiment "
               + f"{index.exp_dir.name}` to build them.")

st.page_link("pages/replay.py", label="Watch it happen: replay the change, map 2, blocked route",
             icon=":material/play_circle:")

story = storyline(read_text(NOTES))
if story:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### The storyline")
        st.markdown(story["points"])
    if story["caveats"]:
        with right:
            with st.container(border=True):
                st.markdown(f"#### {story['caveats_title']}")
                st.markdown(story["caveats"])
    st.caption("Read from paper/notes/member3_analysis_notes.md, section "
               "'Storyline for the presentation and paper'.")
