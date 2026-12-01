"""Generic behind-the-scenes view: for any agent without its own view. It shows everything the
agent's log() saved, and nothing else: every per-episode counter (increments for counters that
only grow, levels otherwise), the phase snapshots and the full list of keys.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)
"""

import streamlit as st

from app import render, widgets
from app.internals import (CUMULATIVE, describe_keys, episode_counters, episode_series,
                           increments, snapshot_rows)


def counter_panels(ctx, names):
    """Panels for render.draw_counter_panels: per-episode increments for cumulative counters,
    levels otherwise, restricted to the selected episode range."""
    panels = []
    for name in names:
        values = episode_series(ctx.log, name)
        if values is None:
            continue
        cumulative = name in CUMULATIVE
        ks, shown = ctx.window(increments(values) if cumulative else values)
        panels.append({"title": f"{name} per episode" if cumulative else f"{name} after each episode",
                       "values": shown, "kind": "bar" if cumulative else "line"})
    return ks if panels else None, panels


def snapshots_and_keys(ctx):
    rows = snapshot_rows(ctx.log)
    if rows:
        st.markdown("**Snapshots at the phase boundaries** (the agent's log() at that moment)")
        st.dataframe(rows, hide_index=True)
    with st.expander("Every key in agent_log.npz"):
        st.dataframe(describe_keys(ctx.log), hide_index=True)


def view(ctx):
    st.info("This agent has no dedicated view yet: shown is everything its log() saved. Its "
            "owner can add a view in app/views/ (see app/views/__init__.py).")
    ks, panels = counter_panels(ctx, episode_counters(ctx.log))
    if panels:
        widgets.show_figure(render.draw_counter_panels(ks, panels, ctx.color, ctx.k))
    else:
        st.caption("No per-episode counters were logged for this agent.")
    snapshots_and_keys(ctx)
