"""Behind-the-scenes view for active ADP (agents/adp.py: plain, door-memory, recency-weighted).

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Shows only what ADPAgent.log() saved in agent_log.npz:
  - per episode: value-iteration runs (and how many were triggered by a surprise), sweeps,
    runs stopped by max_sweeps, states in the learned model, tried (s, a) pairs, pairs still
    explored optimistically (N < N_e) and N(s, a) min / mean / max over the tried pairs;
  - per step: whether value iteration ran (end_vi_time_step > 0; checked against the
    per-episode run counts before it is drawn);
  - the snapshots at the end of Phase 1, just before the change and at the end of the run.
The values U(s), the policy, the model P(s'|s,a) and N(s,a) per state are NOT saved, so they are
not drawn; the page says so.
"""

import streamlit as st

from app import render, widgets
from app.internals import (episode_series, episode_value, flagged_steps, increments,
                           per_step_flag)
from app.views.generic import snapshots_and_keys

INTRO = (
    "**What ADP does** (AIMA Ch. 22, value iteration from Ch. 17). The agent learns a model of "
    "the building from its own experience: counts N(s, a) and N(s, a, s′) give "
    "P(s′ | s, a) = N(s, a, s′) / N(s, a), and the average cost of each action. It then solves "
    "that model with value iteration, U(s) = min over a of [ c(s, a) + Σ P(s′ | s, a) U(s′) ], "
    "with the exploration function treating actions tried fewer than N_e times optimistically. "
    "Value iteration reruns on a schedule (every few steps) and at once after a surprise: a "
    "known move that suddenly has a new outcome, or a door seen in a new state.")

NOT_LOGGED = (
    "**What is and isn't logged.** Saved: the counters and snapshots shown here, and, for "
    "every step, the time spent in value iteration (which tells whether it ran). **Not saved:** "
    "the values U(s), the policy, the learned model P(s′ | s, a) and the count N(s, a) of each "
    "state. So there is no value or exploration-count heat map; it would need new logging (a "
    "change to the shared logging_utils/, with team agreement) and new runs. Which single steps "
    "ran a *triggered* rather than a scheduled value iteration is not known either (only the "
    "per-episode count is), because the schedule interval vi_every is not in settings.json.")


def variant_note(settings):
    """A sentence on what is special about this ADP version's counters (from settings.json)."""
    name = settings.get("agent", {}).get("name", "")
    params = settings.get("agent", {}).get("params", {})
    if params.get("decay") is not None:
        lam = params["decay"]
        return (f"Recency-weighted ADP (λ = {lam:g}): each update first multiplies a pair's old "
                f"counts by λ, so N(s, a) is a decayed, fractional count that tends to "
                f"1 / (1 − λ) = {1 / (1 - lam):g}; the N(s, a) chart shows decayed counts.")
    if name == "adp_door_memory":
        return ("Door-memory ADP: the state includes the last-seen status of every door, so "
                "seeing a door in a new status moves the agent into new states with no data. "
                "Watch the number of model states after the change.")
    return ("Plain ADP: one model for the old and the new building; counts from before the "
            "change keep their full weight.")


def panels(ctx):
    log = ctx.log

    def win(values):
        return ctx.window(values)[1]

    out = []
    runs, triggered = episode_series(log, "vi_runs"), episode_series(log, "vi_runs_triggered")
    if runs is not None:
        out.append({"title": "Value-iteration runs per episode", "kind": "bar",
                    "values": win(increments(runs)),
                    "part": None if triggered is None else win(increments(triggered)),
                    "part_label": "of which triggered by a surprise"})
    under = "Tried (s, a) pairs still explored optimistically (N < N_e)"
    if ctx.run.settings.get("agent", {}).get("params", {}).get("n_e") == 1:
        # N after the first try is 1 (decayed counts too: lambda * N + 1 >= 1), never < 1.
        under += ": always 0 at N_e = 1, since a tried pair has N ≥ 1"
    for name, title, kind in (("total_sweeps", "Value-iteration sweeps per episode", "bar"),
                              ("model_states", "States in the learned model (after each episode)",
                               "line"),
                              ("pairs_under_n_e", under, "line")):
        values = episode_series(log, name)
        if values is not None:
            out.append({"title": title, "kind": kind,
                        "values": win(increments(values) if kind == "bar" else values)})
    mean, lo, hi = (episode_series(log, n) for n in ("n_sa_mean", "n_sa_min", "n_sa_max"))
    if mean is not None:
        out.append({"title": "N(s, a) over the tried pairs: mean (line), min to max (band); "
                             "log scale",
                    "kind": "line", "values": win(mean), "log": True,
                    "lo": None if lo is None else win(lo), "hi": None if hi is None else win(hi)})
    ks = ctx.window(runs if runs is not None else mean)[0]
    return ks, out


def view(ctx):
    st.markdown(INTRO)
    st.caption(variant_note(ctx.run.settings))

    e = ctx.episode
    if e is None:
        st.info("This run has no episode at the selected point.")
    else:
        st.markdown(f"#### Selected episode: {where(ctx.k)} (run episode {e})")
        values = {n: episode_value(ctx.log, n, e) for n in
                  ("vi_runs", "vi_runs_triggered", "total_sweeps", "vi_capped", "model_states",
                   "pairs_under_n_e")}
        cols = st.columns(5)
        cols[0].metric("Value-iteration runs", _int(values["vi_runs"]),
                       help=f"of which triggered by a surprise: {_int(values['vi_runs_triggered'])}")
        cols[1].metric("Triggered runs", _int(values["vi_runs_triggered"]))
        cols[2].metric("Sweeps", _int(values["total_sweeps"]),
                       help=f"runs stopped by max_sweeps: {_int(values['vi_capped'])}")
        cols[3].metric("Model states", _int(values["model_states"]),
                       help="after this episode")
        cols[4].metric("Pairs with N < N_e", _int(values["pairs_under_n_e"]),
                       help="tried pairs still explored optimistically, after this episode")
        try:
            flags = per_step_flag(ctx.run, ctx.log)
        except ValueError as err:
            st.warning(f"Per-step value-iteration marks not shown: {err}")
        else:
            steps = flagged_steps(ctx.run, flags, e)
            n = ctx.run.episode_slice(e).stop - ctx.run.episode_slice(e).start
            widgets.show_figure(render.draw_step_strip(
                flags[ctx.run.episode_slice(e)], ctx.color,
                f"Value iteration ran at {len(steps)} of the episode's {n} steps"))

    st.markdown("#### Episode by episode")
    ks, out = panels(ctx)
    if out:
        widgets.show_figure(render.draw_counter_panels(ks, out, ctx.color, ctx.k))
    st.info(NOT_LOGGED)
    snapshots_and_keys(ctx)


def where(k):
    """'Phase-2 episode 0' or '3 episodes before the change'."""
    if k >= 0:
        return f"Phase-2 episode {k}"
    return f"{-k} episode{'s' if k < -1 else ''} before the change"


def _int(value):
    return "–" if value is None else f"{value:g}"
