"""Shared Streamlit pieces of the dashboard: experiment / run pickers, cached loading, and the
synchronized replay block (panels + episode-cost graph + play / pause / step / jump controls).

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Kept thin: every decision is a plain, tested function in app/data.py, app/replay.py or
app/render.py; this module only lays them out. Several pages may show a replay block at once
(Replay, Per member): each gets its own `key`, so their timelines are independent.
"""

import io

import streamlit as st

from analysis.plots import MAIN_SCENARIO
from app import render
from app.data import (RESULTS_ROOT, SUMMARY_CSV, default_choice, index_experiment,
                      list_experiments, load_agent_log, load_replay_run, scenario_label)
from app.replay import (MOVING, NO_EPISODE, REACHED_GOAL, TIMED_OUT, card_rows, clamp,
                        cost_window,
                        episode_costs, finishing_order, frame, grid_codes, jump_to_change,
                        max_steps, offset_range, play_tick, progress, sync_length)
from app.story import NOTES, TEAM_DOC, project_title, read_text, storyline_message

DEFAULT_EXPERIMENT = "core_eval"
PANEL_DPI = 100            # default PNG resolution (cards use their layout's dpi)
TICK_SECONDS = 0.5         # playback interval (drawing 4 panels takes about 0.3 s)
SPEEDS = (1, 5, 25)        # steps per tick (plain ADP's 900-step timeout: ~18 s at 25)


# ---------- cached loading (read-only: nothing here is ever modified) ----------

@st.cache_data(show_spinner=False)
def _cached_index(exp_dir: str, summary_mtime: float):
    """Keyed on summary.csv's modification time too: a new sweep shows up without a restart."""
    return index_experiment(exp_dir)


def get_index(name):
    exp_dir = RESULTS_ROOT / name
    return _cached_index(str(exp_dir), (exp_dir / SUMMARY_CSV).stat().st_mtime)


@st.cache_resource(show_spinner="Loading the logged run…", max_entries=48)
def cached_run(run_dir: str):
    """One copy shared by every rerun and page (cache_resource does not copy); never modified."""
    return load_replay_run(run_dir)


@st.cache_data(show_spinner=False, max_entries=256)
def _cost_graph_png(run_dirs: tuple, labels: tuple, all_agents: tuple, k: int, k_min: int,
                    k_max: int):
    """The episode-cost graph as PNG bytes. It changes only with the episode shown, so playback
    within an episode never redraws it."""
    runs = {a: cached_run(d) for a, d in zip(labels, run_dirs)}
    k_from, k_to = cost_window(k, k_min, k_max)
    series = {a: episode_costs(r, k_from, k_to) for a, r in runs.items()}
    return _png(render.draw_episode_costs(series, render.styles_for(all_agents, labels), k))


@st.cache_resource(show_spinner=False, max_entries=48)
def cached_agent_log(run_dir: str):
    """agent_log.npz of a run (None for timing runs); shared, never modified."""
    return load_agent_log(run_dir)


def _png(fig, dpi=PANEL_DPI):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    render.close(fig)
    return buf.getvalue()


def show_figure(fig, dpi=PANEL_DPI):
    """Show a Matplotlib figure at the column's width (as a PNG) and close it."""
    st.image(_png(fig, dpi=dpi), width="stretch")


# ---------- header ----------

@st.cache_data(show_spinner=False)
def _header_text(doc_mtime: float, notes_mtime: float):
    """(paper title, one-line storyline), read from the team document and the analysis notes
    (keyed on their modification times, so an edit of the notes shows up)."""
    return project_title(read_text(TEAM_DOC)), storyline_message(read_text(NOTES))


def _mtime(path):
    return path.stat().st_mtime if path.exists() else 0.0


def header(page_title):
    """The same header on every page: paper title, page title, the storyline in one line."""
    title, message = _header_text(_mtime(TEAM_DOC), _mtime(NOTES))
    st.caption(title or "AfterShift")
    st.title(page_title)
    if message:
        st.markdown(f"**{message}**")
    st.divider()


# ---------- pickers ----------

def experiment_picker():
    """Sidebar choice of the experiment folder (default core_eval). Returns its index, or None."""
    names = list_experiments()
    if not names:
        st.error(f"No experiments found in {RESULTS_ROOT}. Run the experiments first "
                 "(results/README.md, 'How to rerun').")
        return None
    name = st.sidebar.selectbox("Experiment", names,
                                index=names.index(default_choice(names, DEFAULT_EXPERIMENT)),
                                key="experiment")
    index = get_index(name)
    if index.config.get("seed_set") == "dev":
        st.sidebar.warning("Development seeds: for tuning only, never reported as results.")
    if not index.detailed:
        st.sidebar.info("Timing runs: no step logs, so these runs cannot be replayed.")
    if st.sidebar.button("Reload results", help="Read results/ again (after a new sweep)."):
        st.cache_data.clear()
        st.cache_resource.clear()
    return index


def run_picker(index, key):
    """Scenario and seed (defaults: map 2 blocked route, seed 0). Returns (scenario, seed)."""
    scenario = st.sidebar.selectbox(
        "Scenario", index.scenarios,
        index=index.scenarios.index(default_choice(index.scenarios, MAIN_SCENARIO)),
        format_func=scenario_label, key=f"{key}_scenario")
    seeds = index.seeds(scenario)
    seed = st.sidebar.selectbox("Seed", seeds, index=seeds.index(default_choice(seeds, 0)),
                                key=f"{key}_seed")
    return scenario, seed


# ---------- the race view ----------

# Status badge: text + icon always, colour only as a second cue (never colour alone).
BADGES = {MOVING: ("moving", ":material/directions_walk:", "gray"),
          REACHED_GOAL: ("reached goal", ":material/flag:", "green"),
          TIMED_OUT: ("timed out", ":material/timer_off:", "red"),
          NO_EPISODE: ("no episode", ":material/block:", "gray")}


def _finishing_line(order, styles):
    """One line: who has finished so far, then timed out / still moving. Labelled as ONE run."""
    name = {a: s[2] for a, s in styles.items()}
    parts = [f"{place}. {name[a]} — {steps} steps" for place, a, steps in order["finished"]]
    text = " · ".join(parts) if parts else "nobody has reached the goal yet"
    if order["timed_out"]:
        text += " · timed out: " + ", ".join(f"{name[a]} ({n})" for a, n in order["timed_out"])
    if order["moving"]:
        text += " · still moving: " + ", ".join(name[a] for a in order["moving"])
    st.markdown(f"**Finishing order:** {text}")
    st.caption("This seed, this episode only: one run, not a result. Means over the 10 seeds "
               "are on the Results page.")


# Card layouts: cards per row, panel PNG resolution, compact styling. "one row" shows up to 4
# compact cards side by side (a 5th agent wraps); "2 per row" is large, for a projector.
LAYOUTS = {"one row": {"per_row": 4, "dpi": 100, "compact": True},
           "2 per row": {"per_row": 2, "dpi": 150, "compact": False}}
DEFAULT_LAYOUT = "one row"


def badge_markdown(status):
    """Inline status badge, e.g. ':green-badge[:material/flag: reached goal]'."""
    label, icon, color = BADGES[status]
    return f":{color}-badge[{icon} {label}]"


def _agent_card(card_key, run, f, style, show_episode, dpi):
    """One agent's card: name + status badge on one line, grid, the three counters on one line,
    a thin progress bar to the logged step limit, and a short caption."""
    color, _, name = style
    limit = max_steps(run)
    with st.container(border=True, key=card_key):
        st.markdown(f"**{name}** &nbsp; {badge_markdown(f.status)}")
        st.image(_png(render.draw_grid(run.map, f, grid_codes(run.map, f.doors, f.route,
                                                               f.robot), color), dpi=dpi),
                 width="stretch")
        m = st.columns(3, gap="small")
        m[0].metric("Cost", f"{f.cost:g}", help="Sum of the logged step costs this episode "
                    "(move cost, plus the penalty for a failed move)")
        m[1].metric("Steps", f.steps, help="Steps taken so far this episode")
        m[2].metric("Blocked", f.blocked_total,
                    help=f"Failed moves this episode: {f.blocked_wall} into a wall, "
                         f"{f.blocked_door} into a closed door")
        notes = [render.status_text(f)]
        if limit:
            st.progress(progress(f, limit))
            notes.append(f"{f.steps} / {limit} steps (step limit)")
        seen = ", ".join(f"{d} {'open' if o else 'closed'}" for d, o in sorted(f.doors_seen.items()))
        if seen:
            notes.append(f"sees: {seen}")
        if show_episode and f.episode is not None:
            notes.append(f"run episode {f.episode}")
        st.caption(" · ".join(notes))


# ---------- the replay block ----------

def _state(key):
    """Session-state names of one replay block."""
    return {n: f"{key}_{n}" for n in ("k", "t", "playing", "speed", "signature")}


def layout_picker(key):
    """Sidebar switch between compact cards in one row and large cards, 2 per row."""
    return st.sidebar.radio("Card layout", list(LAYOUTS), index=list(LAYOUTS).index(DEFAULT_LAYOUT),
                            key=f"{key}_layout", horizontal=True,
                            help="One row: up to 4 compact cards side by side (more agents wrap "
                                 "to the next row). 2 per row: large cards, for a projector.")


def replay_block(index, scenario, seed, labels, key, layout=DEFAULT_LAYOUT):
    """Synchronized replay of the SAME logged scenario and seed by every agent in `labels`."""
    layout = LAYOUTS[layout]
    labels = [a for a in labels if index.run(scenario, a, seed) is not None]
    if not labels:
        st.info("No agent selected that has a run of this scenario and seed.")
        return
    try:
        styles = render.styles_for(index.agents, labels)
    except ValueError as err:
        st.warning(f"{err}. Select fewer agents.")
        return
    infos = {a: index.run(scenario, a, seed) for a in labels}
    for a, info in infos.items():
        if info.problem:
            st.warning(f"{styles[a][2]}: this run is excluded from the statistics "
                       f"({info.problem}). It is shown, but read it with care.")
    try:
        runs = {a: cached_run(str(info.run_dir)) for a, info in infos.items()}
    except (FileNotFoundError, ValueError) as err:
        st.error(f"Cannot replay: {err}")
        return
    k_min, k_max = offset_range(list(runs.values()))
    taus = {r.tau for r in runs.values()}
    s = _state(key)

    # A new scenario / seed / agent set starts at the change, paused.
    signature = (str(index.exp_dir), scenario, seed, tuple(labels))
    if st.session_state.get(s["signature"]) != signature:
        st.session_state[s["signature"]] = signature
        st.session_state[s["k"]], st.session_state[s["t"]] = jump_to_change()
        st.session_state[s["playing"]] = False
    st.session_state.setdefault(s["speed"], SPEEDS[0])
    st.session_state[s["k"]] = clamp(st.session_state[s["k"]], k_min, k_max)

    # Each card's border in its agent's colour (the containers carry the class st-key-<key>).
    css = "".join(f".st-key-{key}_card_{i} {{border: 3px solid {styles[a][0]} !important;}}"
                  for i, a in enumerate(labels))
    if layout["compact"]:
        # Compact cards: smaller (still clearly readable) metric numbers and labels. Scoped to
        # this block's cards only.
        cards = f'[class*="st-key-{key}_card_"]'
        css += (f'{cards} [data-testid="stMetricValue"] {{font-size: 1.4rem; line-height: 1.25;}}'
                f'{cards} [data-testid="stMetricLabel"] p {{font-size: 0.8rem;}}')
    st.html(f"<style>{css}</style>")
    st.image(_png(render.grid_legend()), width="stretch")
    st.caption("Every panel replays the agent's own logged run of the same scenario and seed; "
               "nothing is simulated again. Door colours show the TRUE door state; the robot "
               "only sees doors next to it ('sees' under each panel)."
               + ("" if len(taus) == 1 else
                  f" The change happens at different episodes (τ = {sorted(taus)}); the "
                  "panels are aligned on the change."))

    # Callbacks run before the next script run, so they may set slider values.
    def on_episode_change():
        st.session_state[s["t"]] = 0

    def on_jump():
        st.session_state[s["k"]], st.session_state[s["t"]] = jump_to_change()
        st.session_state[s["playing"]] = False

    def on_step(delta):
        length = sync_length(list(runs.values()), st.session_state[s["k"]])
        st.session_state[s["t"]] = clamp(st.session_state[s["t"]] + delta, 0, length)
        st.session_state[s["playing"]] = False

    def on_end():
        st.session_state[s["t"]] = sync_length(list(runs.values()), st.session_state[s["k"]])
        st.session_state[s["playing"]] = False

    @st.fragment(run_every=TICK_SECONDS if st.session_state[s["playing"]] else None)
    def timeline():
        k = st.session_state[s["k"]]
        length = sync_length(list(runs.values()), k)
        st.session_state[s["t"]] = clamp(st.session_state[s["t"]], 0, length)
        if st.session_state[s["playing"]]:
            t, finished = play_tick(st.session_state[s["t"]], length, st.session_state[s["speed"]])
            st.session_state[s["t"]] = t
            if finished:                      # stop the timer: needs a full rerun
                st.session_state[s["playing"]] = False
                st.rerun()

        st.slider("Episode, counted from the change (0 = first episode after it; "
                  "negative = before it)", k_min, k_max, key=s["k"],
                  on_change=on_episode_change)

        # Icon-only buttons (never truncated); the tooltip says exactly what each one does.
        c = st.columns([1, 1, 1, 1, 1, 5], vertical_alignment="bottom")
        c[0].button("", icon=":material/restart_alt:", key=f"{key}_jump", on_click=on_jump,
                    help="Jump to the change: first step of the first episode after it")
        c[1].button("", icon=":material/chevron_left:", key=f"{key}_back", on_click=on_step,
                    args=(-1,), help="One step back")
        playing = st.session_state[s["playing"]]
        if c[2].button("", icon=":material/pause:" if playing else ":material/play_arrow:",
                       key=f"{key}_play", type="primary",
                       help="Pause" if playing else "Play: advance by the chosen steps per "
                       "tick until the longest agent's episode ends"):
            if not playing and st.session_state[s["t"]] >= length:
                st.session_state[s["t"]] = 0          # play again from the start
            st.session_state[s["playing"]] = not playing
            st.rerun()                                 # full rerun: switches the timer on/off
        c[3].button("", icon=":material/chevron_right:", key=f"{key}_fwd", on_click=on_step,
                    args=(1,), help="One step forward")
        c[4].button("", icon=":material/last_page:", key=f"{key}_end", on_click=on_end,
                    help="Jump to the last step of the longest episode")
        c[5].segmented_control("Steps per tick", SPEEDS, key=s["speed"], required=True,
                               help="How many logged steps playback advances per tick")

        if length == 0:
            st.info("No agent has an episode here.")
            return
        st.slider(f"Step (0 = start of the episode; the longest agent needs {length})",
                  0, length, key=s["t"], disabled=st.session_state[s["playing"]])
        t = st.session_state[s["t"]]

        frames = {a: frame(runs[a], k, t) for a in labels}
        if k >= 0:
            where = f"Phase-2 episode {k} (episode {k} after the change)"
        else:
            where = f"{-k} episode{'s' if k < -1 else ''} before the change"
        # The run's own episode number once, when all agents share it (the usual case).
        episodes = {f.episode for f in frames.values() if f.episode is not None}
        same = f" · run episode {episodes.pop()}" if len(episodes) == 1 and len(taus) == 1 else ""
        st.markdown(f"**{where}**{same} · step {t}")
        _finishing_line(finishing_order(frames), styles)

        per_row = layout["per_row"]
        for row in card_rows(labels, per_row):
            cols = st.columns(per_row)      # a short last row keeps the same card width
            for col, a in zip(cols, row):
                with col:
                    _agent_card(f"{key}_card_{labels.index(a)}", runs[a], frames[a], styles[a],
                                show_episode=not same, dpi=layout["dpi"])

        st.image(_cost_graph_png(tuple(str(infos[a].run_dir) for a in labels), tuple(labels),
                                 tuple(index.agents), k, k_min, k_max), width="stretch")

    timeline()
