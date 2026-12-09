"""Matplotlib drawing for the dashboard: the grid panel of one agent, the episode-cost graph and a
bar chart with 95% CIs. No Streamlit here: every function returns a Figure, which the page shows
and then closes.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Same visual conventions as the analysis figures (analysis/plots.py), so the dashboard and the
paper read alike:
  - one fixed colour per agent, by its position in the experiment's FULL agent list (validated
    categorical palette). A filter never repaints the agents that stay; more than 8 agents are
    never given an invented 9th colour (styles_for raises, the page asks for a smaller selection);
  - x = episode that timed out at the step limit (its cost is a lower bound); hatched bar = lower
    bound; "NR k/n" = seeds that never recovered (never drawn as a number); d = distinct runs;
  - text in the text inks, never in the series colour; closed doors in the status "critical" red
    with their letter, so colour never carries the meaning alone.
"""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

# analysis.plots selects the Agg backend (no window; the same on Windows and macOS).
from analysis.plots import (GRID, LOG_SPAN, LOWER_BOUND_HATCH, NR_COLOR, SURFACE, TEXT, TEXT_2,
                            _style, agent_styles, draw_hbars, line_kw)
from app.replay import (DOOR_CLOSED, DOOR_OPEN, FLOOR, GOAL, ROBOT, ROUTE, START, WALL,
                        TIMED_OUT, REACHED_GOAL)

WALL_COLOR = "#5c5c5c"        # neutral, recedes behind the route
DOOR_CLOSED_COLOR = "#dc3c3d"  # dataviz status "critical" (fixed, not a categorical slot)
ROUTE_TINT = 0.35             # route = 35% agent colour on the white surface


# ---------- colours ----------

def styles_for(all_agents, selected):
    """{label: (colour, marker, display name)} for the selected agents.

    Colours come from the experiment's FULL agent list (family shade + marker, analysis.plots), so
    they match the analysis figures and stay put when agents are (de)selected; core_eval's 12
    agents all have one. An experiment the palette cannot colour as a whole (e.g. tune_dev: 13
    variants of one family) falls back to colouring the selection; if even that is too many,
    agent_styles raises and the page asks for fewer agents."""
    try:
        styles = agent_styles(list(all_agents))
    except ValueError:
        styles = agent_styles(list(selected))
    return {a: styles[a] for a in selected}


def tint(color, amount=ROUTE_TINT):
    """`color` mixed into the white surface: amount 1 = the colour, 0 = white."""
    c = np.array(to_rgb(color))
    return tuple(amount * c + (1 - amount) * np.ones(3))


def rgb_image(codes, agent_color):
    """(rows, cols, 3) RGB picture of grid_codes. The robot's cell is painted as route (the robot
    itself is drawn on top as a dot); S, G and open doors are floor, their letters are drawn on
    top."""
    floor = to_rgb(SURFACE)
    lookup = {WALL: to_rgb(WALL_COLOR), FLOOR: floor, DOOR_OPEN: floor,
              ROUTE: tint(agent_color), START: floor, GOAL: floor,
              DOOR_CLOSED: to_rgb(DOOR_CLOSED_COLOR), ROBOT: tint(agent_color)}
    img = np.zeros(codes.shape + (3,))
    for code, rgb in lookup.items():
        img[codes == code] = rgb
    return img


# ---------- the grid panel ----------

def counters_text(frame):
    """One line under the panel, e.g. 'cost 904 · 900 steps · blocked 4 (wall 3, door 1)'."""
    if frame.episode is None:
        return "no episode here"
    return (f"cost {frame.cost:g} · {frame.steps} steps · blocked {frame.blocked_total} "
            f"(wall {frame.blocked_wall}, door {frame.blocked_door})")


def status_text(frame):
    if frame.episode is None:
        return "no episode at this point of the run"
    if frame.status == TIMED_OUT:
        return f"timed out after {frame.episode_length} steps"
    if frame.status == REACHED_GOAL:
        return f"reached goal in {frame.episode_length} steps"
    return f"step {frame.steps} of {frame.episode_length}"


def draw_grid(map_data, frame, codes, color, size=3.2):
    """One agent's grid at `frame` (codes = replay.grid_codes of that frame). Only the picture:
    the agent's name, counters and status are shown by the dashboard card around it, in large
    text that reads on a projector."""
    _style()
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    ax.imshow(rgb_image(codes, color), interpolation="nearest")
    rows, cols = codes.shape
    # Thin cell lines; no axes, ticks or data grid (it is a picture, not a chart).
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for letter, cell in (("S", map_data.start), ("G", map_data.goal)):
        ax.text(cell[1], cell[0], letter, ha="center", va="center", fontsize=8,
                fontweight="bold", color=TEXT)
    for door_id, door in map_data.doors.items():
        r, c = door.cell
        closed = codes[r, c] == DOOR_CLOSED
        if not closed:   # open door: outlined, so it is still visible as a door
            ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False,
                                   edgecolor=TEXT_2, linewidth=0.8, linestyle="--"))
        ax.text(c, r, door_id, ha="center", va="center", fontsize=8, fontweight="bold",
                color=SURFACE if closed else TEXT_2)
    if frame.robot is not None:
        r, c = frame.robot
        ax.add_patch(Circle((c, r), 0.36, facecolor=color, edgecolor=TEXT, linewidth=1.2,
                            zorder=5))
    return fig


def grid_legend(width=7.0):
    """A small key for the grid panels (shown once, not in every panel). Three columns over two
    rows, so it fits any page width without being cut off."""
    _style()
    fig, ax = plt.subplots(figsize=(width, 0.55))
    ax.axis("off")
    handles = [Patch(color=WALL_COLOR, label="wall"),
               Patch(facecolor=DOOR_CLOSED_COLOR, label="closed door (true state)"),
               Patch(facecolor=SURFACE, edgecolor=TEXT_2, linestyle="--", label="open door"),
               Patch(color=tint(TEXT_2), label="route this episode (agent's colour)"),
               Line2D([], [], marker="o", linestyle="none", markerfacecolor=TEXT_2,
                      markeredgecolor=TEXT, markersize=8, label="robot")]
    ax.legend(handles=handles, loc="center left", ncol=3, fontsize=8, handlelength=1.2,
              columnspacing=1.5)
    return fig


# ---------- the episode-cost graph ----------

def draw_episode_costs(series, styles, k_current, size=(9.0, 2.8)):
    """Episode cost around the change, one line per agent.

    series -- {label: (ks, costs, oracle, success)} from replay.episode_costs
    k_current -- episode shown in the panels (marked by a vertical line and a dot per agent)
    The change sits between k = -1 and k = 0. Timed-out episodes get an x (cost = lower bound).
    Log y-axis when the costs span more than LOG_SPAN x, as in figure 1."""
    _style()
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    all_values, any_timeout, oracle_drawn = [], False, False
    handles = []                     # legend: agents first, then oracle, timeout, current episode
    for label, (ks, costs, oracle, success) in series.items():
        if not len(ks):
            continue
        color, marker, name = styles[label]
        ax.plot(ks, costs, color=color, linewidth=1.5, **line_kw(label, marker))
        handles.append(Line2D([], [], color=color, linewidth=1.5, label=name,
                              **line_kw(label, marker, legend=True)))
        failed = ~success
        if failed.any():
            any_timeout = True
            ax.plot(ks[failed], costs[failed], linestyle="none", marker="x", markersize=7,
                    markeredgewidth=1.6, color=TEXT)
        at = ks == k_current
        if at.any():
            ax.plot(ks[at], costs[at], linestyle="none", marker="o", markersize=8,
                    markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
        if not oracle_drawn:   # the oracle is the true map's best route: the same for every agent
            oracle_line = ax.step(ks, oracle, where="mid", color=TEXT, linestyle="--",
                                  linewidth=1.0, label="oracle (best route on the true map)")
            oracle_drawn = True
            all_values.append(oracle)
        all_values.append(costs)
    if not all_values:
        ax.text(0.5, 0.5, "no episodes in this range", transform=ax.transAxes, ha="center",
                color=TEXT_2)
        return fig
    values = np.concatenate(all_values)
    if np.nanmax(values) / max(np.nanmin(values), 1e-9) > LOG_SPAN:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("episode cost (log scale)")
    else:
        ax.set_ylim(0, np.nanmax(values) * 1.15)
        ax.set_ylabel("episode cost")
    ax.axvline(-0.5, color=TEXT_2, linewidth=0.8)
    # Label to the LEFT of the line, at the top: clear of the line itself, of the dotted line of
    # the episode shown (often k = 0, just right of it) and of the low pre-change costs.
    ax.annotate("change", (-0.5, 1.0), xycoords=("data", "axes fraction"), xytext=(-4, -3),
                textcoords="offset points", ha="right", va="top", fontsize=7, color=TEXT_2)
    ax.axvline(k_current, color=TEXT_2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("episode, counted from the change (0 = first episode after it)")
    handles += oracle_line
    if any_timeout:
        handles.append(Line2D([], [], color=TEXT, marker="x", linestyle="none", markersize=7,
                              markeredgewidth=1.6,
                              label="timed out at the step limit: cost is a lower bound"))
    handles.append(Line2D([], [], color=TEXT_2, linestyle=":", label="episode shown above"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    return fig


# ---------- behind the scenes: an agent's own counters ----------

def draw_counter_panels(ks, panels, color, k_current, width=9.0, panel_height=1.35):
    """Small multiples, one logged quantity per panel, sharing the episode axis (never a second
    y-axis). ks = episode counted from the change for every value.

    panels -- list of dicts:
        title, values            -- the quantity per episode
        kind                     -- "bar" (a per-episode increment) or "line" (a level)
        part (optional)          -- for "bar": a sub-count drawn darker over the bar, with
                                    part_label, e.g. triggered runs within all runs
        lo, hi (optional)        -- for "line": a min-max band, e.g. N(s,a) min and max
    """
    _style()
    fig, axes = plt.subplots(len(panels), 1, figsize=(width, panel_height * len(panels) + 0.6),
                             sharex=True, layout="constrained", squeeze=False)
    light = tint(color, 0.55)
    for ax, p in zip(axes[:, 0], panels):
        values = np.asarray(p["values"], dtype=float)
        if p["kind"] == "bar":
            ax.bar(ks, values, width=1.0, color=light, linewidth=0)
            if p.get("part") is not None:
                ax.bar(ks, np.asarray(p["part"], dtype=float), width=1.0, color=color,
                       linewidth=0, label=p.get("part_label"))
        else:
            if p.get("lo") is not None and p.get("hi") is not None:
                ax.fill_between(ks, p["lo"], p["hi"], color=light, linewidth=0, step="mid",
                                label=p.get("band_label"))
            ax.step(ks, values, where="mid", color=color, linewidth=1.5)
        if p.get("log"):            # e.g. N(s,a): min 1 to max ~200 would flatten the mean
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        if p.get("part_label") or p.get("band_label"):    # otherwise the title explains it
            ax.legend(loc="upper left", fontsize=7)
        ax.axvline(-0.5, color=TEXT_2, linewidth=0.8)
        ax.axvline(k_current, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.set_title(p["title"], loc="left", fontsize=9)
        ax.margins(x=0.01)
    axes[0, 0].annotate("change", (-0.5, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(-4, -3), textcoords="offset points", ha="right", va="top",
                        fontsize=7, color=TEXT_2)
    axes[-1, 0].set_xlabel("episode, counted from the change (dotted: the episode selected)")
    return fig


def draw_step_strip(flags, color, title, width=9.0):
    """One thin row over the steps of one episode: a tick where `flags` is True (for ADP: value
    iteration ran in that step). The count is in the title."""
    _style()
    fig, ax = plt.subplots(figsize=(width, 0.9), layout="constrained")
    n = len(flags)
    steps = np.flatnonzero(flags)
    ax.vlines(steps, 0, 1, color=color, linewidth=1.0)
    ax.set_xlim(-0.5, max(n, 1) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("step of the episode")
    return fig


# ---------- bars with 95% CIs (comparison and per-member pages) ----------

def wrap_name(name, width=14):
    """Agent name on two lines for an axis: break before a parameter in brackets
    ("recency ADP (λ = 0.95)" -> "recency ADP\n(λ = 0.95)"), otherwise at word boundaries."""
    if " (" in name:
        return name.replace(" (", "\n(", 1)
    return textwrap.fill(name, width)


def draw_ci_bars(rows, styles, ylabel, title="", log=False, interval_label="95% t-CI",
                 height=3.2):
    """One bar per agent. rows: dicts with
        agent, mean (None if no seed has a value), lo, hi (None: no interval),
        n_distinct, n_seeds, n_not_recovered (0 unless a recovery metric),
        lower_bound (True: some seed's value is cut off by the step limit -> hatched).
    Horizontal bars (analysis.plots.draw_hbars): agents down the y-axis, grouped by family; the
    value, d and NR k/n in a text column right of the bars, one line per agent, so the labels can
    never overlap. Seeds that never recovered are never drawn as a number: a grey hatched
    extension to the axis end, "NR k/n →" ("beyond the axis")."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, max(height, 0.32 * len(rows) + 1.3)),
                           layout="constrained")
    items = []
    for r in rows:
        parts = []
        if r["mean"] is not None:
            # d = distinct runs; sources without it (latency) give their own count, e.g. "n=10"
            parts += [f"{r['mean']:.3g}", r.get("count_text", f"d={r['n_distinct']}")]
        if r.get("n_not_recovered"):
            parts.append(f"NR {r['n_not_recovered']}/{r['n_seeds']} →")
        items.append({"agent": r["agent"], "name": styles[r["agent"]][2],
                      "color": styles[r["agent"]][0], "mean": r["mean"], "lo": r["lo"],
                      "hi": r["hi"], "lower_bound": r.get("lower_bound"),
                      "nr": bool(r.get("n_not_recovered")), "text": " · ".join(parts)})
    draw_hbars(ax, items, log=log)
    ax.set_xlabel(ylabel)
    if all(r["mean"] is None for r in rows):   # no value at all: an axis scale would mean nothing
        ax.set_xticks([])
        ax.set_xlabel("no values: no seed recovered")
    if title:
        ax.set_title(title, loc="left")
    handles = [Line2D([], [], color=TEXT_2, marker="|", linestyle="none", markersize=10,
                      label=f"interval: {interval_label}")]
    if any(r.get("lower_bound") for r in rows):
        handles.append(Patch(facecolor=SURFACE, edgecolor=TEXT, hatch=LOWER_BOUND_HATCH,
                             label="includes timed-out episodes: lower bound"))
    if any(r.get("n_not_recovered") for r in rows):
        handles.append(Patch(facecolor=NR_COLOR, hatch="xx", edgecolor=TEXT_2,
                             label="NR k/n: k of n seeds not recovered (no value)"))
    fig.legend(handles=handles, loc="outside lower left", ncol=len(handles), fontsize=7)
    return fig


def close(fig):
    plt.close(fig)
