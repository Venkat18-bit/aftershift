"""Result figures (team plan section 5): every figure is written as a PNG together with the CSV of
the numbers drawn in it (the table view). Matplotlib only, no interactive parts.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Conventions, the same in every figure:
  - One fixed colour and marker per agent, by its position in the config's agent list
    (categorical palette from the dataviz reference, validated for colour-vision deficiency;
    slots 3-4 are low-contrast on white, so every figure has a legend and a CSV).
  - Mean over the seeds with the 95% Student-t CI (analysis.stats.mean_ci). n_distinct (distinct
    Phase-2 runs) is written in the CSVs, and on the bar charts as "d = k".
  - Values cut off by the 900-step episode limit (an episode that timed out) are marked as lower
    bounds: hatched bars, or an "x" on a line.

Figures in this module:
  fig1_change_window_main.png  episode cost around the change, map 2 blocked route
  fig1_change_window_all.png   the same for all six scenarios (rows: test, columns: map)
  fig2_relative_excess.png     Phase-2 relative excess per agent and scenario
  fig3_first_episode_cost.png  cost of the first Phase-2 episode, with the oracle cost
  fig4_recovery.png            recovery (a) steps and (b) episodes, NR shown as such
  fig5_tradeoff.png            Phase-1 learning cost vs Phase-2 relative excess
  fig6_latency.png             computation time per step, from the --timing runs
  fig6_latency_detailed.png    the same from the detailed-logging runs (box plots), for comparison
"""

import matplotlib

matplotlib.use("Agg")          # files only, no window (works the same on Windows and macOS)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from analysis.families import FAMILIES  # noqa: E402
from analysis.load import WINDOW_BEFORE  # noqa: E402
from analysis.palette_check import grey_lightness  # noqa: E402
from analysis.stats import ci_note, count_distinct, mean_ci  # noqa: E402
from analysis.tables import group_runs, write_csv  # noqa: E402
from analysis.timing import latency_rows  # noqa: E402

# ---------- agent colours, markers, line styles and names ----------
#
# One hue per algorithm family (analysis/families.py), one shade per agent in it: the family's
# base is the darkest shade, its members follow in config order, lighter each time. Shades step
# in lightness (greyscale steps 23/38/52/65/78/90 for the 6 Member-1 agents), so they survive
# greyscale printing and colour-vision deficiency. Measured (analysis/palette_check.py,
# tests/test_analysis_palette.py): the closest pair inside a family is Delta E 12.5 for Member 1,
# 29.9 for Member 2 and 15.1 for Member 3 (normal vision; >= 11 under simulated protan/deutan/
# tritan). Member 1 is below the usual 15, so colour is never the only cue: every agent has its
# own marker, each base is drawn dashed, and every figure has a legend and a CSV.
FAMILY_SHADES = {
    "member1": ["#061a40", "#123f8c", "#2266c8", "#4f8fe3", "#8bbaf0", "#c8e0fa"],   # blues
    "member2": ["#7a3300", "#f07c1e"],                                              # oranges
    "member3": ["#6e1a63", "#b2308c", "#e467b0", "#f7b6d9"],                        # magentas
}
# Agents outside every family (e.g. tuning runs): the categorical slots in fixed order
# (dataviz reference palette, light mode). A 9th one is an error, never an invented colour.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "p", "<", ">"]   # one per agent (max 12)
BASE_LINESTYLE, MEMBER_LINESTYLE = "--", "-"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DPI = 200

AGENT_NAMES = {"adp_plain": "plain ADP", "adp_door_memory": "door-memory ADP",
               "adp_recency_0.95": "recency ADP (λ = 0.95)",
               "qlearning_plain": "Q-learning (α = 1.0)",
               "astar_replan": "A* replanning",
               "lrta_manhattan": "LRTA* (grid distance)", "lrta_zero": "LRTA* (zero start)",
               "lss_lrta_k10": "LSS-LRTA* (k = 10)", "lss_lrta_k30": "LSS-LRTA* (k = 30)",
               "lss_lrta_k100": "LSS-LRTA* (k = 100)",
               "mcts": "MCTS (UCT)", "pure_mc": "pure Monte Carlo"}
# Short forms for crowded axes (tick labels); the legend always has the full name.
SHORT_NAMES = {"adp_plain": "plain ADP", "adp_door_memory": "door-mem. ADP",
               "adp_recency_0.95": "recency ADP", "qlearning_plain": "Q-learning",
               "astar_replan": "A* replan", "lrta_manhattan": "LRTA* grid",
               "lrta_zero": "LRTA* zero", "lss_lrta_k10": "LSS k=10", "lss_lrta_k30": "LSS k=30",
               "lss_lrta_k100": "LSS k=100", "mcts": "MCTS", "pure_mc": "pure MC"}
MAP_NAMES = {"map1_corridors": "Map 1 (corridors)", "map2_offices": "Map 2 (offices)",
             "map3_deadends": "Map 3 (dead ends)"}
TEST_NAMES = {"blocked_route": "blocked route", "new_shortcut": "new shortcut"}
MAIN_SCENARIO = "map2_offices_blocked_route"
LOWER_BOUND_HATCH = "////"
LOG_SPAN = 10          # figure 1 uses a log y-axis only if max/min of the drawn costs exceeds this


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "axes.edgecolor": TEXT_2, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "legend.frameon": False,
        "svg.hashsalt": "aftershift",      # (only matters for SVG; PNGs are deterministic)
    })


def registry_name(label):
    """The registry agent behind a config label, read from the label: the longest family agent or
    base name that equals the label or starts it followed by "_" ("lss_lrta_k30" -> "lss_lrta",
    "adp_recency_0.95" -> "adp_recency"). None for a label of no family. Every core_eval label
    follows this pattern; make_figures checks it against the config (check_registry_names)."""
    names = {n for f in FAMILIES for n in (*f.agents, f.base)}
    found = [n for n in names if label == n or label.startswith(n + "_")]
    return max(found, key=len) if found else None


def family_of(label):
    """(family key, is_base) of a label, or (None, False) if it is in no family."""
    name = registry_name(label)
    for f in FAMILIES:
        if name == f.base:
            return f.key, True
        if name in f.agents:
            return f.key, False
    return None, False


def check_registry_names(config):
    """Raise if a config label would be coloured as the wrong registry agent."""
    for a in config["agents"]:
        label = a.get("label", a["agent"])
        name = registry_name(label)
        if name is not None and name != a["agent"]:
            raise ValueError(f"label {label!r} reads as {name!r} but runs {a['agent']!r}: rename it "
                             "or add its colour by hand")


def agent_styles(agents):
    """{label: (colour, marker, display name)}, fixed by the full agent list in config order.

    Colour: the family's shade (base darkest, then the members in config order); agents in no
    family take the categorical PALETTE slots in order. Marker: by position in `agents`, unique.
    Raises (never invents a colour) when there are more agents than markers, more agents of a family
    than its shades, or more agents outside families than PALETTE slots; the dashboard then
    colours only the selected agents."""
    if len(agents) > len(MARKERS):
        raise ValueError(f"{len(agents)} agents; at most {len(MARKERS)} can be shown "
                         "with distinct markers")
    # Shade 0 (darkest) is reserved for the base, even when the base is not in the list, so a
    # member's shade does not depend on whether its base was run.
    bases, members, outside = {}, {}, []
    for a in agents:
        key, is_base = family_of(a)
        if key is None:
            outside.append(a)
        elif is_base:
            bases.setdefault(key, []).append(a)
        else:
            members.setdefault(key, []).append(a)
    colour = {}
    for key in set(bases) | set(members):
        shades = FAMILY_SHADES[key]
        mine = members.get(key, [])
        if len(bases.get(key, [])) > 1 or len(mine) > len(shades) - 1:
            raise ValueError(f"family {key}: {len(mine)} members, {len(shades) - 1} shades")
        colour.update(zip(bases.get(key, []), shades[:1]))
        colour.update(zip(mine, shades[1:]))
    if len(outside) > len(PALETTE):
        raise ValueError(f"{len(outside)} agents outside the families; palette has "
                         f"{len(PALETTE)} slots")
    colour.update(zip(outside, PALETTE))
    return {a: (colour[a], MARKERS[i], AGENT_NAMES.get(a, a)) for i, a in enumerate(agents)}


def agent_linestyle(label):
    """Dashed for a family's base version, solid otherwise (a second cue besides colour)."""
    return BASE_LINESTYLE if family_of(label)[1] else MEMBER_LINESTYLE


MARK_EVERY = 5     # line plots: the agent's marker on every 5th point (all points get cluttered)


# Print safety without changing any colour: shades lighter than this (greyscale lightness, 0-100;
# e.g. LSS-LRTA* k=100, recency ADP) get a thicker line and a thin dark outline on bars; every
# marker has a thin dark edge so it stays visible on white paper or a washed-out projector.
LIGHT_SHADE = 70
LINE_WIDTH, LIGHT_LINE_WIDTH = 1.5, 2.3
EDGE_COLOR, EDGE_WIDTH = TEXT, 0.6


def is_light(color):
    return grey_lightness(color) > LIGHT_SHADE


def line_kw(label, marker, legend=False, color=None):
    """Matplotlib keywords for an agent's line: its line style, width (thicker for a light shade
    when `color` is given) and a sparse marker with a dark edge."""
    kw = {"linestyle": agent_linestyle(label), "marker": marker, "markersize": 4.5,
          "markeredgecolor": EDGE_COLOR, "markeredgewidth": EDGE_WIDTH}
    if color is not None:
        kw["linewidth"] = LIGHT_LINE_WIDTH if is_light(color) else LINE_WIDTH
    if not legend:
        kw["markevery"] = MARK_EVERY
    return kw


def bar_edge(color, hatch=False):
    """(edgecolor, linewidth) of a bar: hatched or light shades get a thin dark outline."""
    if hatch:
        return TEXT, 0.4
    return (EDGE_COLOR, EDGE_WIDTH) if is_light(color) else (SURFACE, 0)


FAMILY_PANEL_TITLES = {"member1": "LRTA*, LSS-LRTA* vs A* replanning",
                       "member2": "MCTS vs pure Monte Carlo",
                       "member3": "ADP versions vs Q-learning"}


def family_groups(agents):
    """[(panel title, labels)] in order of first appearance; the base comes last in its panel.
    Agents in no family share one last panel, "other agents"."""
    groups, outside = {}, []
    for a in agents:
        key, is_base = family_of(a)
        if key is None:
            outside.append(a)
        else:
            groups.setdefault(key, [[], []])[1 if is_base else 0].append(a)
    out = [(FAMILY_PANEL_TITLES.get(k, k), members + bases)
           for k, (members, bases) in groups.items()]
    if outside:
        out.append(("other agents", outside))
    return out


def short_name(label):
    return SHORT_NAMES.get(label, AGENT_NAMES.get(label, label))


def scenario_title(scenario, runs_by_scenario):
    r = runs_by_scenario[scenario][0]
    return f"{MAP_NAMES.get(r.map, r.map)}, {TEST_NAMES.get(r.test, r.test)}"


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return path


# ---------- figure 1: episode cost around the change ----------

def window_stats(group):
    """Per window position: mean, t-CI, min, max, number of timed-out seeds."""
    costs = np.vstack([r.window_costs for r in group])
    success = np.vstack([r.window_success for r in group])
    rows = []
    for i in range(costs.shape[1]):
        col = costs[:, i]
        col = col[~np.isnan(col)]
        s = mean_ci(col)
        failed = int(np.nansum(success[:, i] == 0))
        rows.append({**s, "n_timed_out": failed})
    return rows


def change_window_data(runs, agents, scenarios):
    """CSV rows of figure 1: one per scenario, agent and episode relative to the change."""
    groups = group_runs(runs)
    out = []
    for scenario in scenarios:
        oracle = None
        for label in agents:
            group = groups.get((scenario, label))
            if not group:
                continue
            oracles = np.vstack([r.window_oracle for r in group])
            if not np.allclose(oracles, oracles[0], equal_nan=True):
                raise ValueError(f"{scenario}: oracle cost differs between runs")
            oracle = oracles[0] if oracle is None else oracle
            n_distinct = count_distinct(r.signature for r in group)
            for i, s in enumerate(window_stats(group)):
                out.append({"scenario": scenario, "agent": label,
                            "episode_from_change": i - WINDOW_BEFORE, "n": s["n"],
                            "n_distinct_phase2_runs": n_distinct, "mean": s["mean"],
                            "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"], "min": s["min"],
                            "max": s["max"], "n_timed_out": s["n_timed_out"],
                            "oracle": float(oracle[i])})
    return out


def _draw_window(ax, rows, agents, styles, title, use_log=None, ymax=None):
    """One panel of figure 1. use_log / ymax: fixed by the caller when panels share the y-axis
    (None: decided from this panel's own values)."""
    x = None
    means = {}
    for label in agents:
        mine = [r for r in rows if r["agent"] == label]
        if not mine:
            continue
        color, marker, name = styles[label]
        x = np.array([r["episode_from_change"] for r in mine])
        mean = np.array([r["mean"] for r in mine], dtype=float)
        lo = np.array([r["ci_lo"] if r["ci_lo"] is not None else r["mean"] for r in mine],
                      dtype=float)
        hi = np.array([r["ci_hi"] if r["ci_hi"] is not None else r["mean"] for r in mine],
                      dtype=float)
        means[label] = mean
        ax.fill_between(x, np.maximum(lo, 1e-3), hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=color, label=name, **line_kw(label, marker, color=color))
        timed_out = np.array([r["n_timed_out"] > 0 for r in mine])
        if timed_out.any():
            ax.plot(x[timed_out], mean[timed_out], linestyle="none", marker="x",
                    markersize=8, markeredgewidth=1.8, color=TEXT)
    oracle = np.array([r["oracle"] for r in rows if r["agent"] == agents[0]], dtype=float)
    ax.step(x, oracle, where="mid", color=TEXT, linestyle="--", linewidth=1.0)
    ax.axvline(-0.5, color=TEXT_2, linewidth=0.8)
    # Log scale only when the costs span more than LOG_SPAN x (blocked routes: 12 to ~900);
    # otherwise linear from 0. Ticks are plain numbers either way.
    values_all = np.concatenate([oracle] + list(means.values()))
    if use_log is None:
        use_log = window_log_scale(values_all)
    if use_log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(0, (ymax or np.nanmax(values_all)) * 1.15)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_title(title, loc="left")
    values = list(means.values())
    if len(values) > 1 and all(np.allclose(v, values[0], equal_nan=True) for v in values):
        ax.text(0.98, 0.04, "all agents identical:\nlines overlap", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=TEXT_2)
    return use_log


def window_log_scale(values):
    """Log y-axis only when the costs span more than LOG_SPAN x (blocked routes: 12 to ~900)."""
    values = np.asarray(values, dtype=float)
    return bool(np.nanmax(values) / np.nanmin(values) > LOG_SPAN)


def _cost_label(use_log):
    return "episode cost (log scale)" if use_log else "episode cost"


def _window_legend(fig, agents, styles, any_timeout, **kw):
    handles = [Line2D([], [], color=styles[a][0], label=styles[a][2],
                      **line_kw(a, styles[a][1], legend=True, color=styles[a][0])) for a in agents]
    handles.append(Line2D([], [], color=TEXT, linestyle="--", linewidth=1.0,
                          label="oracle (best route on the true map)"))
    if any_timeout:
        handles.append(Line2D([], [], color=TEXT, marker="x", linestyle="none", markersize=8,
                              markeredgewidth=1.8,
                              label="episode timed out (900 steps): cost is a lower bound"))
    fig.legend(handles=handles, **kw)


def fig1_change_window(runs, agents, scenarios, out):
    """fig1_change_window_main.png, fig1_change_window_all.png and their CSV."""
    _style()
    styles = agent_styles(agents)
    rows = change_window_data(runs, agents, scenarios)
    by_scen = {}
    for r in runs:
        by_scen.setdefault(r.scenario, []).append(r)
    csv_path = out / "fig1_change_window.csv"
    write_csv(csv_path, rows)
    written = [csv_path]
    xlabel = "episodes from the door change (0 = first episode after it)"

    if MAIN_SCENARIO in scenarios:
        # Small multiples: one panel per family (its members and its base), same y-axis, so 12
        # lines never share one panel. Agents of no family get their own last panel.
        main = [r for r in rows if r["scenario"] == MAIN_SCENARIO]
        groups = family_groups(agents)
        fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups) + 0.6, 3.9),
                                 sharey=True, squeeze=False, layout="constrained")
        shared = [r["mean"] for r in main] + [r["oracle"] for r in main]
        use_log = window_log_scale(shared)
        for ax, (title, members) in zip(axes[0], groups):
            _draw_window(ax, [r for r in main if r["agent"] in members], members, styles, title,
                         use_log=use_log, ymax=float(np.nanmax(shared)))
            ax.text(-0.3, 0.02, " change", transform=ax.get_xaxis_transform(), fontsize=7,
                    color=TEXT_2)
            ax.set_xlabel("episodes from the change")
            ax.legend(handles=[Line2D([], [], color=styles[a][0], label=short_name(a),
                                      **line_kw(a, styles[a][1], legend=True,
                                                color=styles[a][0]))
                               for a in members], loc="upper right", fontsize=7)
        axes[0][0].set_ylabel(_cost_label(use_log))
        fig.suptitle(f"{scenario_title(MAIN_SCENARIO, by_scen)}: episode cost around the door "
                     "change (mean over 10 evaluation seeds, 95% t-CI band; 0 = first episode "
                     "after it)", x=0.01, ha="left", fontsize=9)
        extra = [Line2D([], [], color=TEXT, linestyle="--", linewidth=1.0,
                        label="oracle (best route on the true map)"),
                 Line2D([], [], color=TEXT_2, linestyle="--", label="family base (dashed)")]
        if any(r["n_timed_out"] for r in main):
            extra.append(Line2D([], [], color=TEXT, marker="x", linestyle="none", markersize=8,
                                markeredgewidth=1.8,
                                label="episode timed out (900 steps): cost is a lower bound"))
        fig.legend(handles=extra, loc="outside lower left", ncol=3, fontsize=7,
                   title="Distinct Phase-2 runs per agent: fig1_change_window.csv",
                   title_fontsize=7)
        written.append(_save(fig, out / "fig1_change_window_main.png"))

    tests = list(dict.fromkeys(by_scen[s][0].test for s in scenarios))
    maps = list(dict.fromkeys(by_scen[s][0].map for s in scenarios))
    fig, axes = plt.subplots(len(tests), len(maps), figsize=(3.6 * len(maps), 3.0 * len(tests)),
                             squeeze=False)
    for s in scenarios:
        r0 = by_scen[s][0]
        ax = axes[tests.index(r0.test)][maps.index(r0.map)]
        use_log = _draw_window(ax, [r for r in rows if r["scenario"] == s], agents, styles,
                               scenario_title(s, by_scen))
        ax.set_ylabel(_cost_label(use_log))      # per panel: the scale can differ by panel
    for ax in axes[-1]:
        ax.set_xlabel("episodes from the change")
    fig.tight_layout()
    _window_legend(fig, agents, styles, any(r["n_timed_out"] for r in rows),
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    written.append(_save(fig, out / "fig1_change_window_all.png"))
    return written


# ---------- figures 2 and 3: one bar per agent and scenario ----------

def bar_data(runs, agents, scenarios, value, lower_bound):
    """CSV rows for a bar chart: mean, t-CI, spread and n_distinct of value(run) per agent and
    scenario; lower_bound(run) True if that run's value is cut off by the step limit."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        for label in agents:
            group = groups.get((scenario, label))
            if not group:
                continue
            s = mean_ci(value(r) for r in group)
            n_distinct = count_distinct(r.signature for r in group)
            rows.append({"scenario": scenario, "map": group[0].map, "test": group[0].test,
                         "agent": label, "n": s["n"], "n_distinct": n_distinct,
                         "mean": s["mean"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                         "std": s["std"], "min": s["min"], "max": s["max"],
                         "n_lower_bound": sum(bool(lower_bound(r)) for r in group),
                         "note": ci_note(s["n"], n_distinct)})
    return rows


# ---------- horizontal bars (figures 2-4 and the dashboard's bar chart) ----------
#
# Agents run down the y-axis (config order, which keeps each family together, with a gap and a
# thin line between families). The numbers that used to sit above vertical bars -- d = distinct
# runs, the value, NR k/n -- are in a text column right of the panel, one line per agent row, so
# they can never overlap each other or the bars.

ROW_GAP = 0.6        # extra space between two families, in bar rows


def hbar_positions(labels):
    """y of each agent (0 at the top), with ROW_GAP extra rows where the family changes."""
    ys, y, prev = [], 0.0, None
    for i, a in enumerate(labels):
        fam = family_of(a)[0]
        if i and fam != prev:
            y += ROW_GAP
        ys.append(y)
        y += 1.0
        prev = fam
    return ys


def hbar_limit(items, log=False):
    """Right end of the value axis: room past the largest interval end."""
    ends = [it["hi"] if it.get("hi") is not None else it["mean"] for it in items
            if it.get("mean") is not None]
    if not ends:
        return 1.0
    return max(ends) * (3.0 if log else 1.08) or 1.0


def draw_hbars(ax, items, xmax=None, log=False, show_names=True):
    """One horizontal bar per item, top to bottom. Each item is a dict:
        agent, name, color        who (the name goes on the y-axis if show_names)
        mean                      the value, or None if no seed has one (NR only)
        lo, hi                    the interval (None: no interval drawn)
        lower_bound               True: hatched, the value is cut off by the step limit
        nr                        True: some seeds never recovered -> grey hatched extension to
                                  the axis end ("beyond the axis", not a value)
        text                      the right-hand column, e.g. "d=3" or "12 · d=2 · NR 3/10"
    On a log axis a bar's length depends on where the axis starts, so a dot is drawn instead.
    Returns the y positions."""
    ys = hbar_positions([it["agent"] for it in items])
    xmax = xmax or hbar_limit(items, log)
    floor = None
    if log:
        lows = [it["lo"] if it.get("lo") is not None else it["mean"] for it in items
                if it.get("mean") is not None]
        floor = min(lows) / 3 if lows else 1e-9
    for y, it in zip(ys, items):
        mean, color = it.get("mean"), it["color"]
        if mean is not None:
            if log:
                ax.plot(mean, y, marker="o", markersize=7, color=color, markeredgecolor=TEXT,
                        markeredgewidth=0.5, linestyle="none", zorder=3)
            else:
                hatch = LOWER_BOUND_HATCH if it.get("lower_bound") else None
                edge, width = bar_edge(color, hatch is not None)
                ax.barh(y, mean, 0.72, color=color, hatch=hatch, edgecolor=edge, linewidth=width)
            if it.get("lo") is not None and it.get("hi") is not None:
                ax.errorbar(mean, y, xerr=[[mean - it["lo"]], [it["hi"] - mean]],
                            color=TEXT_2, linewidth=1.0, capsize=2, zorder=4)
        if it.get("nr"):
            start = mean if mean is not None else (floor if log else 0.0)
            ax.barh(y, xmax - start, 0.72, left=start, color=NR_COLOR, hatch="xx",
                    edgecolor=color, linewidth=1.0)
        ax.annotate(it.get("text", ""), xy=(1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=6.5, color=TEXT_2, annotation_clip=False)
    for prev, y, a, b in zip(ys, ys[1:], items, items[1:]):
        if family_of(a["agent"])[0] != family_of(b["agent"])[0]:
            ax.axhline((prev + y) / 2, color=GRID, linewidth=0.8)
    ax.set_yticks(ys, [it["name"] for it in items] if show_names else [])
    if not show_names:
        ax.tick_params(axis="y", length=0)
    ax.set_ylim(ys[-1] + 0.6 if ys else 0.6, -0.6)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
        ax.set_xlim(floor, xmax)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_xlim(0, xmax)
    return ys


def _bar_items(rows, agents, styles, text=lambda r: f"d={r['n_distinct']}"):
    """draw_hbars items from bar_data rows (one scenario), in agent order."""
    items = []
    for label in agents:
        r = next((r for r in rows if r["agent"] == label), None)
        if r is None:
            continue
        items.append({"agent": label, "name": short_name(label), "color": styles[label][0],
                      "mean": r["mean"], "lo": r["ci_lo"], "hi": r["ci_hi"],
                      "lower_bound": bool(r.get("n_lower_bound")), "text": text(r)})
    return items


def _scenario_grid(rows, rows_per_panel):
    """(fig, axes, tests, maps): rows = test, columns = map; height grows with the agents."""
    tests = list(dict.fromkeys(r["test"] for r in rows))
    maps = list(dict.fromkeys(r["map"] for r in rows))
    fig, axes = plt.subplots(len(tests), len(maps),
                             figsize=(3.3 * len(maps) + 1.2, (0.24 * rows_per_panel + 0.9) * len(tests)),
                             squeeze=False, layout="constrained")
    return fig, axes, tests, maps


def _bar_figure(rows, agents, styles, xlabel, title, shared, ref=None, lower_label=""):
    """Figures 2 and 3: one panel per scenario (rows = test, columns = map), horizontal bars.
    shared: the same value axis in every panel. ref: {scenario: oracle cost} drawn dashed."""
    fig, axes, tests, maps = _scenario_grid(rows, len(agents))
    # Shared axis: the limit over EVERY scenario's rows (not one row per agent).
    xmax = hbar_limit([{"mean": r["mean"], "hi": r["ci_hi"]} for r in rows]) if shared else None
    if ref:
        xmax = max(xmax or 0, *(v * 1.08 for v in ref.values())) if shared else None
    for i, test in enumerate(tests):
        for j, m in enumerate(maps):
            ax = axes[i][j]
            mine = [r for r in rows if r["test"] == test and r["map"] == m]
            if not mine:
                ax.set_visible(False)
                continue
            items = _bar_items(mine, agents, styles)
            limit = xmax
            if ref and mine[0]["scenario"] in ref and not shared:
                limit = max(hbar_limit(items), ref[mine[0]["scenario"]] * 1.08)
            draw_hbars(ax, items, xmax=limit, show_names=(j == 0))
            if ref and mine[0]["scenario"] in ref:
                ax.axvline(ref[mine[0]["scenario"]], color=TEXT, linestyle="--", linewidth=1.0)
            ax.set_title(f"{MAP_NAMES.get(m, m)}, {TEST_NAMES.get(test, test)}", loc="left",
                         fontsize=9)
            if i == len(tests) - 1:
                ax.set_xlabel(xlabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    handles = []
    if ref:
        handles.append(Line2D([], [], color=TEXT, linestyle="--", linewidth=1.0,
                              label="oracle cost after the change"))
    if any(r["n_lower_bound"] for r in rows):
        handles.append(Patch(facecolor=SURFACE, edgecolor=TEXT, hatch=LOWER_BOUND_HATCH,
                             label=lower_label))
    if handles:
        fig.legend(handles=handles, loc="outside lower left", ncol=2, fontsize=8)
    return fig


def fig2_relative_excess(runs, agents, scenarios, out):
    """Phase-2 excess / (oracle cost after the change x Phase-2 episodes), bars with 95% CI."""
    _style()
    styles = agent_styles(agents)
    rows = bar_data(runs, agents, scenarios, value=lambda r: r.rel_excess,
                    lower_bound=lambda r: r.summary["phase2.success_rate"] < 1)
    csv_path = out / "fig2_relative_excess.csv"
    write_csv(csv_path, rows)
    fig = _bar_figure(rows, agents, styles, "relative excess cost (Phase-2 excess / oracle cost)",
                      "Phase-2 relative excess cost (mean, 95% t-CI; d = distinct runs of 10)",
                      shared=True,
                      lower_label="some Phase-2 episodes timed out (900 steps): a lower bound")
    return [csv_path, _save(fig, out / "fig2_relative_excess.png")]


def fig3_first_episode_cost(runs, agents, scenarios, out):
    """Cost of the first episode after the change, with the oracle cost after the change."""
    _style()
    styles = agent_styles(agents)
    rows = bar_data(runs, agents, scenarios,
                    value=lambda r: r.summary["first_phase2_episode.cost"],
                    lower_bound=lambda r: r.summary["first_phase2_episode.success"] is False)
    groups = group_runs(runs)
    ref = {}
    for row in rows:
        r0 = groups[(row["scenario"], row["agent"])][0]
        oracle = r0.summary["first_phase2_episode.cost"] - r0.summary["first_phase2_episode.excess_cost"]
        row["oracle_after_change"] = oracle
        ref[row["scenario"]] = oracle
    csv_path = out / "fig3_first_episode_cost.csv"
    write_csv(csv_path, rows)
    fig = _bar_figure(rows, agents, styles, "cost of the first episode after the change",
                      "First Phase-2 episode cost (mean, 95% t-CI; d = distinct runs of 10)",
                      shared=False, ref=ref,
                      lower_label="first episode timed out (900 steps): a lower bound")
    return [csv_path, _save(fig, out / "fig3_first_episode_cost.png")]


# ---------- figure 4: recovery, with "not recovered" shown as such ----------

RECOVERY_THETA = "0.10"
NR_COLOR = "#bdbdbd"


def recovery_data(runs, agents, scenarios, thetas=("0.05", "0.10", "0.20")):
    """table_recovery.csv: recovery (a) steps and (b) episodes per agent, scenario and threshold.
    Statistics over the recovered seeds only; n_not_recovered counts the rest. A recovery (b) of
    k needs episodes k..k+4 inside the segment, so "not recovered" means k > episodes - 5, which is
    written as censored_above (e.g. 95 for 100 Phase-2 episodes)."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        for label in agents:
            group = groups.get((scenario, label))
            if not group:
                continue
            n_eps = int(group[0].summary.get("phase2.episodes") or 0)
            for theta in thetas:
                for kind in ("episodes", "steps"):
                    key = f"recovery_{kind}.{theta}"
                    rec = [r for r in group if r.summary.get(key) is not None]
                    s = mean_ci(r.summary[key] for r in rec)
                    n_distinct = count_distinct(r.signature for r in rec)
                    rows.append({
                        "scenario": scenario, "map": group[0].map, "test": group[0].test,
                        "agent": label, "theta": theta, "measure": kind,
                        "n_seeds": len(group), "n_recovered": len(rec),
                        "n_not_recovered": len(group) - len(rec), "n_distinct": n_distinct,
                        "mean": s["mean"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                        "std": s["std"], "min": s["min"], "max": s["max"],
                        "censored_above": (n_eps - 5 if kind == "episodes" and len(rec) < len(group)
                                           and n_eps else None),
                        "note": ci_note(len(rec), n_distinct) if rec else "not recovered in any seed"})
    return rows


def recovery_text(r):
    """Right-hand column of figure 4: mean over recovered seeds, d, and NR k/n if any."""
    parts = []
    if r["n_recovered"]:
        parts += [f"{r['mean']:.0f}", f"d={r['n_distinct']}"]
    if r["n_not_recovered"]:
        parts.append(f"NR {r['n_not_recovered']}/{r['n_seeds']} →")
    return " · ".join(parts)


def _recovery_items(rows, agents, styles):
    items = []
    for label in agents:
        r = next((r for r in rows if r["agent"] == label), None)
        if r is None:
            continue
        items.append({"agent": label, "name": short_name(label), "color": styles[label][0],
                      "mean": r["mean"] if r["n_recovered"] else None,
                      "lo": r["ci_lo"], "hi": r["ci_hi"], "nr": r["n_not_recovered"] > 0,
                      "text": recovery_text(r)})
    return items


def fig4_recovery(runs, agents, scenarios, out):
    """Recovery (a) steps and (b) episodes at theta = 10%: rows = measure, columns = test."""
    _style()
    styles = agent_styles(agents)
    rows = recovery_data(runs, agents, scenarios)
    csv_path = out / "table_recovery.csv"
    write_csv(csv_path, rows)
    main = [r for r in rows if r["theta"] == RECOVERY_THETA]
    tests = list(dict.fromkeys(r["test"] for r in main))
    maps = list(dict.fromkeys(r["map"] for r in main))
    measures = [("episodes", "(b) episodes until 5 in a row within 10% of the oracle"),
                ("steps", "(a) steps until the final near-optimal stretch")]
    panel_rows = [(kind, label, test) for kind, label in measures for test in tests]
    fig, axes = plt.subplots(len(panel_rows), len(maps),
                             figsize=(3.3 * len(maps) + 1.2, (0.24 * len(agents) + 0.9) * len(panel_rows)),
                             squeeze=False, layout="constrained")
    for i, (kind, xlabel, test) in enumerate(panel_rows):
        mine = [r for r in main if r["measure"] == kind]
        # One axis per measure, over EVERY scenario's recovered rows.
        xmax = hbar_limit([{"mean": r["mean"], "hi": r["ci_hi"]} for r in mine if r["n_recovered"]])
        for j, m in enumerate(maps):
            cell = [r for r in mine if r["test"] == test and r["map"] == m]
            ax = axes[i][j]
            if not cell:
                ax.set_visible(False)
                continue
            draw_hbars(ax, _recovery_items(cell, agents, styles), xmax=xmax, show_names=(j == 0))
            ax.set_title(f"{MAP_NAMES.get(m, m)}, {TEST_NAMES.get(test, test)}", loc="left",
                         fontsize=9)
            ax.set_xlabel(xlabel, fontsize=8)
    fig.suptitle("Recovery after the change at θ = 10% (mean over recovered seeds, 95% t-CI; "
                 "d = distinct runs)", x=0.01, ha="left", fontsize=10)
    fig.legend(handles=[Patch(facecolor=NR_COLOR, hatch="xx", edgecolor=TEXT,
                              label="NR k/n →: not recovered within the 100 Phase-2 episodes in "
                                    "k of n seeds; the value is beyond the axis (bar length is "
                                    "not a value)")],
               loc="outside lower left", fontsize=8)
    return [csv_path, _save(fig, out / "fig4_recovery.png")]


# ---------- figure 5: learning cost before vs excess after ----------

def tradeoff_data(runs, agents, scenarios):
    """fig5_tradeoff.csv: per agent, Phase-1 learning cost (steps until levelled off) and Phase-2
    relative excess.
    One row per scenario: mean and t-CI over that scenario's seeds.
    One row 'all': the mean of the scenario means, with a t-CI over the SCENARIO MEANS
    (ci_units = number of scenarios, df = units - 1). Not a CI over all runs pooled: Phase 1 is
    identical across seeds at p = 0, so the pooled runs hold only one Phase-1 value per scenario,
    and n = 60 would make the interval far too narrow. With equal seeds per scenario the mean of
    the scenario means equals the pooled mean."""
    groups = group_runs(runs)
    rows = []
    for label in agents:
        per_scen = [(s, groups[(s, label)]) for s in scenarios if (s, label) in groups]
        if not per_scen:
            continue
        scen_rows = []
        for scope, group in per_scen:
            x = mean_ci(r.summary["phase1.steps_to_level"] for r in group)
            y = mean_ci(r.rel_excess for r in group)
            scen_rows.append({
                "agent": label, "scope": scope, "n_runs": len(group), "ci_units": len(group),
                "ci_basis": "seeds",
                "n_distinct_phase2_runs": count_distinct(r.signature for r in group),
                "phase1_steps_to_level_mean": x["mean"], "phase1_ci_lo": x["ci_lo"],
                "phase1_ci_hi": x["ci_hi"],
                "rel_excess_mean": y["mean"], "rel_excess_ci_lo": y["ci_lo"],
                "rel_excess_ci_hi": y["ci_hi"],
                "rel_excess_lower_bound": any(r.summary["phase2.success_rate"] < 1 for r in group)})
        x = mean_ci(r["phase1_steps_to_level_mean"] for r in scen_rows)
        y = mean_ci(r["rel_excess_mean"] for r in scen_rows)
        rows.append({
            "agent": label, "scope": "all", "n_runs": sum(r["n_runs"] for r in scen_rows),
            "ci_units": len(scen_rows), "ci_basis": "scenario means",
            "n_distinct_phase2_runs": sum(r["n_distinct_phase2_runs"] for r in scen_rows),
            "phase1_steps_to_level_mean": x["mean"], "phase1_ci_lo": x["ci_lo"],
            "phase1_ci_hi": x["ci_hi"],
            "rel_excess_mean": y["mean"], "rel_excess_ci_lo": y["ci_lo"],
            "rel_excess_ci_hi": y["ci_hi"],
            "rel_excess_lower_bound": any(r["rel_excess_lower_bound"] for r in scen_rows)})
        rows.extend(scen_rows)
    return rows


def fig5_tradeoff(runs, agents, scenarios, out):
    """One point per agent: x = Phase-1 learning cost, y = Phase-2 relative excess (mean of the
    scenario means, 95% t-CI over the scenario means); faint small points = per-scenario means."""
    _style()
    styles = agent_styles(agents)
    rows = tradeoff_data(runs, agents, scenarios)
    csv_path = out / "fig5_tradeoff.csv"
    write_csv(csv_path, rows)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for label in agents:
        color, marker, name = styles[label]
        mine = [r for r in rows if r["agent"] == label]
        if not mine:
            continue
        pooled = mine[0]
        for r in mine[1:]:
            ax.plot(r["phase1_steps_to_level_mean"], r["rel_excess_mean"], marker=marker,
                    markersize=5, color=color, alpha=0.35, linestyle="none",
                    markeredgecolor=EDGE_COLOR, markeredgewidth=0.4)
        xerr = ([[pooled["phase1_steps_to_level_mean"] - pooled["phase1_ci_lo"]],
                 [pooled["phase1_ci_hi"] - pooled["phase1_steps_to_level_mean"]]])
        yerr = ([[pooled["rel_excess_mean"] - pooled["rel_excess_ci_lo"]],
                 [pooled["rel_excess_ci_hi"] - pooled["rel_excess_mean"]]])
        ax.errorbar(pooled["phase1_steps_to_level_mean"], pooled["rel_excess_mean"],
                    xerr=xerr, yerr=yerr, marker=marker, markersize=9, color=color,
                    markeredgecolor=EDGE_COLOR, markeredgewidth=0.8, linestyle="none",
                    elinewidth=1.0, capsize=2, label=name, zorder=3)
    ax.set_xlabel("Phase-1 learning cost: environment steps until levelled off")
    ax.set_ylabel("Phase-2 relative excess cost")
    ax.set_title("Learning cost before the change vs excess cost after it", loc="left")
    ax.set_xlim(left=0)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)   # no clamp at 0: a CI may reach below it
    # 12 agents: no per-point labels (several sit at the same x); the legend names each marker,
    # outside the plot so it never covers a point. "≥" marks a lower bound (timed-out episodes).
    lower = {r["agent"] for r in rows if r["scope"] == "all" and r["rel_excess_lower_bound"]}
    handles = [Line2D([], [], marker=styles[a][1], color=styles[a][0], linestyle="none",
                      markeredgecolor=EDGE_COLOR, markeredgewidth=0.8, markersize=8, label=styles[a][2] + (" (≥: lower bound)" if a in lower else ""))
               for a in agents]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    fig.text(0.0, -0.04, "Large markers: mean of the 6 scenario means (= mean of all 60 runs), "
             "with a 95% t-CI over the 6 scenario means (df = 5): variation across scenarios, "
             "not seed uncertainty.\nSmall faint markers: per-scenario means over 10 seeds. Plain "
             "and recency "
             "ADP have the same Phase-1 cost (Phase 1 is identical at p = 0).",
             fontsize=7, color=TEXT_2, va="top")
    return [csv_path, _save(fig, out / "fig5_tradeoff.png")]


# ---------- figure 6: computation time per step ----------

def latency_data(runs, agents, scenarios):
    """fig6_latency.csv: distribution of Phase-2 total_step_time (s) per agent and scenario,
    pooled over the seeds."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        for label in agents:
            group = groups.get((scenario, label))
            if not group or not all(r.detailed for r in group):
                continue
            t = np.concatenate([r.step_times for r in group])
            p5, p25, p50, p75, p95 = np.percentile(t, [5, 25, 50, 75, 95])
            rows.append({"scenario": scenario, "map": group[0].map, "test": group[0].test,
                         "agent": label, "n_steps": int(t.size), "n_runs": len(group),
                         "mean": float(t.mean()), "p5": float(p5), "p25": float(p25),
                         "median": float(p50), "p75": float(p75), "p95": float(p95),
                         "max": float(t.max())})
    return rows


def _latency_axes(runs, scenarios):
    """(fig, {scenario: ax}, by_scen): the 2 x 3 grid of figure 6, rows = test, columns = map."""
    by_scen = {}
    for r in runs:
        by_scen.setdefault(r.scenario, []).append(r)
    tests = list(dict.fromkeys(by_scen[s][0].test for s in scenarios))
    maps = list(dict.fromkeys(by_scen[s][0].map for s in scenarios))
    fig, axes = plt.subplots(len(tests), len(maps), figsize=(3.6 * len(maps), 3.2 * len(tests)),
                             sharey=True, squeeze=False)
    ax_of = {s: axes[tests.index(by_scen[s][0].test)][maps.index(by_scen[s][0].map)]
             for s in scenarios}
    for row in axes:
        row[0].set_ylabel("seconds per step (log scale)")
    return fig, ax_of, by_scen


# (statistic column, marker, legend text, x offset within the agent's slot)
LATENCY_MARKERS = [
    ("median_of_run_medians", "o", "median (median over seeds of each run's median)", -0.24),
    ("median_of_run_p95", "^", "95th percentile (median over seeds of each run's p95)", -0.08),
    ("mean", "D", "mean (pooled over all steps and seeds)", 0.08),
    ("max", "v", "max (over all steps and seeds)", 0.24),
]
LATENCY_RANGES = {"median_of_run_medians": ("run_median_min", "run_median_max"),
                  "median_of_run_p95": ("run_p95_min", "run_p95_max")}


def fig6_latency(timing_runs, agents, scenarios, out):
    """Figure 6 from the --timing runs (no per-step logging, so no disk writes inside the timed
    steps). Per agent four markers: median and 95th percentile (median over the seeds of each
    run's value, bar = range across seeds), pooled mean and max. Log y, one panel per scenario.
    Box plots are not possible here: timing runs keep per-run statistics, not every step."""
    _style()
    styles = agent_styles(agents)
    rows = latency_rows(timing_runs, agents, scenarios, source="timing")
    csv_path = out / "fig6_latency.csv"
    write_csv(csv_path, rows)
    fig, ax_of, by_scen = _latency_axes(timing_runs, scenarios)
    for s in scenarios:
        ax = ax_of[s]
        present = [r for a in agents for r in rows if r["scenario"] == s and r["agent"] == a]
        for i, r in enumerate(present, start=1):
            color = styles[r["agent"]][0]
            for stat, marker, _, dx in LATENCY_MARKERS:
                if stat in LATENCY_RANGES:
                    lo, hi = (r[c] for c in LATENCY_RANGES[stat])
                    ax.vlines(i + dx, lo, hi, color=color, linewidth=1.0)
                ax.plot(i + dx, r[stat], marker=marker, markersize=5, color=color,
                        markeredgecolor=TEXT, markeredgewidth=0.5, linestyle="none")
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(present) + 1),
                      [short_name(r["agent"]) for r in present],
                      rotation=30, ha="right")
        ax.set_xlim(0.5, len(present) + 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(scenario_title(s, by_scen), loc="left", fontsize=9)
    fig.tight_layout()
    # The tick labels name the agents (colour = family shade), so the legend explains only the
    # statistics; the note is the legend's title, so the two can never overlap.
    handles = [Line2D([], [], marker=m, color=TEXT_2, markeredgecolor=TEXT, linestyle="none",
                      label=text) for _, m, text, _ in LATENCY_MARKERS]
    handles.append(Line2D([], [], color=TEXT_2, label="vertical bar: range over the 10 seeds"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               title_fontsize=7,
               title="Phase-2 time in the agent's act() + observe() per step, from the --timing "
                     "runs (results/core_eval_timing: same runs, no per-step logging).\nTiming runs "
                     "keep per-run statistics only, so the median and 95th percentile are medians "
                     "over the seeds of each run's value,\nnot percentiles of all steps pooled; "
                     "mean and max are exact over all steps.")
    return [csv_path, _save(fig, out / "fig6_latency.png")]


def fig6_latency_detailed(runs, agents, scenarios, out):
    """Box plots of Phase-2 computation time per step, per agent, one panel per scenario (log y).
    Box = 25th-75th percentile, line = median, whiskers = 5th-95th percentile, diamond = mean,
    dot = max. From the detailed-logging runs: kept for comparison with figure 6 (timing runs)."""
    _style()
    styles = agent_styles(agents)
    rows = latency_data(runs, agents, scenarios)
    csv_path = out / "fig6_latency_detailed.csv"
    write_csv(csv_path, rows)
    groups = group_runs(runs)
    by_scen = {}
    for r in runs:
        by_scen.setdefault(r.scenario, []).append(r)
    tests = list(dict.fromkeys(by_scen[s][0].test for s in scenarios))
    maps = list(dict.fromkeys(by_scen[s][0].map for s in scenarios))
    fig, axes = plt.subplots(len(tests), len(maps), figsize=(3.6 * len(maps), 3.2 * len(tests)),
                             sharey=True, squeeze=False)
    for s in scenarios:
        r0 = by_scen[s][0]
        ax = axes[tests.index(r0.test)][maps.index(r0.map)]
        present = [a for a in agents if (s, a) in groups and all(r.detailed for r in groups[(s, a)])]
        data = [np.concatenate([r.step_times for r in groups[(s, a)]]) for a in present]
        bp = ax.boxplot(data, whis=(5, 95), showfliers=False, widths=0.6, patch_artist=True,
                        medianprops={"color": TEXT, "linewidth": 1.2},
                        whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2})
        for patch, a in zip(bp["boxes"], present):
            patch.set_facecolor(styles[a][0])
            patch.set_edgecolor(EDGE_COLOR if is_light(styles[a][0]) else styles[a][0])
        for i, (d, a) in enumerate(zip(data, present), start=1):
            ax.plot(i, d.mean(), marker="D", markersize=5, color=TEXT, markerfacecolor=SURFACE,
                    linestyle="none")
            ax.plot(i, d.max(), marker="o", markersize=3, color=TEXT_2, linestyle="none")
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(present) + 1), [short_name(a) for a in present],
                      rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(scenario_title(s, by_scen), loc="left", fontsize=9)
    for row in axes:
        row[0].set_ylabel("seconds per step (log scale)")
    fig.tight_layout()
    handles = [Line2D([], [], marker="D", color=TEXT, markerfacecolor=SURFACE, linestyle="none",
                      label="mean"),
               Line2D([], [], marker="o", markersize=3, color=TEXT_2, linestyle="none",
                      label="max"),
               Line2D([], [], color=TEXT_2, label="box 25–75%, line median, whiskers 5–95%")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               title_fontsize=7,
               title="Phase-2 time in the agent's act() + observe() per step, all seeds pooled. "
                     "Measured in the detailed-logging runs (step logs written during the run),\n"
                     "for comparison with figure 6, which uses the --timing runs.")
    return [csv_path, _save(fig, out / "fig6_latency_detailed.png")]
