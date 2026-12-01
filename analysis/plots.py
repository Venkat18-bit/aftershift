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
"""

import matplotlib

matplotlib.use("Agg")          # files only, no window (works the same on Windows and macOS)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

from analysis.load import WINDOW_BEFORE  # noqa: E402
from analysis.stats import ci_note, count_distinct, mean_ci  # noqa: E402
from analysis.tables import group_runs, write_csv  # noqa: E402

# Categorical slots in fixed order (dataviz reference palette, light mode).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DPI = 200

AGENT_NAMES = {"adp_plain": "plain ADP", "adp_door_memory": "door-memory ADP",
               "adp_recency_0.95": "recency ADP (λ = 0.95)",
               "qlearning_plain": "Q-learning (α = 1.0)"}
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


def agent_styles(agents):
    """{label: (colour, marker, display name)} in config order. More than 8 agents: fold or
    facet instead of inventing a ninth colour."""
    if len(agents) > len(PALETTE):
        raise ValueError(f"{len(agents)} agents, palette has {len(PALETTE)} slots")
    return {a: (PALETTE[i], MARKERS[i], AGENT_NAMES.get(a, a)) for i, a in enumerate(agents)}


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


def _draw_window(ax, rows, agents, styles, title):
    x = None
    means = {}
    for label in agents:
        mine = [r for r in rows if r["agent"] == label]
        if not mine:
            continue
        color, _, name = styles[label]
        x = np.array([r["episode_from_change"] for r in mine])
        mean = np.array([r["mean"] for r in mine], dtype=float)
        lo = np.array([r["ci_lo"] if r["ci_lo"] is not None else r["mean"] for r in mine],
                      dtype=float)
        hi = np.array([r["ci_hi"] if r["ci_hi"] is not None else r["mean"] for r in mine],
                      dtype=float)
        means[label] = mean
        ax.fill_between(x, np.maximum(lo, 1e-3), hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=color, label=name)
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
    use_log = np.nanmax(values_all) / np.nanmin(values_all) > LOG_SPAN
    if use_log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(0, np.nanmax(values_all) * 1.15)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_title(title, loc="left")
    values = list(means.values())
    if len(values) > 1 and all(np.allclose(v, values[0], equal_nan=True) for v in values):
        ax.text(0.98, 0.04, "all agents identical:\nlines overlap", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=TEXT_2)
    return use_log


def _cost_label(use_log):
    return "episode cost (log scale)" if use_log else "episode cost"


def _window_legend(fig, agents, styles, any_timeout, **kw):
    handles = [Line2D([], [], color=styles[a][0], label=styles[a][2]) for a in agents]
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
        main = [r for r in rows if r["scenario"] == MAIN_SCENARIO]
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        use_log = _draw_window(ax, main, agents, styles, scenario_title(MAIN_SCENARIO, by_scen))
        ax.text(-0.3, 0.02, " door change", transform=ax.get_xaxis_transform(), fontsize=8,
                color=TEXT_2)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(_cost_label(use_log))
        _window_legend(fig, agents, styles, any(r["n_timed_out"] for r in main),
                       loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
        fig.text(0.0, -0.17, "Mean over 10 evaluation seeds with 95% t-CI band. "
                 "Distinct Phase-2 runs per agent: see fig1_change_window.csv.",
                 fontsize=7, color=TEXT_2)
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


def _draw_bars(ax, rows, agents, styles, maps, ref=None):
    """Grouped bars: one group per map, one bar per agent; error bars = 95% t-CI."""
    width = 0.8 / len(agents)
    for j, label in enumerate(agents):
        color, _, name = styles[label]
        for i, m in enumerate(maps):
            r = next((r for r in rows if r["map"] == m and r["agent"] == label), None)
            if r is None:
                continue
            xpos = i - 0.4 + width * (j + 0.5)
            hatch = LOWER_BOUND_HATCH if r["n_lower_bound"] else None
            ax.bar(xpos, r["mean"], width * 0.9, color=color, hatch=hatch,
                   edgecolor=SURFACE if hatch is None else TEXT, linewidth=0 if hatch is None else 0.4)
            if r["ci_lo"] is not None:
                ax.errorbar(xpos, r["mean"], yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]],
                            color=TEXT_2, linewidth=1.0, capsize=2)
            ax.annotate(f"d={r['n_distinct']}", (xpos, r["ci_hi"] if r["ci_hi"] is not None else r["mean"]),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6, color=TEXT_2)
    if ref is not None:
        for i, m in enumerate(maps):
            if m in ref:
                ax.hlines(ref[m], i - 0.42, i + 0.42, color=TEXT, linestyle="--", linewidth=1.0)
    ax.set_xticks(range(len(maps)), [MAP_NAMES.get(m, m) for m in maps])
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)


def _bar_legend(fig, agents, styles, any_lower, lower_label, extra=(), **kw):
    handles = [Patch(color=styles[a][0], label=styles[a][2]) for a in agents]
    handles += list(extra)
    if any_lower:
        handles.append(Patch(facecolor=SURFACE, edgecolor=TEXT, hatch=LOWER_BOUND_HATCH,
                             label=lower_label))
    fig.legend(handles=handles, **kw)


def _bar_figure(rows, agents, styles, ylabel, title, sharey, ref_by_test=None):
    tests = list(dict.fromkeys(r["test"] for r in rows))
    fig, axes = plt.subplots(1, len(tests), figsize=(4.6 * len(tests), 3.6), sharey=sharey,
                             squeeze=False)
    for k, test in enumerate(tests):
        mine = [r for r in rows if r["test"] == test]
        maps = list(dict.fromkeys(r["map"] for r in mine))
        ax = axes[0][k]
        _draw_bars(ax, mine, agents, styles, maps,
                   ref=(ref_by_test or {}).get(test))
        ax.set_title(TEST_NAMES.get(test, test), loc="left")
        if k == 0 or not sharey:
            ax.set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def fig2_relative_excess(runs, agents, scenarios, out):
    """Phase-2 excess / (oracle cost after the change x Phase-2 episodes), bars with 95% CI."""
    _style()
    styles = agent_styles(agents)
    rows = bar_data(runs, agents, scenarios, value=lambda r: r.rel_excess,
                    lower_bound=lambda r: r.summary["phase2.success_rate"] < 1)
    csv_path = out / "fig2_relative_excess.csv"
    write_csv(csv_path, rows)
    fig = _bar_figure(rows, agents, styles, "relative excess cost\n(Phase-2 excess / oracle cost)",
                      "Phase-2 relative excess cost (mean, 95% t-CI; d = distinct runs of 10)",
                      sharey=True)
    _bar_legend(fig, agents, styles, any(r["n_lower_bound"] for r in rows),
                "some Phase-2 episodes timed out (900 steps): a lower bound",
                loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    return [csv_path, _save(fig, out / "fig2_relative_excess.png")]


def fig3_first_episode_cost(runs, agents, scenarios, out):
    """Cost of the first episode after the change, with the oracle cost after the change."""
    _style()
    styles = agent_styles(agents)
    rows = bar_data(runs, agents, scenarios,
                    value=lambda r: r.summary["first_phase2_episode.cost"],
                    lower_bound=lambda r: r.summary["first_phase2_episode.success"] is False)
    groups = group_runs(runs)
    ref_by_test = {}
    for row in rows:
        r0 = groups[(row["scenario"], row["agent"])][0]
        oracle = r0.summary["first_phase2_episode.cost"] - r0.summary["first_phase2_episode.excess_cost"]
        row["oracle_after_change"] = oracle
        ref_by_test.setdefault(row["test"], {})[row["map"]] = oracle
    csv_path = out / "fig3_first_episode_cost.csv"
    write_csv(csv_path, rows)
    fig = _bar_figure(rows, agents, styles, "cost of the first episode after the change",
                      "First Phase-2 episode cost (mean, 95% t-CI; d = distinct runs of 10)",
                      sharey=False, ref_by_test=ref_by_test)
    oracle_handle = Line2D([], [], color=TEXT, linestyle="--", linewidth=1.0,
                           label="oracle cost after the change")
    _bar_legend(fig, agents, styles, any(r["n_lower_bound"] for r in rows),
                "first episode timed out (900 steps): a lower bound", extra=[oracle_handle],
                loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    return [csv_path, _save(fig, out / "fig3_first_episode_cost.png")]
