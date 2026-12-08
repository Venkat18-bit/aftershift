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

from analysis.load import WINDOW_BEFORE  # noqa: E402
from analysis.stats import ci_note, count_distinct, mean_ci  # noqa: E402
from analysis.tables import group_runs, write_csv  # noqa: E402
from analysis.timing import latency_rows  # noqa: E402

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


def _draw_recovery(ax, rows, agents, styles, maps):
    """Bars of recovered seeds' means; seeds that never recovered get a grey hatched bar up to the
    top of the axis, labelled "NR k/n" -- it is not a value, only "more than the segment"."""
    width = 0.8 / len(agents)
    top = ax.get_ylim()[1]
    for j, label in enumerate(agents):
        color = styles[label][0]
        for i, m in enumerate(maps):
            r = next((r for r in rows if r["map"] == m and r["agent"] == label), None)
            if r is None:
                continue
            xpos = i - 0.4 + width * (j + 0.5)
            if r["n_recovered"]:
                ax.bar(xpos, r["mean"], width * 0.9, color=color, edgecolor=SURFACE, linewidth=0)
                if r["ci_lo"] is not None:
                    ax.errorbar(xpos, r["mean"], yerr=[[r["mean"] - r["ci_lo"]],
                                                       [r["ci_hi"] - r["mean"]]],
                                color=TEXT_2, linewidth=1.0, capsize=2)
                ax.annotate(f"{r['mean']:.0f}\nd={r['n_distinct']}",
                            (xpos, r["ci_hi"] if r["ci_hi"] is not None else r["mean"]),
                            xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom", fontsize=6, color=TEXT_2)
            if r["n_not_recovered"]:
                base = r["mean"] if r["n_recovered"] else 0.0
                ax.bar(xpos, top - base, width * 0.9, bottom=base, color=NR_COLOR,
                       hatch="xx", edgecolor=color, linewidth=1.2)
                ax.text(xpos, top * 0.5, f"NR {r['n_not_recovered']}/{r['n_seeds']} ↑",
                        rotation=90, ha="center", va="center", fontsize=7, color=TEXT,
                        bbox={"boxstyle": "round,pad=0.15", "facecolor": SURFACE,
                              "edgecolor": "none"})
    ax.set_xticks(range(len(maps)), [MAP_NAMES.get(m, m) for m in maps])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, top)


def fig4_recovery(runs, agents, scenarios, out):
    """Recovery (a) steps and (b) episodes at theta = 10%: rows = measure, columns = test."""
    _style()
    styles = agent_styles(agents)
    rows = recovery_data(runs, agents, scenarios)
    csv_path = out / "table_recovery.csv"
    write_csv(csv_path, rows)
    main = [r for r in rows if r["theta"] == RECOVERY_THETA]
    tests = list(dict.fromkeys(r["test"] for r in main))
    measures = [("episodes", "(b) episodes until 5 in a row\nwithin 10% of the oracle"),
                ("steps", "(a) steps until the final\nnear-optimal stretch")]
    fig, axes = plt.subplots(len(measures), len(tests), figsize=(4.6 * len(tests), 6.4),
                             squeeze=False)
    for i, (kind, ylabel) in enumerate(measures):
        mine = [r for r in main if r["measure"] == kind]
        recovered = [r["ci_hi"] if r["ci_hi"] is not None else r["mean"]
                     for r in mine if r["n_recovered"]]
        top = (max(recovered) if recovered else 1.0) * 1.25
        for k, test in enumerate(tests):
            cell = [r for r in mine if r["test"] == test]
            maps = list(dict.fromkeys(r["map"] for r in cell))
            ax = axes[i][k]
            ax.set_ylim(0, top)                         # same scale across tests within a row
            _draw_recovery(ax, cell, agents, styles, maps)
            ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(TEST_NAMES.get(test, test), loc="left")
    fig.suptitle("Recovery after the change at θ = 10% (mean over recovered seeds, 95% t-CI; "
                 "d = distinct runs)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    handles = [Patch(color=styles[a][0], label=styles[a][2]) for a in agents]
    handles.append(Patch(facecolor=NR_COLOR, hatch="xx", edgecolor=TEXT,
                         label="NR k/n ↑: not recovered within the 100 Phase-2 episodes in k of n "
                               "seeds; true value is beyond the axis (bar height is not a value)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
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
    pooled_x = {r["agent"]: r["phase1_steps_to_level_mean"] for r in rows if r["scope"] == "all"}
    x_span = max(pooled_x.values()) or 1.0
    labelled_right = []      # x positions whose label is already on the right
    for label in agents:
        color, marker, name = styles[label]
        mine = [r for r in rows if r["agent"] == label]
        if not mine:
            continue
        pooled = mine[0]
        for r in mine[1:]:
            ax.plot(r["phase1_steps_to_level_mean"], r["rel_excess_mean"], marker=marker,
                    markersize=5, color=color, alpha=0.35, linestyle="none")
        xerr = ([[pooled["phase1_steps_to_level_mean"] - pooled["phase1_ci_lo"]],
                 [pooled["phase1_ci_hi"] - pooled["phase1_steps_to_level_mean"]]])
        yerr = ([[pooled["rel_excess_mean"] - pooled["rel_excess_ci_lo"]],
                 [pooled["rel_excess_ci_hi"] - pooled["rel_excess_mean"]]])
        ax.errorbar(pooled["phase1_steps_to_level_mean"], pooled["rel_excess_mean"],
                    xerr=xerr, yerr=yerr, marker=marker, markersize=9, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none",
                    elinewidth=1.0, capsize=2, label=name, zorder=3)
        suffix = " (≥: lower bound)" if pooled["rel_excess_lower_bound"] else ""
        px = pooled["phase1_steps_to_level_mean"]
        # Two agents at (almost) the same x: the second one's label goes below-right of its
        # marker instead of above-right, so the two labels do not overlap.
        clash = any(abs(px - x) < 0.05 * x_span for x in labelled_right)
        ax.annotate(name + suffix, (px, pooled["rel_excess_mean"]),
                    xytext=(8, -6) if clash else (8, 6), textcoords="offset points",
                    ha="left", va="top" if clash else "bottom", fontsize=8, color=TEXT)
        if not clash:
            labelled_right.append(px)
    ax.set_xlabel("Phase-1 learning cost: environment steps until levelled off")
    ax.set_ylabel("Phase-2 relative excess cost")
    ax.set_title("Learning cost before the change vs excess cost after it", loc="left")
    ax.set_xlim(left=0)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)   # no clamp at 0: a CI may reach below it
    handles = [Line2D([], [], marker=styles[a][1], color=styles[a][0], linestyle="none",
                      markersize=8, label=styles[a][2]) for a in agents]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.97), ncol=2)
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
                      [styles[r["agent"]][2].split(" (")[0] for r in present],
                      rotation=30, ha="right")
        ax.set_xlim(0.5, len(present) + 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(scenario_title(s, by_scen), loc="left", fontsize=9)
    fig.tight_layout()
    handles = [Patch(color=styles[a][0], label=styles[a][2]) for a in agents]
    handles += [Line2D([], [], marker=m, color=TEXT_2, markeredgecolor=TEXT, linestyle="none",
                       label=text) for _, m, text, _ in LATENCY_MARKERS]
    handles.append(Line2D([], [], color=TEXT_2, label="vertical bar: range over the 10 seeds"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    fig.text(0.0, -0.20, "Phase-2 time in the agent's act() + observe() per step, from the "
             "--timing runs (results/core_eval_timing: same runs, no per-step logging). Timing runs "
             "keep per-run statistics only,\nso the median and 95th percentile are medians over "
             "the seeds of each run's value, not percentiles of all steps pooled; mean and max are "
             "exact over all steps.", fontsize=7, color=TEXT_2, va="top")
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
            patch.set_edgecolor(styles[a][0])
        for i, (d, a) in enumerate(zip(data, present), start=1):
            ax.plot(i, d.mean(), marker="D", markersize=5, color=TEXT, markerfacecolor=SURFACE,
                    linestyle="none")
            ax.plot(i, d.max(), marker="o", markersize=3, color=TEXT_2, linestyle="none")
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(present) + 1), [styles[a][2].split(" (")[0] for a in present],
                      rotation=30, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_title(scenario_title(s, by_scen), loc="left", fontsize=9)
    for row in axes:
        row[0].set_ylabel("seconds per step (log scale)")
    fig.tight_layout()
    handles = [Patch(color=styles[a][0], label=styles[a][2]) for a in agents]
    handles += [Line2D([], [], marker="D", color=TEXT, markerfacecolor=SURFACE, linestyle="none",
                       label="mean"),
                Line2D([], [], marker="o", markersize=3, color=TEXT_2, linestyle="none",
                       label="max"),
                Line2D([], [], color=TEXT_2, label="box 25–75%, line median, whiskers 5–95%")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    fig.text(0.0, -0.09, "Phase-2 time in the agent's act() + observe() per step, all seeds "
             "pooled. Measured in the detailed-logging runs (step logs written during the run), "
             "for comparison with figure 6, which uses the --timing runs.",
             fontsize=7, color=TEXT_2)
    return [csv_path, _save(fig, out / "fig6_latency_detailed.png")]
