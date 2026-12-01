"""Read the analysis outputs (results/<experiment>/analysis/*.csv) for the dashboard pages.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Nothing is recomputed from the runs: every number shown comes from a CSV that
`python -m analysis.make_figures` wrote. Plain functions (no Streamlit), tested with pytest.
"""

import csv
from pathlib import Path

from analysis.plots import MAP_NAMES
from analysis.tables import BASE_AGENT

ANALYSIS_DIR = "analysis"
OWN_FAMILY = "member3"       # the storyline's family: the ADP versions vs Q-learning


def read_rows(path):
    """A CSV as a list of dicts (all values text), or [] if the file is missing or empty."""
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(text):
    """CSV cell -> float, or None for an empty cell."""
    return float(text) if text not in ("", None) else None


def family(analysis_dir, key=OWN_FAMILY):
    """(member labels, base label) of a family from families.csv, or None if it did not run."""
    for row in read_rows(Path(analysis_dir) / "families.csv"):
        if row["family"] == key and row["status"] != "skipped":
            return row["agents"].split(";"), row["base"]
    return None


def _range(values, fmt):
    lo, hi = min(values), max(values)
    return fmt(lo) if lo == hi else f"{fmt(lo)}–{fmt(hi)}"


# ---------- the Overview cards ----------

def card_recovery_vs_base(analysis_dir):
    """How many fewer recovery episodes (b, 10%) each ADP version needs than Q-learning after a
    blocked route: per-seed paired means from table_paired_vs_family_base.csv."""
    fam = family(analysis_dir)
    if fam is None:
        return None
    labels, base = fam
    rows = [r for r in read_rows(Path(analysis_dir) / "table_paired_vs_family_base.csv")
            if r["family"] == OWN_FAMILY and r["test"] == "blocked_route"
            and r["metric"] == "recovery_episodes.0.10" and r["agent"] in labels
            and number(r["mean_diff"]) is not None]
    if not rows:
        return None
    fewer = [-number(r["mean_diff"]) for r in rows]          # mean_diff = agent - base
    distinct = [int(r["n_distinct"]) for r in rows]
    detail = (f"Every ADP version vs Q-learning, after a blocked route ({len(rows)} map × agent "
              f"comparisons, recovery (b) at 10%). Based on {_range(distinct, str)} distinct run "
              "pairs per comparison.")
    if all(x > 0 for x in fewer):
        return {"value": _range(fewer, lambda v: f"{v:g}"),
                "label": "fewer episodes to recover than Q-learning", "detail": detail,
                "source": "table_paired_vs_family_base.csv"}
    return {"value": _range([-x for x in fewer], lambda v: f"{v:+g}"),
            "label": "episodes to recover, ADP version − Q-learning", "detail": detail,
            "source": "table_paired_vs_family_base.csv"}


def card_h3(analysis_dir):
    """On how many blocked-route maps H3 holds (hypotheses_h3.csv, role = hypothesis)."""
    rows = [r for r in read_rows(Path(analysis_dir) / "hypotheses_h3.csv")
            if r["role"] == "hypothesis"]
    if not rows:
        return None
    # The CSV writes booleans as True / False (hypotheses.md shows them as yes / no).
    holds = [MAP_NAMES.get(r["map"], r["map"]) for r in rows if r["holds"] == "True"]
    where = f"holds on {', '.join(holds)}" if holds else "holds on no map"
    return {"value": f"{len(holds)} of {len(rows)}",
            "label": "blocked-route maps where H3 holds",
            "detail": f"Door-memory ADP needs ≥ 50% fewer recovery episodes than plain ADP in ≥ 8 "
                      f"of 10 seeds: {where}.",
            "source": "hypotheses_h3.csv"}


def card_plain_timeouts(analysis_dir):
    """Runs in which plain ADP's first episode after a blocked route hit the step limit, from
    the mean first-episode success in table_stats.csv (timeouts = n_used x (1 - mean))."""
    rows = [r for r in read_rows(Path(analysis_dir) / "table_stats.csv")
            if r["agent"] == BASE_AGENT and r["test"] == "blocked_route"
            and r["metric"] == "first_phase2_episode.success"]
    if not rows:
        return None
    runs = sum(int(r["n_used"]) for r in rows)
    timeouts = round(sum(int(r["n_used"]) * (1 - number(r["mean"])) for r in rows))
    return {"value": f"{timeouts} / {runs}",
            "label": "runs where plain ADP's first episode after a blocked route timed out",
            "detail": "It hit the step limit, so its costs there are lower bounds: comparisons "
                      "against it are conservative.",
            "source": "table_stats.csv"}


def card_phase1_ratio(analysis_dir):
    """How many times fewer environment steps the ADP versions need than Q-learning to level
    off in Phase 1 (fig5_tradeoff.csv, scope = all: mean of the six scenario means)."""
    fam = family(analysis_dir)
    if fam is None:
        return None
    labels, base = fam
    means = {r["agent"]: number(r["phase1_steps_to_level_mean"])
             for r in read_rows(Path(analysis_dir) / "fig5_tradeoff.csv") if r["scope"] == "all"}
    if base not in means or not any(a in means for a in labels):
        return None
    ratios = [means[base] / means[a] for a in labels if a in means and means[a]]
    return {"value": _range(ratios, lambda v: f"{v:.1f}") + "×",
            "label": "fewer steps than Q-learning to level off in Phase 1",
            "detail": "Environment steps until the agent levels off in Phase 1, each ADP version "
                      "against Q-learning (mean over the six scenarios).",
            "source": "fig5_tradeoff.csv"}


CARDS = (card_recovery_vs_base, card_h3, card_plain_timeouts, card_phase1_ratio)


# ---------- the Comparison page ----------

THETAS = (("0.05", "5%"), ("0.10", "10%"), ("0.20", "20%"))

# key -> how to read it. source "stats": table_stats.csv (mean, 95% t-CI, n_distinct);
# "latency": fig6_latency.csv from the --timing runs (no t-CI; see latency_rows).
# lower_bound_if: the table_stats metric whose mean < 1 means some value was cut off by the
# step limit (a timed-out episode), so the mean is a lower bound.
METRICS = {
    **{f"recovery_episodes.{t}": {"label": f"Recovery (b): episodes, at {p}", "source": "stats",
                                  "unit": "episodes"} for t, p in THETAS},
    **{f"recovery_steps.{t}": {"label": f"Recovery (a): steps, at {p}", "source": "stats",
                               "unit": "environment steps"} for t, p in THETAS},
    "rel_excess": {"label": "Phase-2 relative excess cost", "source": "stats",
                   "unit": "excess / (oracle cost × episodes)",
                   "lower_bound_if": "phase2.success_rate"},
    "first_phase2_episode.cost": {"label": "Cost of the first episode after the change",
                                  "source": "stats", "unit": "cost",
                                  "lower_bound_if": "first_phase2_episode.success"},
    "phase2.success_rate": {"label": "Phase-2 success rate", "source": "stats",
                            "unit": "share of episodes reaching the goal"},
    "latency.median": {"label": "Latency: median time per step (timing runs)",
                       "source": "latency", "unit": "seconds per step",
                       "value": "median_of_run_medians",
                       "range": ("run_median_min", "run_median_max"),
                       "interval": "range of the seeds' run medians"},
    "latency.p95": {"label": "Latency: 95th percentile per step (timing runs)",
                    "source": "latency", "unit": "seconds per step",
                    "value": "median_of_run_p95", "range": ("run_p95_min", "run_p95_max"),
                    "interval": "range of the seeds' run 95th percentiles"},
    "latency.mean": {"label": "Latency: mean time per step (timing runs)", "source": "latency",
                     "unit": "seconds per step", "value": "mean", "range": None,
                     "interval": "none (pooled over all steps of the 10 seeds)"},
    "latency.max": {"label": "Latency: slowest single step (timing runs)", "source": "latency",
                    "unit": "seconds", "value": "max", "range": None,
                    "interval": "none (the largest step of the 10 seeds)"},
}
DEFAULT_METRIC = "recovery_episodes.0.10"


def _stats_rows(analysis_dir, scenario):
    """{(agent, metric): row} of table_stats.csv for one scenario."""
    return {(r["agent"], r["metric"]): r for r in read_rows(Path(analysis_dir) / "table_stats.csv")
            if r["scenario"] == scenario}


def stats_comparison(analysis_dir, scenario, metric, agents):
    """Rows (one per agent, in the given order) of a table_stats metric, ready for the table and
    render.draw_ci_bars; plus the agents that have no row. Nothing is recomputed."""
    rows, missing = [], []
    stats = _stats_rows(analysis_dir, scenario)
    bound_metric = METRICS[metric].get("lower_bound_if")
    for agent in agents:
        r = stats.get((agent, metric))
        if r is None:
            missing.append(agent)
            continue
        bound = stats.get((agent, bound_metric)) if bound_metric else None
        rows.append({
            "agent": agent, "mean": number(r["mean"]), "lo": number(r["ci_lo"]),
            "hi": number(r["ci_hi"]), "std": number(r["std"]), "min": number(r["min"]),
            "max": number(r["max"]), "n_seeds": int(r["n_seeds"]), "n_used": int(r["n_used"]),
            "n_not_recovered": int(r["n_not_recovered"]) if r["n_not_recovered"] else 0,
            "n_distinct": int(r["n_distinct"]),
            "lower_bound": bound is not None and number(bound["mean"]) < 1,
            "note": r["note"]})
    return rows, missing


def latency_comparison(analysis_dir, scenario, metric, agents):
    """Rows of a latency metric from fig6_latency.csv (timing runs). The median and 95th
    percentile carry the range across the seeds' per-run values (not a CI); the mean and max
    are pooled exactly and carry no interval."""
    spec = METRICS[metric]
    by_agent = {r["agent"]: r for r in read_rows(Path(analysis_dir) / "fig6_latency.csv")
                if r["scenario"] == scenario and r.get("source", "timing") == "timing"}
    rows, missing = [], []
    for agent in agents:
        r = by_agent.get(agent)
        if r is None:
            missing.append(agent)
            continue
        lo, hi = (number(r[spec["range"][0]]), number(r[spec["range"][1]])) if spec["range"] \
            else (None, None)
        n = int(r["n_runs"])
        rows.append({"agent": agent, "mean": number(r[spec["value"]]), "lo": lo, "hi": hi,
                     "n_seeds": n, "n_used": n, "n_not_recovered": 0, "n_distinct": None,
                     "count_text": f"n={n} runs", "lower_bound": False,
                     "steps": int(r["n_steps"])})
    return rows, missing


def comparison(analysis_dir, scenario, metric, agents):
    """(rows, missing agents) for the Comparison page, from the right CSV for the metric."""
    reader = latency_comparison if METRICS[metric]["source"] == "latency" else stats_comparison
    return reader(analysis_dir, scenario, metric, agents)


def _g(value):
    return "" if value is None else f"{value:.4g}"


def display_rows(rows, metric, names):
    """The Comparison table: one row per agent, numbers as text (4 significant digits). The
    interval column says what the interval is; lower bounds and not-recovered seeds are spelled
    out, never hidden."""
    spec = METRICS[metric]
    interval = "95% t-CI" if spec["source"] == "stats" else spec["interval"]
    out = []
    for r in rows:
        if r["mean"] is None:
            value = "not recovered in any seed"
        else:
            value = _g(r["mean"]) + (" (lower bound)" if r["lower_bound"] else "")
        row = {"agent": names.get(r["agent"], r["agent"]), "value": value,
               f"interval ({interval})": (f"{_g(r['lo'])} – {_g(r['hi'])}"
                                          if r["lo"] is not None else "")}
        if spec["source"] == "stats":
            row.update({"std": _g(r["std"]), "min": _g(r["min"]), "max": _g(r["max"]),
                        "seeds used": f"{r['n_used']} of {r['n_seeds']}",
                        "not recovered": r["n_not_recovered"] if metric.startswith("recovery")
                        else "", "distinct runs": r["n_distinct"], "note": r["note"]})
        else:
            row.update({"runs": r["n_seeds"], "Phase-2 steps": r["steps"]})
        out.append(row)
    return out


# ---------- the Results page ----------

# The figures of analysis/make_figures.py, in paper order: (PNG file, title, caption label in
# the notes, note shown with the caption, CSV of the numbers drawn).
FIGURES = (
    ("fig1_change_window_main.png", "Figure 1: episode cost around the change (map 2)",
     "Figure 1", "", "fig1_change_window.csv"),
    ("fig1_change_window_all.png", "Figure 1, all six scenarios", "Figure 1",
     "The caption describes map 2's blocked route; this version shows all six scenarios.",
     "fig1_change_window.csv"),
    ("fig2_relative_excess.png", "Figure 2: Phase-2 relative excess cost", "Figure 2", "",
     "fig2_relative_excess.csv"),
    ("fig3_first_episode_cost.png", "Figure 3: first episode after the change", "Figure 3", "",
     "fig3_first_episode_cost.csv"),
    ("fig4_recovery.png", "Figure 4: recovery", "Figure 4", "", "table_recovery.csv"),
    ("fig5_tradeoff.png", "Figure 5: learning cost vs excess cost", "Figure 5", "",
     "fig5_tradeoff.csv"),
    ("fig6_latency.png", "Figure 6: computation time per step (timing runs)", "Figure 6", "",
     "fig6_latency.csv"),
    ("fig6_latency_detailed.png", "Figure 6, detailed-logging runs (appendix)",
     "Figure 6 (detailed runs, for comparison; appendix)", "", "fig6_latency_detailed.csv"),
)

# Key tables: (CSV file, title, what it holds).
TABLES = (
    ("table_recovery.csv", "Recovery", "Recovery (a) steps and (b) episodes at 5 / 10 / 20% per "
     "agent and scenario; not-recovered seeds counted, never averaged in."),
    ("table_paired_vs_plain.csv", "Paired vs plain ADP", "Per-seed differences agent − plain "
     "ADP, with t and bootstrap CIs and distinct pairs."),
    ("table_paired_vs_family_base.csv", "Paired vs family base", "Each method against its own "
     "base (the ADP versions − Q-learning), the same statistics."),
    ("families.csv", "Families", "Each algorithm family, its base and whether it ran."),
    ("door_visibility.csv", "Door visibility (H4)", "New-shortcut runs: whether the opened door "
     "was ever seen or bumped, and the closest approach after the change."),
    ("fig5_tradeoff.csv", "Learning cost vs excess", "Phase-1 steps to level off and Phase-2 "
     "relative excess per agent; CI over the six scenario means."),
    ("timing_consistency.csv", "Timing-run check", "Timing runs vs detailed runs: what was "
     "compared and the number of differences."),
    ("table_stats.csv", "All statistics", "Mean, 95% t-CI, spread and n_distinct per agent, "
     "scenario and metric."),
)


def figure_list(analysis_dir, captions):
    """The figures that exist, with their caption from the notes (None if the notes have none),
    and the labels of figures that are missing from the folder."""
    shown, missing = [], []
    for png, title, label, note, csv_name in FIGURES:
        path = Path(analysis_dir) / png
        if not path.is_file():
            missing.append(png)
            continue
        table = Path(analysis_dir) / csv_name
        shown.append({"path": path, "title": title, "caption": captions.get(label),
                      "label": label, "note": note, "csv": table if table.is_file() else None})
    return shown, missing


def filter_rows(rows, **chosen):
    """Rows whose column values are in the chosen lists (an empty or missing list keeps all)."""
    return [r for r in rows if all(not values or r.get(col) in values
                                   for col, values in chosen.items())]


# ---------- the Per-member page ----------

FAMILY_METRICS = ("recovery_episodes.0.10", "recovery_steps.0.10", "rel_excess",
                  "first_phase2_episode.cost", "phase2.success_rate")
PAIRED_LABELS = {"rel_excess": "relative excess", "phase2.excess_cost_total": "Phase-2 excess cost",
                 "first_phase2_episode.cost": "first-episode cost",
                 "recovery_episodes.0.10": "recovery (b) episodes, 10%",
                 "recovery_steps.0.10": "recovery (a) steps, 10%"}


def family_metric_table(analysis_dir, scenario, agents, names):
    """One row per agent (the family's agents, then its base), one column per key metric:
    "mean [CI lo, hi] · d=k", with "(lower bound)" and "NR k/n" written out."""
    out = []
    per_metric = {m: {r["agent"]: r for r in stats_comparison(analysis_dir, scenario, m, agents)[0]}
                  for m in FAMILY_METRICS}
    for agent in agents:
        row = {"agent": names.get(agent, agent)}
        for m in FAMILY_METRICS:
            r = per_metric[m].get(agent)
            if r is None:
                cell = ""
            elif r["mean"] is None:
                cell = f"NR {r['n_not_recovered']}/{r['n_seeds']}"
            else:
                cell = f"{_g(r['mean'])}"
                if r["lo"] is not None and r["lo"] != r["hi"]:
                    cell += f" [{_g(r['lo'])}, {_g(r['hi'])}]"
                cell += f" · d={r['n_distinct']}"
                if r["lower_bound"]:
                    cell += " (lower bound)"
                if r["n_not_recovered"]:
                    cell += f" · NR {r['n_not_recovered']}/{r['n_seeds']}"
            row[METRICS[m]["label"]] = cell
        out.append(row)
    return out


def paired_vs_base(analysis_dir, family_key, scenario, names):
    """table_paired_vs_family_base.csv rows of one family and scenario, for display: the mean
    per-seed difference (agent - base) with its t and bootstrap CIs and distinct pairs."""
    out = []
    for r in read_rows(Path(analysis_dir) / "table_paired_vs_family_base.csv"):
        if r["family"] != family_key or r["scenario"] != scenario:
            continue
        has = number(r["mean_diff"]) is not None
        out.append({
            "agent": names.get(r["agent"], r["agent"]),
            "metric": PAIRED_LABELS.get(r["metric"], r["metric"]),
            "mean difference (agent − base)": _g(number(r["mean_diff"])) if has else "",
            "95% t-CI": f"{_g(number(r['t_ci_lo']))} – {_g(number(r['t_ci_hi']))}" if has else "",
            "bootstrap CI": (f"{_g(number(r['boot_ci_lo']))} – {_g(number(r['boot_ci_hi']))}"
                             if has else ""),
            "seed pairs": r["n_pairs"], "distinct pairs": r["n_distinct"], "note": r["note"]})
    return out


def hypothesis_summary(md_text, key):
    """The verdict sentences of one hypothesis in the generated hypotheses.md: the lines of its
    "## <key>: ..." section that are not part of the table. [] if the section is missing."""
    lines, inside = [], False
    for line in (md_text or "").splitlines():
        if line.startswith("## "):
            inside = line.startswith(f"## {key}:")
            continue
        if inside and line.strip() and not line.lstrip().startswith("|"):
            lines.append(line)
    return lines


def own_hypothesis_status(key, resolved, analysis_dir):
    """A member's own hypothesis: 'tested' only if hypotheses_<key>.csv exists; otherwise 'not
    tested yet' with the reasons (the family's missing runs, the missing analysis output)."""
    output = f"hypotheses_{key.lower()}.csv"
    if (Path(analysis_dir) / output).is_file():
        return {"key": key, "status": "tested", "reasons": [], "output": output}
    reasons = [resolved.note] if resolved.note else []
    reasons.append(f"no analysis output ({output})")
    return {"key": key, "status": "not tested yet", "reasons": reasons, "output": None}


def hypothesis_rows(analysis_dir, key):
    """Rows of hypotheses_<key>.csv (e.g. hypotheses_h3.csv); [] if there is no such file."""
    return read_rows(Path(analysis_dir) / f"hypotheses_{key.lower()}.csv")


# ---------- cross-member hypotheses (H2, H5): status only, never a verdict without its CSV ----

REQUIREMENTS = {
    "H2": {"needs": "runs with slips (slip probability > 0) of MCTS and LRTA*",
           "agents": ("mcts", "lrta"), "slips": True, "test": None,
           "output": "hypotheses_h2.csv"},
    "H5": {"needs": "repeated-change runs of MCTS and at least one learner",
           "agents": ("mcts",), "slips": False, "test": "repeated",
           "output": "hypotheses_h5.csv"},
}


def hypothesis_status(key, config, scenarios, analysis_dir):
    """What H2 / H5 would need, what of it this experiment has, and whether an analysis output
    for it exists. Status 'tested' only if that output file exists; otherwise 'not tested yet'."""
    req = REQUIREMENTS[key]
    present = {a["agent"] for a in config.get("agents", [])}
    missing = [f"no runs of {a}" for a in req["agents"] if a not in present]
    if req["slips"] and not float(config.get("slip_prob", 0) or 0) > 0:
        missing.append("no slips in this experiment (slip probability 0)")
    if req["test"] and not any(s.endswith(f"_{req['test']}") for s in scenarios):
        missing.append(f"no {req['test']}-change scenarios in this experiment")
    output = Path(analysis_dir) / req["output"]
    if output.is_file():
        return {"key": key, "status": "tested", "needs": req["needs"], "missing": missing,
                "output": req["output"]}
    missing.append(f"no analysis output ({req['output']})")
    return {"key": key, "status": "not tested yet", "needs": req["needs"], "missing": missing,
            "output": None}


def key_numbers(analysis_dir):
    """(cards, missing): the Overview cards that the CSVs support, and the names of those whose
    source rows are missing (left out, never filled in)."""
    cards, missing = [], []
    for make in CARDS:
        card = make(analysis_dir)
        (cards.append(card) if card else missing.append(make.__name__))
    return cards, missing
