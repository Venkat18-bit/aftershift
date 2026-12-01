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


def key_numbers(analysis_dir):
    """(cards, missing): the Overview cards that the CSVs support, and the names of those whose
    source rows are missing (left out, never filled in)."""
    cards, missing = [], []
    for make in CARDS:
        card = make(analysis_dir)
        (cards.append(card) if card else missing.append(make.__name__))
    return cards, missing
