"""Paper-only variants of the analysis figures, redrawn from the saved figure CSVs.

Owner: Vaenkatakrishnan Srinivasan (Member 3, analysis)

Run from the repository root:
    python -m analysis.paper_figures
which writes results/core_eval/analysis/fig2_relative_excess_blocked.png.

fig2_relative_excess_blocked.png is figure 2 (Phase-2 relative excess) with only the three
blocked-route panels. In the new-shortcut panels all 12 agents have identical values (none finds
the shortcut), which the paper states in its text, so the row is left out to save space.

Nothing is recomputed: the bars are drawn from fig2_relative_excess.csv, the exact numbers of
figure 2, with the same drawing code (analysis.plots._bar_figure) and the same agent colours and
markers (agent_styles over all agents in the CSV's order, which is the experiment's config order).
"""

import csv
from pathlib import Path

from analysis.plots import _bar_figure, _save, _style, agent_styles

ANALYSIS_DIR = Path("results") / "core_eval" / "analysis"


def read_bar_rows(csv_path):
    """Rows of a figure-2/3 CSV with the numeric fields as numbers (as _bar_figure expects)."""
    rows = []
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for key in ("mean", "ci_lo", "ci_hi"):
                r[key] = float(r[key]) if r[key] != "" else None
            for key in ("n", "n_distinct", "n_lower_bound"):
                r[key] = int(r[key])
            rows.append(r)
    return rows


def fig2_blocked_only(analysis_dir=ANALYSIS_DIR, out_dir=None):
    """Figure 2 with the blocked-route panels only. Returns the path of the PNG."""
    analysis_dir = Path(analysis_dir)
    out_dir = Path(out_dir) if out_dir is not None else analysis_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_bar_rows(analysis_dir / "fig2_relative_excess.csv")
    agents = list(dict.fromkeys(r["agent"] for r in rows))    # config order, all agents
    styles = agent_styles(agents)                               # same colours as figure 2
    blocked = [r for r in rows if r["test"] == "blocked_route"]
    _style()
    fig = _bar_figure(blocked, agents, styles,
                      "relative excess cost (Phase-2 excess / oracle cost)",
                      "Phase-2 relative excess cost, blocked route (mean, 95% t-CI; "
                      "d = distinct runs of 10)",
                      shared=True,
                      lower_label="some Phase-2 episodes timed out (900 steps): a lower bound")
    return _save(fig, out_dir / "fig2_relative_excess_blocked.png")


if __name__ == "__main__":
    print(fig2_blocked_only())
