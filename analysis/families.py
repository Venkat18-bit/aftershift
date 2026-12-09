"""Algorithm families: each method compared against its own base version (team plan section 5,
"each algorithm vs its base version"). Shared by the analysis (analysis/make_figures.py) and the
dashboard (app/), so both use the same grouping.

Owner: Vaenkatakrishnan Srinivasan (Member 3). The Member 1 and Member 2 entries name teammates'
agents and bases from the team plan (section 4); they confirm them in review.

A family is defined by REGISTRY names (experiments/registry.py, the `agent` field of a config
entry), not by config labels. One registry agent can appear under several labels with different
parameters (e.g. LSS-LRTA* with search spaces 1, 10, 30, 100), and all of them belong to the
family. The base must be exactly one configuration, so that every member is compared against the
same runs.

Resolution against an experiment's config.json:
    ok       -- the base and every member agent have runs
    partial  -- the base and some member agents have runs; the missing ones are named in the note
    skipped  -- the base or all member agents have no runs ("not run yet"); no comparison is made
Agents that belong to no family (e.g. qlearning_door_memory) are listed, never silently dropped.
"""

from dataclasses import dataclass

from analysis.tables import PAIRED_METRICS, paired_rows


@dataclass(frozen=True)
class Family:
    key: str                     # short id, e.g. "member3"
    member: str                  # owner, from the team plan
    title: str                   # what the family is, for tables and the dashboard
    agents: tuple[str, ...]      # registry names of the family's methods
    base: str                    # registry name of the base version they are compared against
    hypotheses: tuple[str, ...]  # the owner's hypotheses (keys of HYPOTHESES)


# Team plan section 4 ("Comparisons" / "Base comparison" of each member).
FAMILIES = (
    Family("member1", "Jimil Patel", "LRTA* and LSS-LRTA* (all search-space sizes)",
           agents=("lrta", "lss_lrta"), base="astar_replan", hypotheses=("H1",)),
    Family("member2", "Shrishail Patil", "Monte Carlo Tree Search (UCT)",
           agents=("mcts",), base="pure_mc", hypotheses=()),
    Family("member3", "Vaenkatakrishnan Srinivasan", "Active ADP (plain, door-memory, recency)",
           agents=("adp_plain", "adp_door_memory", "adp_recency"), base="qlearning_plain",
           hypotheses=("H3", "H4")),
)

# Team plan section 5, word for word. H2 and H5 compare methods of different members.
HYPOTHESES = {
    "H1": "After a change, LSS-LRTA* returns within 10% of oracle cost in fewer trips than LRTA*; "
          "larger search spaces need fewer trips but more time per decision; grid-distance start "
          "beats zero.",
    "H2": "With slips, MCTS achieves lower excess cost than LRTA* given ≥1,000 simulations per "
          "move.",
    "H3": "After a blocked route, door-memory ADP needs ≥50% fewer episodes than plain ADP (whose "
          "counts mix old/new building) in ≥8 of 10 seeds.",
    "H4": "Door-memory ADP uses a newly opened shortcut soon after seeing it; plain ADP rarely does "
          "(partly because the exploration function stops after N_e tries).",
    "H5": "At the highest change frequency, the learners don't fully recover between changes while "
          "MCTS does.",
}
CROSS_MEMBER = ("H2", "H5")


@dataclass(frozen=True)
class ResolvedFamily:
    family: Family
    labels: tuple[str, ...]      # config labels of the member agents found, in config order
    base_label: str | None       # config label of the base, None if it has no runs
    status: str                  # ok | partial | skipped
    note: str                    # what is missing ("" when ok)


def _entries(config):
    """(label, registry name) of every agent in the config, in config order."""
    return [(a.get("label", a["agent"]), a["agent"]) for a in config["agents"]]


def resolve_family(family, config):
    """Which of the family's agents and which base label the experiment actually ran."""
    entries = _entries(config)
    base_labels = [label for label, name in entries if name == family.base]
    if len(base_labels) > 1:
        raise ValueError(f"family {family.key}: base {family.base!r} has several configurations "
                         f"{base_labels}; a base must be exactly one")
    labels = tuple(label for label, name in entries if name in family.agents)
    present = {name for _, name in entries}
    missing = [name for name in family.agents if name not in present]

    if not labels or not base_labels:
        parts = []
        if not labels:
            parts.append(f"no runs of {', '.join(family.agents)}")
        if not base_labels:
            parts.append(f"no runs of the base {family.base}")
        return ResolvedFamily(family, labels, base_labels[0] if base_labels else None,
                              "skipped", "not run yet: " + "; ".join(parts))
    if missing:
        return ResolvedFamily(family, labels, base_labels[0], "partial",
                              f"not run yet: {', '.join(missing)}")
    return ResolvedFamily(family, labels, base_labels[0], "ok", "")


def resolve_families(config, families=FAMILIES):
    return [resolve_family(f, config) for f in families]


def agents_outside_families(config, families=FAMILIES):
    """Config labels whose registry name is neither a member nor a base of any family."""
    known = {name for f in families for name in (*f.agents, f.base)}
    return [label for label, name in _entries(config) if name not in known]


def family_rows(resolved, outside=()):
    """Rows of families.csv: one per family, then one per agent outside every family."""
    rows = [{"family": r.family.key, "member": r.family.member, "title": r.family.title,
             "agents": ";".join(r.labels), "base": r.base_label or "", "status": r.status,
             "hypotheses": ";".join(r.family.hypotheses), "note": r.note}
            for r in resolved]
    rows += [{"family": "", "member": "", "title": "", "agents": label, "base": "",
              "status": "outside", "hypotheses": "",
              "note": "in no family: appears only in the cross-agent tables"}
             for label in outside]
    return rows


def member_labels(resolved, key):
    """Config labels of one family (members and base) that have runs; () if not resolved."""
    for r in resolved:
        if r.family.key == key and r.status != "skipped":
            return (*r.labels, r.base_label)
    return ()


# The metrics of the compact family table (the paired metrics, in the same order).
SUMMARY_METRICS = PAIRED_METRICS


def family_summary_rows(stats, paired, resolved, metrics=SUMMARY_METRICS):
    """Rows of table_family_summary.csv: per family, scenario, agent (members, then the base) and
    metric, the agent's own statistics from table_stats (mean, 95% t-CI, d, NR) next to its paired
    difference to the family's base from table_paired_vs_family_base (empty for the base itself).
    Nothing is recomputed: both inputs are the rows written to those CSVs.
    first_episode_timed_out: seeds whose first Phase-2 episode hit the step limit; for those the
    first-episode cost is a lower bound (and so is a difference that includes it)."""
    stat = {(r["scenario"], r["agent"], r["metric"]): r for r in stats}
    diff = {(r["family"], r["scenario"], r["agent"], r["metric"]): r for r in paired}
    scenarios = list(dict.fromkeys(r["scenario"] for r in stats))
    rows = []
    for fam in resolved:
        if fam.status == "skipped":
            continue
        for scenario in scenarios:
            for label in (*fam.labels, fam.base_label):
                success = stat.get((scenario, label, "first_phase2_episode.success"))
                for metric in metrics:
                    s = stat.get((scenario, label, metric))
                    if s is None:
                        continue
                    d = diff.get((fam.family.key, scenario, label, metric), {})
                    timed_out = ""
                    if metric == "first_phase2_episode.cost" and success is not None:
                        timed_out = round(success["n_seeds"] * (1 - success["mean"]))
                    rows.append({
                        "family": fam.family.key, "member": fam.family.member,
                        "scenario": scenario, "map": s["map"], "test": s["test"],
                        "agent": label, "role": "base" if label == fam.base_label else "member",
                        "base": fam.base_label, "metric": metric, "n_seeds": s["n_seeds"],
                        "mean": s["mean"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                        "n_distinct": s["n_distinct"], "n_not_recovered": s["n_not_recovered"],
                        "first_episode_timed_out": timed_out,
                        "diff_vs_base": d.get("mean_diff"), "diff_t_ci_lo": d.get("t_ci_lo"),
                        "diff_t_ci_hi": d.get("t_ci_hi"), "diff_n_pairs": d.get("n_pairs"),
                        "diff_n_distinct": d.get("n_distinct")})
    return rows


def family_paired_rows(runs, resolved, scenarios, metrics=PAIRED_METRICS):
    """Rows of table_paired_vs_family_base.csv: per family (not skipped), every member agent
    against the family's base, per seed (difference = member - base). Reuses tables.paired_rows,
    so the statistics are exactly those of table_paired_vs_plain.csv."""
    rows = []
    for r in resolved:
        if r.status == "skipped":
            continue
        for row in paired_rows(runs, [*r.labels, r.base_label], scenarios, metrics,
                               base=r.base_label):
            rows.append({"family": r.family.key, "member": r.family.member, **row})
    return rows
