"""Tests for analysis/families.py: resolving families against a config, and the per-family paired
table (each method against its own base)."""

from pathlib import Path

import numpy as np
import pytest

from analysis.families import (FAMILIES, HYPOTHESES, Family, agents_outside_families,
                               family_paired_rows, family_rows, family_summary_rows,
                               member_labels, resolve_families, resolve_family)
from analysis.load import RunRecord
from analysis.tables import paired_rows, stats_rows

SCEN = "map2_offices_blocked_route"
M1 = next(f for f in FAMILIES if f.key == "member1")
M3 = next(f for f in FAMILIES if f.key == "member3")


def config(*entries):
    """entries: (label, registry name)."""
    return {"agents": [{"label": label, "agent": name} for label, name in entries]}


CORE = config(("adp_plain", "adp_plain"), ("adp_door_memory", "adp_door_memory"),
              ("adp_recency_0.95", "adp_recency"), ("qlearning_plain", "qlearning_plain"))


def test_core_eval_config_resolves_member3_ok_and_others_skipped():
    by_key = {r.family.key: r for r in resolve_families(CORE)}
    m3 = by_key["member3"]
    assert m3.status == "ok" and m3.note == ""
    assert m3.labels == ("adp_plain", "adp_door_memory", "adp_recency_0.95")   # config order
    assert m3.base_label == "qlearning_plain"
    assert by_key["member1"].status == "skipped"
    assert by_key["member1"].note == ("not run yet: no runs of lrta, lss_lrta; "
                                      "no runs of the base astar_replan")
    assert by_key["member2"].status == "skipped"
    assert agents_outside_families(CORE) == []


def test_partial_family_names_the_missing_agent():
    cfg = config(("lrta", "lrta"), ("astar", "astar_replan"))
    r = resolve_family(M1, cfg)
    assert (r.status, r.note) == ("partial", "not run yet: lss_lrta")


def test_several_sizes_of_one_registry_agent_all_belong_to_the_family():
    cfg = config(("lrta", "lrta"), ("lss_1", "lss_lrta"), ("lss_10", "lss_lrta"),
                 ("lss_100", "lss_lrta"), ("astar", "astar_replan"))
    r = resolve_family(M1, cfg)
    assert r.status == "ok" and r.labels == ("lrta", "lss_1", "lss_10", "lss_100")


def test_members_without_base_are_skipped():
    r = resolve_family(M3, config(("adp_plain", "adp_plain")))
    assert r.status == "skipped" and r.base_label is None
    assert r.note == "not run yet: no runs of the base qlearning_plain"


def test_base_with_two_configurations_is_an_error():
    cfg = config(("adp_plain", "adp_plain"), ("q_a", "qlearning_plain"), ("q_b", "qlearning_plain"))
    with pytest.raises(ValueError, match="q_a"):
        resolve_family(M3, cfg)


def test_agent_outside_every_family_is_listed():
    cfg = config(("adp_plain", "adp_plain"), ("q_door", "qlearning_door_memory"))
    assert agents_outside_families(cfg) == ["q_door"]
    rows = family_rows(resolve_families(cfg), agents_outside_families(cfg))
    assert rows[-1]["agents"] == "q_door" and rows[-1]["status"] == "outside"


def test_every_family_hypothesis_has_a_statement():
    assert all(h in HYPOTHESES for f in FAMILIES for h in f.hypotheses)


# ---------- the paired table, on hand-made run records ----------

def rec(label, seed, rel, rec10=None):
    summary = {"recovery_episodes.0.10": rec10}
    return RunRecord(label=label, agent=label, map="map2_offices", test="blocked_route",
                     scenario=SCEN, seed=seed, tau=200 + seed, run_dir=Path("x"),
                     summary=summary, rel_excess=rel, window_costs=np.zeros(1),
                     window_oracle=np.zeros(1), signature=f"{label}-{seed}", detailed=True)


def runs_core():
    # Q-learning (base) rel 2.0 in all seeds; plain ADP 3,3,3; door-memory 1,2,3.
    return ([rec("qlearning_plain", s, 2.0) for s in range(3)]
            + [rec("adp_plain", s, 3.0) for s in range(3)]
            + [rec("adp_door_memory", s, rel) for s, rel in enumerate([1.0, 2.0, 3.0])]
            + [rec("adp_recency_0.95", s, 2.0) for s in range(3)])


def test_family_paired_rows_are_member_minus_family_base():
    rows = family_paired_rows(runs_core(), resolve_families(CORE), [SCEN], metrics=("rel_excess",))
    by_agent = {r["agent"]: r for r in rows}
    assert set(by_agent) == {"adp_plain", "adp_door_memory", "adp_recency_0.95"}
    assert all(r["family"] == "member3" and r["base"] == "qlearning_plain" for r in rows)
    # plain - Q: 3 - 2 = +1 in every seed
    assert by_agent["adp_plain"]["mean_diff"] == 1.0 and by_agent["adp_plain"]["std"] == 0.0
    # door-memory - Q: -1, 0, +1 -> mean 0, s = 1
    door = by_agent["adp_door_memory"]
    assert door["mean_diff"] == 0.0 and door["std"] == 1.0 and door["per_seed"] == "0:-1;1:0;2:1"
    assert by_agent["adp_recency_0.95"]["mean_diff"] == 0.0


def test_family_rows_carry_exactly_the_paired_rows_statistics():
    """Same input, same base: the family table adds only the family/member columns."""
    runs, resolved = runs_core(), resolve_families(CORE)
    labels = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain"]
    direct = paired_rows(runs, labels, [SCEN], metrics=("rel_excess",), base="qlearning_plain")
    fam = family_paired_rows(runs, resolved, [SCEN], metrics=("rel_excess",))
    assert [{k: v for k, v in r.items() if k not in ("family", "member")} for r in fam] == direct


def test_skipped_families_add_no_rows():
    rows = family_paired_rows(runs_core(), resolve_families(config(("adp_plain", "adp_plain"))),
                              [SCEN], metrics=("rel_excess",))
    assert rows == []


def test_family_summary_puts_own_statistics_next_to_the_paired_difference():
    runs, resolved = runs_core(), resolve_families(CORE)
    labels = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain"]
    stats = stats_rows(runs, labels, [SCEN], metrics={"rel_excess": "phase2"})
    paired = family_paired_rows(runs, resolved, [SCEN], metrics=("rel_excess",))
    rows = family_summary_rows(stats, paired, resolved, metrics=("rel_excess",))
    assert [r["agent"] for r in rows] == labels                 # members, then the base
    door = rows[1]
    assert (door["role"], door["mean"], door["n_distinct"]) == ("member", 2.0, 3)
    assert door["diff_vs_base"] == 0.0 and door["diff_n_pairs"] == 3       # -1, 0, +1
    base = rows[-1]
    assert base["role"] == "base" and base["diff_vs_base"] is None and base["mean"] == 2.0
    assert member_labels(resolved, "member3") == tuple(labels)
    assert member_labels(resolved, "member1") == ()             # skipped: no runs


def test_family_dataclass_is_frozen():
    with pytest.raises(AttributeError):
        Family("x", "m", "t", ("a",), "b", ()).base = "c"
