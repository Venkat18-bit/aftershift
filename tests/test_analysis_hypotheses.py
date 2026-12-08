"""Tests for analysis/hypotheses.py: H3 and H4 verdicts on hand-made run records."""

from pathlib import Path

import numpy as np
import pytest

from analysis.hypotheses import (h3_edge_case, h3_rows, h4_counts, h4_rows, h4_verdict,
                                 summary_markdown)
from analysis.load import RunRecord

AGENTS = ["adp_plain", "adp_door_memory", "qlearning_plain"]


def rec(label, seed, test, rec10=None, seen=None, used=None):
    scenario = f"map2_offices_{test}"
    door = ({"door": "B", "cell": (7, 10), "first_seen": seen, "first_used": used}
            if test == "new_shortcut" else None)
    return RunRecord(label=label, agent=label, map="map2_offices", test=test, scenario=scenario,
                     seed=seed, tau=200 + seed, run_dir=Path("x"),
                     summary={"recovery_episodes.0.10": rec10}, rel_excess=0.0,
                     window_costs=np.zeros(1), window_oracle=np.zeros(1),
                     signature=f"{label}-{seed}", detailed=True, opened_door=door)


def blocked(plain, door, q=None):
    runs = [rec("adp_plain", s, "blocked_route", v) for s, v in enumerate(plain)]
    runs += [rec("adp_door_memory", s, "blocked_route", v) for s, v in enumerate(door)]
    runs += [rec("qlearning_plain", s, "blocked_route", v) for s, v in enumerate(q or plain)]
    return h3_rows(runs, AGENTS, ["map2_offices_blocked_route"])


def test_h3_holds_with_eight_of_ten():
    # plain 5 everywhere; door-memory 2 (pass) in 8 seeds, 3 (fail: 3 > 2.5) in 2
    door_row, q_row = blocked([5] * 10, [2] * 8 + [3] * 2)
    assert door_row["role"] == "hypothesis" and q_row["role"] == "comparison"
    assert (door_row["seeds_passing"], door_row["holds"]) == (8, True)
    assert door_row["per_seed"].split(";")[0] == "0:2/5:pass"
    assert door_row["per_seed"].split(";")[9] == "9:3/5:fail"
    assert door_row["edge_cases"] == ""


def test_h3_edge_cases_recorded_and_seven_of_ten_fails():
    door_row, _ = blocked([5] * 9 + [None], [2] * 7 + [3, None, 4])
    # seeds 0-6 pass; 7 fails (3 > 2.5); 8 fails (agent NR); 9 passes (plain NR, agent 4)
    assert (door_row["seeds_passing"], door_row["holds"]) == (8, True)
    assert door_row["edge_cases"] == "8:agent not recovered;9:plain not recovered"
    door_row, _ = blocked([5] * 10, [2] * 7 + [3] * 3)
    assert (door_row["seeds_passing"], door_row["holds"]) == (7, False)


def test_h3_edge_case_names():
    assert h3_edge_case(2, 5) is None
    assert h3_edge_case(None, 5) == "agent not recovered"
    assert h3_edge_case(3, None) == "plain not recovered"
    assert h3_edge_case(0, 0) == "plain = 0"


def test_h3_skips_new_shortcut_scenarios():
    runs = [rec(l, 0, "new_shortcut") for l in AGENTS]
    assert h3_rows(runs, AGENTS, ["map2_offices_new_shortcut"]) == []


def shortcut(label, specs):
    return [rec(label, s, "new_shortcut", seen=a, used=b) for s, (a, b) in enumerate(specs)]


def test_h4_counts_soon_late_never():
    # gaps: 0 (soon), 5 (soon, the limit), 6 (late); one seen not used; one never seen
    c = h4_counts(shortcut("adp_door_memory",
                           [(3, 3), (1, 6), (0, 6), (2, None), (None, None)]))
    assert c == {"seeds": 5, "never_seen": 1, "seen_not_used": 1, "used_soon": 2,
                 "used_late": 1, "gaps": "0;5;6"}


def test_h4_untested_when_door_memory_never_sees_it():
    never = h4_counts(shortcut("x", [(None, None)] * 10))
    verdict, reason = h4_verdict(never, never)
    assert verdict == "untested" and "never observed" in reason


def test_h4_holds_and_fails():
    dm = h4_counts(shortcut("x", [(1, 2)] * 8 + [(None, None)] * 2))      # soon in 8
    plain_rare = h4_counts(shortcut("x", [(1, 2)] * 2 + [(1, None)] * 8))  # soon in 2
    plain_often = h4_counts(shortcut("x", [(1, 2)] * 3 + [(1, None)] * 7))
    assert h4_verdict(dm, plain_rare)[0] == "holds"
    assert h4_verdict(dm, plain_often)[0] == "does not hold"
    dm7 = h4_counts(shortcut("x", [(1, 2)] * 7 + [(None, None)] * 3))
    assert h4_verdict(dm7, plain_rare)[0] == "does not hold"


def test_h4_rows_and_markdown():
    runs = (shortcut("adp_plain", [(None, None)] * 10)
            + shortcut("adp_door_memory", [(None, None)] * 10)
            + shortcut("qlearning_plain", [(None, None)] * 10))
    rows = h4_rows(runs, AGENTS, ["map2_offices_new_shortcut"])
    assert [r["agent"] for r in rows] == AGENTS
    assert {r["scenario_verdict"] for r in rows} == {"untested"}
    assert rows[2]["role"] == "comparison"
    h3 = blocked([5] * 10, [2] * 10)
    md = summary_markdown(h3, rows)
    assert "H3 holds on 1 of 1 blocked-route maps (map2_offices).**" in md
    assert "map2_offices_new_shortcut: **untested**" in md


def test_h4_requires_door_record():
    runs = [rec("adp_plain", 0, "new_shortcut")]
    runs[0].opened_door = None
    with pytest.raises(ValueError):
        h4_counts(runs)
