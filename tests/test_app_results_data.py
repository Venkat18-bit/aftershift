"""Tests for app/results_data.py: the Overview cards, read from the analysis CSVs."""

import csv
from pathlib import Path

import pytest

from app.results_data import (card_h3, card_phase1_ratio, card_plain_timeouts,
                              card_recovery_vs_base, family, key_numbers, number, read_rows)

REAL = Path(__file__).resolve().parents[1] / "results" / "core_eval" / "analysis"


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def analysis(tmp_path):
    """Small analysis folder: member 3 = plain, door vs base q."""
    write(tmp_path / "families.csv", [
        {"family": "member1", "agents": "", "base": "", "status": "skipped"},
        {"family": "member3", "agents": "plain;door", "base": "q", "status": "ok"}])
    paired = [{"family": "member3", "test": t, "metric": "recovery_episodes.0.10", "agent": a,
               "mean_diff": d, "n_distinct": n}
              for t, a, d, n in [("blocked_route", "plain", "-14", "4"),
                                 ("blocked_route", "door", "-3", "2"),
                                 ("new_shortcut", "door", "", "0")]]   # no recovery: skipped
    write(tmp_path / "table_paired_vs_family_base.csv", paired)
    write(tmp_path / "hypotheses_h3.csv", [
        {"role": "hypothesis", "map": "map2_offices", "holds": "True"},
        {"role": "hypothesis", "map": "map1_corridors", "holds": "False"},
        {"role": "comparison", "map": "map1_corridors", "holds": "True"}])    # not counted
    write(tmp_path / "table_stats.csv", [
        {"agent": "adp_plain", "test": "blocked_route", "metric": "first_phase2_episode.success",
         "n_used": "10", "mean": m} for m in ("0", "0.2")])
    write(tmp_path / "fig5_tradeoff.csv", [
        {"agent": a, "scope": s, "phase1_steps_to_level_mean": v}
        for a, s, v in [("q", "all", "3000"), ("plain", "all", "1000"), ("door", "all", "1500"),
                        ("q", "map1", "1")]])
    return tmp_path


def test_helpers(analysis, tmp_path):
    assert read_rows(tmp_path / "missing.csv") == []
    assert number("") is None and number("2.5") == 2.5
    assert family(analysis) == (["plain", "door"], "q")
    assert family(analysis, "member1") is None                     # skipped family


def test_cards_from_hand_made_csvs(analysis):
    rec = card_recovery_vs_base(analysis)
    assert rec["value"] == "3–14" and rec["label"].startswith("fewer episodes")
    assert "2 map × agent comparisons" in rec["detail"] and "2–4 distinct" in rec["detail"]
    h3 = card_h3(analysis)
    assert h3["value"] == "1 of 2" and "Map 2 (offices)" in h3["detail"]
    assert card_plain_timeouts(analysis)["value"] == "18 / 20"     # 10 x 1 + 10 x 0.8
    assert card_phase1_ratio(analysis)["value"] == "2.0–3.0×"      # 3000/1500, 3000/1000


def test_recovery_card_does_not_say_fewer_when_some_agent_is_slower(analysis):
    path = analysis / "table_paired_vs_family_base.csv"
    rows = read_rows(path)
    rows[1]["mean_diff"] = "2"                                     # door slower than q
    write(path, rows)
    card = card_recovery_vs_base(analysis)
    assert card["value"] == "-14–+2" and "fewer" not in card["label"]


def test_missing_sources_leave_cards_out(tmp_path):
    cards, missing = key_numbers(tmp_path)
    assert cards == [] and len(missing) == 4


@pytest.mark.skipif(not (REAL / "families.csv").exists(), reason="core_eval analysis missing")
def test_real_cards_match_the_notes():
    cards, missing = key_numbers(REAL)
    assert missing == []
    assert [c["value"] for c in cards] == ["13–27", "1 of 3", "30 / 30", "2.9–4.4×"]
