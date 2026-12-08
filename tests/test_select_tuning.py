"""Tests for analysis/select_tuning.py: the tuning rule fixed in the notes before any run.

The fake experiment has 2 schedules x 2 dev seeds = 4 runs per tuned value. Each fake run is one
summary.csv row with only the columns the script reads."""

import csv
import json

import pytest

from analysis.select_tuning import (format_results, load_experiment, main, relative_excess,
                                    run_selection, select, summarise_value)

SEEDS = [103, 107]
# Two scenarios with very different oracle costs after the change (the reason for relative excess).
SCHEDS = {"big": ("map2_offices_blocked_route", "blocked_route", 36),
          "small": ("map2_offices_new_shortcut", "new_shortcut", 6)}
EPISODES = 100

ADP = [{"name": "ADP plain", "agent": "adp_plain", "vary": "n_e", "values": [1, 3, 5],
        "fixed": {}}]


def row(label, agent, sched, seed, excess_total, converged=True, status="ok", p1_cost=1000.0,
        first_excess=4.0):
    name, test, oracle = SCHEDS[sched]
    return {"agent_label": label, "agent": agent, "schedule": name, "seed": seed, "status": status,
            "test": test, "run_dir": f"{name}/{label}/seed_{seed}",
            "phase1.converged": converged, "phase1.total_cost": p1_cost,
            "phase2.excess_cost_total": excess_total, "phase2.episodes": EPISODES,
            "first_phase2_episode.cost": oracle + first_excess,
            "first_phase2_episode.excess_cost": first_excess}


def write_experiment(tmp_path, agents, rows, seeds=SEEDS, seed_set=None):
    """config.json + summary.csv in tmp_path/exp, like the runner writes them."""
    exp = tmp_path / "exp"
    exp.mkdir()
    cfg = {"name": "exp", "schedules": [s[0] for s in SCHEDS.values()], "agents": agents}
    if seed_set:
        cfg["seed_set"] = seed_set
    else:
        cfg["seeds"] = seeds
    (exp / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (exp / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return exp


def adp_agents(values=(1, 3, 5)):
    return [{"label": f"adp_plain_ne{v}", "agent": "adp_plain", "params": {"n_e": v}}
            for v in values]


def adp_rows(excess_by_value, **kw):
    """excess_by_value: {n_e: (excess on 'big', excess on 'small')}, same for both seeds."""
    rows = []
    for v, (big, small) in excess_by_value.items():
        for seed in SEEDS:
            rows.append(row(f"adp_plain_ne{v}", "adp_plain", "big", seed, big, **kw))
            rows.append(row(f"adp_plain_ne{v}", "adp_plain", "small", seed, small, **kw))
    return rows


def choose(tmp_path, agents, rows, selections=ADP):
    config, runs = load_experiment(write_experiment(tmp_path, agents, rows))
    return run_selection(config, runs, selections)


# ---------- one run ----------

def test_relative_excess_derives_oracle_from_first_episode():
    # first Phase-2 episode cost 40 with excess 4 -> oracle 36; 360 / (36 x 100) = 0.1
    r = row("x", "adp_plain", "big", 103, 360.0)
    r = {k: str(v) for k, v in r.items()}             # as read back from the CSV
    assert relative_excess(r) == pytest.approx(0.1)


def test_relative_excess_refuses_multi_change_tests():
    r = {k: str(v) for k, v in row("x", "adp_plain", "big", 103, 10.0).items()}
    r["test"] = "repeated"
    with pytest.raises(ValueError, match="more than one door change"):
        relative_excess(r)


# ---------- the rule ----------

def test_lowest_relative_excess_wins_even_when_raw_excess_disagrees(tmp_path):
    # n_e=1: rel (0.1 + 0) / 2 = 0.05, raw mean 180.  n_e=3: rel (0 + 0.2) / 2 = 0.1, raw mean 60.
    # Raw excess would pick 3 (map 2's big oracle dominates); relative excess picks 1.
    res = choose(tmp_path, adp_agents(), adp_rows({1: (360, 0), 3: (0, 120), 5: (720, 120)}))[0]
    table = dict(res["table"])
    assert table[1]["raw_mean"] > table[3]["raw_mean"]
    assert table[1]["rel_mean"] == pytest.approx(0.05)
    assert table[3]["rel_mean"] == pytest.approx(0.1)
    assert res["chosen"] == 1


def test_tie_goes_to_smaller_value(tmp_path):
    # All three have mean rel 0.05: n_e=1 (0.1 + 0) / 2, n_e=3 and 5 (0 + 0.1) / 2 -> smallest wins,
    # although n_e=1's raw excess is six times larger.
    res = choose(tmp_path, adp_agents(), adp_rows({1: (360, 0), 3: (0, 60), 5: (0, 60)}))[0]
    assert res["chosen"] == 1


def test_tie_between_larger_values_keeps_the_smaller_of_them(tmp_path):
    res = choose(tmp_path, adp_agents(), adp_rows({1: (720, 60), 3: (0, 60), 5: (0, 60)}))[0]
    assert res["chosen"] == 3


def test_select_tolerance():
    rows = [(1, {"rejected": [], "rel_mean": 0.2}),
            (3, {"rejected": [], "rel_mean": 0.2 - 1e-12}),   # equal within 1e-9: keep 1
            (5, {"rejected": [], "rel_mean": 0.3})]
    assert select(rows) == 1


def test_non_converged_run_rejects_its_value(tmp_path):
    rows = adp_rows({3: (360, 60), 5: (720, 120)})
    good_1 = adp_rows({1: (0, 0)})
    good_1[0]["phase1.converged"] = False             # one of n_e=1's four runs did not level off
    res = choose(tmp_path, adp_agents(), good_1 + rows)[0]
    table = dict(res["table"])
    assert table[1]["rejected"] == ["1 not converged"]
    assert table[1]["converged"] == 3
    assert res["chosen"] == 3                          # best of the values left


def test_missing_or_failed_run_rejects_its_value(tmp_path):
    rows = adp_rows({1: (0, 0), 3: (360, 60), 5: (720, 120)})
    rows = [r for r in rows if not (r["agent_label"] == "adp_plain_ne1" and r["seed"] == 107
                                    and r["schedule"] == SCHEDS["big"][0])]
    failed = {"agent_label": "adp_plain_ne3", "agent": "adp_plain", "seed": 103, "status": "error",
              "schedule": SCHEDS["big"][0]}
    rows = [r for r in rows if not (r["agent_label"] == "adp_plain_ne3" and r["seed"] == 103
                                    and r["schedule"] == SCHEDS["big"][0])] + [failed]
    res = choose(tmp_path, adp_agents(), rows)[0]
    table = dict(res["table"])
    assert table[1]["rejected"] == ["1 missing"]
    assert table[3]["rejected"] == ["1 failed"]
    assert res["chosen"] == 5


def test_all_rejected_chooses_nothing(tmp_path):
    res = choose(tmp_path, adp_agents(), adp_rows({1: (0, 0), 3: (0, 0), 5: (0, 0)},
                                                  converged=False))[0]
    assert res["chosen"] is None
    assert "Chosen: none" in format_results([res], 4)


# ---------- development seeds only ----------

def test_eval_seed_in_summary_is_refused(tmp_path):
    rows = adp_rows({1: (0, 0), 3: (0, 0), 5: (0, 0)})
    rows[0]["seed"] = 3                                # an evaluation seed
    with pytest.raises(ValueError, match="not development seeds"):
        load_experiment(write_experiment(tmp_path, adp_agents(), rows))


def test_eval_seed_set_in_config_is_refused(tmp_path):
    exp = write_experiment(tmp_path, adp_agents(), adp_rows({1: (0, 0)}), seed_set="eval")
    with pytest.raises(ValueError, match="dev seeds only"):
        load_experiment(exp)


# ---------- recency: two stages ----------

RECENCY = [
    {"name": "ADP recency, N_e", "agent": "adp_recency", "vary": "n_e", "values": [1, 3],
     "fixed": {"decay": 0.95}},
    {"name": "ADP recency, decay", "agent": "adp_recency", "vary": "decay", "values": [0.95, 0.99],
     "fixed": {}, "fixed_from": {"n_e": "ADP recency, N_e"}},
]


def recency(n_e, decay, big, small):
    label = f"adp_recency_{decay}_ne{n_e}"
    agent = {"label": label, "agent": "adp_recency", "params": {"n_e": n_e, "decay": decay}}
    rows = [row(label, "adp_recency", s, seed, ex)
            for seed in SEEDS for s, ex in (("big", big), ("small", small))]
    return agent, rows


def test_recency_stage_two_skipped_until_run_then_uses_chosen_n_e(tmp_path):
    a1, r1 = recency(1, 0.95, 360, 60)     # rel 0.1
    a3, r3 = recency(3, 0.95, 0, 60)       # rel 0.05 -> N_e = 3
    stage1 = choose(tmp_path, [a1, a3], r1 + r3, RECENCY)
    assert stage1[0]["chosen"] == 3
    assert stage1[1]["chosen"] is None and "not run yet" in stage1[1]["skipped"]

    a99, r99 = recency(3, 0.99, 0, 0)      # rel 0 at the chosen N_e
    a99_other, r99_other = recency(1, 0.99, 0, 0)   # not at the chosen N_e: must be ignored
    (tmp_path / "s2").mkdir()
    stage2 = choose(tmp_path / "s2", [a1, a3, a99, a99_other], r1 + r3 + r99 + r99_other, RECENCY)
    assert stage2[1]["fixed"] == {"n_e": 3}
    assert all(row["runs"] == 4 for _, row in stage2[1]["table"])
    assert stage2[1]["chosen"] == 0.99


# ---------- command line ----------

def test_main_prints_markdown_table(tmp_path, capsys):
    write_experiment(tmp_path, adp_agents(), adp_rows({1: (360, 0), 3: (0, 120), 5: (720, 120)}))
    main(["--experiment", "exp", "--results", str(tmp_path)])
    out = capsys.readouterr().out
    assert "development seeds only" in out
    assert "| 1 | 4/4 | 4/4 | 0.0500 |" in out
    assert "Chosen: n_e = 1" in out
    assert "### Q-learning plain" in out and "not run yet" in out    # groups with no runs are skipped
