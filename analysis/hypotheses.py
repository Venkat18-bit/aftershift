"""Hypotheses H3 and H4 of the team plan (section 5), tested as written, on the logged runs.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

H3 (team plan): "After a blocked route, door-memory ADP needs >= 50% fewer episodes than plain ADP
(whose counts mix old/new building) in >= 8 of 10 seeds."
    Per blocked-route scenario and seed: recovery (b) at theta = 10%, compared with
    analysis.stats.h3_seed_outcome (edge cases in the notes); the scenario passes if >= 8 of the
    10 seeds pass (h3_verdict). The same comparison is reported for recency ADP and Q-learning
    against plain ADP: those are comparisons, not hypotheses of the plan.

H4 (team plan): "Door-memory ADP uses a newly opened shortcut soon after seeing it; plain ADP
rarely does."  Operational definition (confirmed by the owner):
    a run USES IT SOON if the robot enters the opened door's cell within SOON_EPISODES episodes
    after the first Phase-2 episode in which it observes the door open
    (first_used - first_seen <= 5); "plain ADP rarely does" = in <= RARELY_MAX of 10 seeds;
    a run that never observes the door is NEVER SEEN: H4's condition does not arise in it.
    Verdict per new-shortcut scenario:
      door-memory ADP never sees the door in any run -> "untested"
      otherwise holds if door-memory uses it soon in >= H4_DOOR_MEMORY_MIN seeds AND plain ADP
      in <= RARELY_MAX seeds. H4_DOOR_MEMORY_MIN = 8 mirrors H3's "8 of 10"; it is a proposal
      that has not been needed on the data so far (see the notes).
"""

from analysis.stats import H3_SEEDS_NEEDED, count_distinct, h3_seed_outcome, h3_verdict
from analysis.tables import BASE_AGENT, group_runs

H3_METRIC = "recovery_episodes.0.10"
H3_AGENT = "adp_door_memory"
H4_AGENT = "adp_door_memory"
SOON_EPISODES = 5
RARELY_MAX = 2
H4_DOOR_MEMORY_MIN = 8


def _fmt_rec(v):
    return "NR" if v is None else str(int(v))


def h3_edge_case(rec_agent, rec_plain):
    """Which edge-case rule decided this seed (None = ordinary comparison of two numbers)."""
    if rec_agent is None:
        return "agent not recovered"
    if rec_plain is None:
        return "plain not recovered"
    if rec_plain == 0:
        return "plain = 0"
    return None


def h3_rows(runs, agents, scenarios, base=BASE_AGENT):
    """One row per blocked-route scenario and agent other than plain ADP."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        base_runs = {r.seed: r for r in groups.get((scenario, base), [])}
        if not base_runs or next(iter(base_runs.values())).test != "blocked_route":
            continue
        for label in agents:
            if label == base or (scenario, label) not in groups:
                continue
            agent_runs = {r.seed: r for r in groups[(scenario, label)]}
            if set(agent_runs) != set(base_runs):
                raise ValueError(f"{scenario}: seeds of {label} and {base} differ")
            seeds = sorted(agent_runs)
            outcomes, cells, edges = [], [], []
            for s in seeds:
                a = agent_runs[s].summary.get(H3_METRIC)
                p = base_runs[s].summary.get(H3_METRIC)
                ok = h3_seed_outcome(a, p)
                outcomes.append(ok)
                cells.append(f"{s}:{_fmt_rec(a)}/{_fmt_rec(p)}:{'pass' if ok else 'fail'}")
                if h3_edge_case(a, p):
                    edges.append(f"{s}:{h3_edge_case(a, p)}")
            k, n, holds = h3_verdict(outcomes)
            rows.append({
                "hypothesis": "H3", "role": "hypothesis" if label == H3_AGENT else "comparison",
                "scenario": scenario, "map": agent_runs[seeds[0]].map, "agent": label,
                "base": base, "metric": H3_METRIC, "seeds_passing": k, "seeds": n,
                "needed": H3_SEEDS_NEEDED, "holds": holds,
                "n_distinct": count_distinct((agent_runs[s].signature, base_runs[s].signature)
                                             for s in seeds),
                "edge_cases": ";".join(edges),
                "per_seed": ";".join(cells)})
    return rows


def h4_counts(group):
    """Counts over one agent's runs of a new-shortcut scenario."""
    never = seen_unused = soon = late = 0
    gaps = []
    for r in group:
        d = r.opened_door
        if d is None:
            raise ValueError(f"{r.run_dir}: no opened-door record (needs a detailed new-shortcut run)")
        if d["first_seen"] is None:
            never += 1
        elif d["first_used"] is None:
            seen_unused += 1
        else:
            gap = d["first_used"] - d["first_seen"]
            gaps.append(gap)
            if gap <= SOON_EPISODES:
                soon += 1
            else:
                late += 1
    return {"seeds": len(group), "never_seen": never, "seen_not_used": seen_unused,
            "used_soon": soon, "used_late": late,
            "gaps": ";".join(str(g) for g in gaps)}


def h4_verdict(door_memory, plain):
    """(verdict, reason) from the h4_counts of door-memory and plain ADP in one scenario."""
    if door_memory["never_seen"] == door_memory["seeds"]:
        return "untested", "door-memory ADP never observed the opened door in any run"
    dm_ok = door_memory["used_soon"] >= H4_DOOR_MEMORY_MIN
    plain_ok = plain["used_soon"] <= RARELY_MAX
    reason = (f"door-memory used it soon in {door_memory['used_soon']}/{door_memory['seeds']} "
              f"(needs >= {H4_DOOR_MEMORY_MIN}); plain in {plain['used_soon']}/{plain['seeds']} "
              f"(needs <= {RARELY_MAX})")
    if plain["never_seen"] == plain["seeds"]:
        reason += "; plain never observed the door, so its part is untested"
    return ("holds" if dm_ok and plain_ok else "does not hold"), reason


def h4_rows(runs, agents, scenarios, base=BASE_AGENT):
    """One row per new-shortcut scenario and agent, plus the scenario's verdict."""
    groups = group_runs(runs)
    rows = []
    for scenario in scenarios:
        present = [l for l in agents if (scenario, l) in groups]
        if not present or groups[(scenario, present[0])][0].test != "new_shortcut":
            continue
        counts = {l: h4_counts(groups[(scenario, l)]) for l in present}
        verdict, reason = (h4_verdict(counts[H4_AGENT], counts[base])
                           if H4_AGENT in counts and base in counts else ("not run", ""))
        for label in present:
            rows.append({"hypothesis": "H4", "scenario": scenario,
                         "map": groups[(scenario, label)][0].map, "agent": label,
                         "role": ("hypothesis" if label in (H4_AGENT, base) else "comparison"),
                         **counts[label], "soon_episodes": SOON_EPISODES,
                         "scenario_verdict": verdict, "reason": reason})
    return rows


def summary_markdown(h3, h4):
    """hypotheses.md: the verdicts in words, generated from the rows (nothing typed by hand)."""
    lines = ["# Hypotheses H3 and H4 (generated by analysis/make_figures.py)", "",
             "Definitions and edge-case rules: paper/notes/member3_analysis_notes.md.", "",
             "## H3: door-memory ADP needs >= 50% fewer recovery episodes (b, 10%) than plain "
             "ADP after a blocked route, in >= 8 of 10 seeds", "",
             "| Scenario | Agent vs plain ADP | Role | Seeds passing | Holds | Distinct pairs | "
             "Recovery agent/plain (per seed) | Edge cases |",
             "|---|---|---|---|---|---|---|---|"]
    for r in h3:
        recs = sorted({c.split(":")[1] for c in r["per_seed"].split(";")})
        lines.append(f"| {r['scenario']} | {r['agent']} | {r['role']} | {r['seeds_passing']}/"
                     f"{r['seeds']} | {'yes' if r['holds'] else 'no'} | {r['n_distinct']} | "
                     f"{', '.join(recs)} | {r['edge_cases'] or 'none'} |")
    hyp = [r for r in h3 if r["role"] == "hypothesis"]
    passed = [r["map"] for r in hyp if r["holds"]]
    lines += ["", f"**H3 holds on {len(passed)} of {len(hyp)} blocked-route maps"
              + (f" ({', '.join(passed)})." if passed else ".") + "**",
              f"Door-memory seeds decided by an edge-case rule: "
              f"{sum(len(r['edge_cases'].split(';')) for r in hyp if r['edge_cases'])} of "
              f"{sum(r['seeds'] for r in hyp)}.", "",
              "## H4: door-memory ADP uses a newly opened shortcut within "
              f"{SOON_EPISODES} episodes of seeing it; plain ADP rarely does (<= {RARELY_MAX}/10)",
              "",
              "| Scenario | Agent | Seeds | Never seen | Seen, not used | Used soon | Used late | "
              "Scenario verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for r in h4:
        lines.append(f"| {r['scenario']} | {r['agent']} | {r['seeds']} | {r['never_seen']} | "
                     f"{r['seen_not_used']} | {r['used_soon']} | {r['used_late']} | "
                     f"{r['scenario_verdict']} |")
    verdicts = {}
    for r in h4:
        verdicts[r["scenario"]] = (r["scenario_verdict"], r["reason"])
    lines.append("")
    for scenario, (v, reason) in verdicts.items():
        lines.append(f"- {scenario}: **{v}** ({reason})")
    return "\n".join(lines) + "\n"
