"""Hypotheses H1, H3 and H4 of the team plan (section 5), tested as written, on the logged runs.

Owner: Vaenkatakrishnan Srinivasan (Member 3). H1 is Member 1's hypothesis (Jimil Patel); its
analysis is written here by the analysis owner, with the agents and parameters of Member 1's
core_eval entries, and is for Jimil to confirm.

H1 (team plan): "After a change, LSS-LRTA* returns within 10% of oracle cost in fewer trips than
LRTA*; larger search spaces need fewer trips but more time per decision; grid-distance start beats
zero."  In all 6 scenarios ("after a change"); "trips to return within 10%" = recovery (b) at
theta = 10% (H1_METRIC, the same measure as H3). Three parts:
    H1a  each LSS-LRTA* size vs LRTA* with the same grid-distance start (lrta_manhattan; k = 1 is
         LRTA*, paper/notes/member1_notes.md). Per seed (h1_seed_outcome): pass if LSS-LRTA*
         needs strictly fewer episodes; LSS recovered and LRTA* not -> pass; LSS not recovered ->
         fail; neither recovered -> "neither": the condition does not arise in that seed.
         Verdict (h1_verdict): holds if >= 8 of the 10 seeds pass; "untested" if no seed has
         the condition; otherwise does not hold.
    H1b  the effect of k = 1 (lrta_manhattan), 10, 30, 100, per scenario:
           trips -- the recovery (b) means over recovered seeds must not increase with k (more
                    not-recovered seeds counts as more trips; equal means do not break it);
           time  -- the POOLED MEAN seconds per decision from the --timing runs
                    (analysis.timing.latency_rows) must increase with k (median and p95 reported
                    next to it). Each break of the order is named.
    H1c  grid-distance start (lrta_manhattan) vs zero start (lrta_zero), the same seed rule as
         H1a. Phase-1 learning cost of both is reported as context, not part of the verdict.
The two H1 rules (>= 8 of 10 seeds, as for H3/H4, since H1 states no threshold; pooled mean for
"time per decision") were fixed on 2026-12-09 AFTER a first look at the logged data, as the H3
edge-case rules were (paper/notes/member3_analysis_notes.md, section "Hypothesis H1").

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
      in <= RARELY_MAX seeds. H4_DOOR_MEMORY_MIN = 8, the same as H3's "8 of 10" (confirmed by
      the owner).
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


# ---------- H1 (Member 1: LRTA*, LSS-LRTA*) ----------

H1_METRIC = "recovery_episodes.0.10"
H1_LRTA = "lrta_manhattan"        # LRTA*, grid-distance start (= LSS-LRTA* with k = 1)
H1_ZERO = "lrta_zero"             # LRTA*, zero start
H1_SEEDS_NEEDED = H3_SEEDS_NEEDED  # 8 of 10, as for H3 and H4 (H1 states no threshold)


def h1_seed_outcome(agent, base):
    """One seed: 'pass' if `agent` needs strictly fewer recovery episodes than `base`, 'fail'
    otherwise, 'neither' if neither recovered (None = not recovered within Phase 2)."""
    if agent is None and base is None:
        return "neither"
    if agent is None:
        return "fail"
    if base is None:
        return "pass"
    return "pass" if agent < base else "fail"


def h1_verdict(outcomes):
    """(passes, seeds with the condition, verdict) over the per-seed outcomes."""
    passes = outcomes.count("pass")
    arise = len(outcomes) - outcomes.count("neither")
    if arise == 0:
        return passes, arise, "untested"
    return passes, arise, "holds" if passes >= H1_SEEDS_NEEDED else "does not hold"


def lss_sizes(config):
    """[(k, label)] of the LSS-LRTA* entries, by search-space size k ('lookahead')."""
    return sorted((int(a["params"]["lookahead"]), a.get("label", a["agent"]))
                  for a in config["agents"] if a["agent"] == "lss_lrta")


def _mean(values):
    return sum(values) / len(values) if values else None


def _compare_row(part, scenario, agent_runs, base_runs, agent, base):
    seeds = sorted(agent_runs)
    outcomes, cells = [], []
    counts = {"fewer": 0, "equal": 0, "more": 0}
    for s in seeds:
        a = agent_runs[s].summary.get(H1_METRIC)
        b = base_runs[s].summary.get(H1_METRIC)
        o = h1_seed_outcome(a, b)
        outcomes.append(o)
        cells.append(f"{s}:{_fmt_rec(a)}/{_fmt_rec(b)}:{o}")
        if a is not None and b is not None:
            counts["fewer" if a < b else "equal" if a == b else "more"] += 1
    passes, arise, verdict = h1_verdict(outcomes)
    r0 = agent_runs[seeds[0]]
    return {
        "hypothesis": "H1", "part": part, "scenario": scenario, "map": r0.map, "test": r0.test,
        "agent": agent, "base": base, "metric": H1_METRIC, "seeds_passing": passes,
        "seeds": len(seeds), "seeds_condition": arise, "needed": H1_SEEDS_NEEDED,
        "verdict": verdict, "n_fewer": counts["fewer"], "n_equal": counts["equal"],
        "n_more": counts["more"],
        "n_not_recovered_agent": sum(agent_runs[s].summary.get(H1_METRIC) is None for s in seeds),
        "n_not_recovered_base": sum(base_runs[s].summary.get(H1_METRIC) is None for s in seeds),
        "phase1_cost_agent": _mean([agent_runs[s].summary.get("phase1.total_cost") for s in seeds]),
        "phase1_cost_base": _mean([base_runs[s].summary.get("phase1.total_cost") for s in seeds]),
        "n_distinct": count_distinct((agent_runs[s].signature, base_runs[s].signature)
                                     for s in seeds),
        "per_seed": ";".join(cells)}


def h1_rows(runs, config, scenarios):
    """hypotheses_h1.csv: H1a (each LSS-LRTA* size vs LRTA*) and H1c (grid vs zero start), one
    row per scenario and comparison. Scenarios without the agents are skipped."""
    groups = group_runs(runs)
    pairs = [("H1a", label, H1_LRTA) for _, label in lss_sizes(config)]
    pairs.append(("H1c", H1_LRTA, H1_ZERO))
    rows = []
    for scenario in scenarios:
        for part, agent, base in pairs:
            if (scenario, agent) not in groups or (scenario, base) not in groups:
                continue
            a = {r.seed: r for r in groups[(scenario, agent)]}
            b = {r.seed: r for r in groups[(scenario, base)]}
            if set(a) != set(b):
                raise ValueError(f"{scenario}: seeds of {agent} and {base} differ")
            rows.append(_compare_row(part, scenario, a, b, agent, base))
    return rows


def order_breaks(ks, values, better):
    """Consecutive k where `better(next, previous)` is False: ['k = 100 vs k = 30', ...]."""
    return [f"k = {k2} vs k = {k1}" for k1, k2, v1, v2 in zip(ks, ks[1:], values, values[1:])
            if not better(v2, v1)]


def h1_k_rows(runs, config, scenarios, latency=None):
    """hypotheses_h1_k.csv (H1b): per scenario, k = 1 (LRTA*), then every LSS-LRTA* size.
    trips: (n_not_recovered, mean over recovered seeds) must not increase with k;
    time: pooled mean seconds per decision (latency rows from the --timing runs) must increase.
    latency: rows of analysis.timing.latency_rows, or None (time part 'no timing runs')."""
    groups = group_runs(runs)
    ladder = [(1, H1_LRTA)] + lss_sizes(config)
    lat = {(r["scenario"], r["agent"]): r for r in (latency or [])}
    rows = []
    for scenario in scenarios:
        present = [(k, label) for k, label in ladder if (scenario, label) in groups]
        if len(present) < 2:
            continue
        ks = [k for k, _ in present]
        trips = []
        for _, label in present:
            vals = [r.summary.get(H1_METRIC) for r in groups[(scenario, label)]]
            rec = [v for v in vals if v is not None]
            trips.append((len(vals) - len(rec), _mean(rec)))
        if all(m is None for _, m in trips):
            trips_verdict, trips_breaks = "untested", "no seed recovered at any k"
        else:
            # Fewer or equal trips: fewer not-recovered seeds, or as many and a mean <= before.
            def not_more(new, old):
                return new[0] < old[0] or (new[0] == old[0] and (new[1] or 0) <= (old[1] or 0))
            breaks = order_breaks(ks, trips, not_more)
            trips_verdict = "holds" if not breaks else "does not hold"
            trips_breaks = "; ".join(breaks)
        times = [lat.get((scenario, label)) for _, label in present]
        if latency is None or any(t is None for t in times):
            time_verdict, time_breaks = "no timing runs", ""
            means = medians = p95s = [None] * len(present)
        else:
            means = [t["mean"] for t in times]
            medians = [t["median_of_run_medians"] for t in times]
            p95s = [t["median_of_run_p95"] for t in times]
            breaks = order_breaks(ks, means, lambda new, old: new > old)
            time_verdict = "holds" if not breaks else "does not hold"
            time_breaks = "; ".join(breaks)
        r0 = groups[(scenario, present[0][1])][0]
        rows.append({
            "hypothesis": "H1", "part": "H1b", "scenario": scenario, "map": r0.map,
            "test": r0.test, "k": ";".join(str(k) for k in ks),
            "agents": ";".join(label for _, label in present),
            "trips_mean_recovered": ";".join("" if m is None else f"{m:.3g}" for _, m in trips),
            "trips_not_recovered": ";".join(str(n) for n, _ in trips),
            "trips_verdict": trips_verdict, "trips_breaks": trips_breaks,
            "time_mean_us": ";".join("" if v is None else f"{v * 1e6:.3g}" for v in means),
            "time_median_us": ";".join("" if v is None else f"{v * 1e6:.3g}" for v in medians),
            "time_p95_us": ";".join("" if v is None else f"{v * 1e6:.3g}" for v in p95s),
            "time_verdict": time_verdict, "time_breaks": time_breaks})
    return rows


def h1_markdown(h1, h1k):
    """The H1 section of hypotheses.md, generated from the rows."""
    lines = ["## H1: LSS-LRTA* recovers (b, 10%) in fewer trips than LRTA*; larger k needs fewer "
             "trips but more time per decision; grid-distance start beats zero", "",
             f"Rules (fixed after a first look at the data, see the notes): a comparison holds on "
             f"a scenario if the first agent needs strictly fewer episodes in >= "
             f"{H1_SEEDS_NEEDED} of 10 seeds; time per decision = pooled mean of the timing runs.",
             "", "| Part | Scenario | Agent vs base | Seeds passing | Neither recovered | "
             "Fewer / equal / more | Verdict |", "|---|---|---|---|---|---|---|"]
    for r in h1:
        lines.append(f"| {r['part']} | {r['scenario']} | {r['agent']} vs {r['base']} | "
                     f"{r['seeds_passing']}/{r['seeds']} | {r['seeds'] - r['seeds_condition']} | "
                     f"{r['n_fewer']} / {r['n_equal']} / {r['n_more']} | {r['verdict']} |")
    lines += ["", "| Scenario | k | Trips: mean (not recovered) | Trips | Mean µs per decision "
              "| Time |", "|---|---|---|---|---|---|"]
    for r in h1k:
        trips = ", ".join(f"{m or '–'} ({n})" for m, n in zip(r["trips_mean_recovered"].split(";"),
                                                             r["trips_not_recovered"].split(";")))
        lines.append(f"| {r['scenario']} | {r['k'].replace(';', ', ')} | {trips} | "
                     f"{r['trips_verdict']}{': ' + r['trips_breaks'] if r['trips_breaks'] else ''}"
                     f" | {r['time_mean_us'].replace(';', ', ')} | {r['time_verdict']}"
                     f"{': ' + r['time_breaks'] if r['time_breaks'] else ''} |")
    lines.append("")
    for part, text in (("H1a", "LSS-LRTA* (each k) needs fewer trips than LRTA*"),
                       ("H1c", "the grid-distance start needs fewer trips than the zero start")):
        rows = [r for r in h1 if r["part"] == part]
        if not rows:
            continue
        def name(r):
            return f"{r['scenario']} ({r['agent']})" if part == "H1a" else r["scenario"]
        tested = [r for r in rows if r["verdict"] != "untested"]
        held = [name(r) for r in tested if r["verdict"] == "holds"]
        failed = [name(r) for r in tested if r["verdict"] != "holds"]
        untested = len(rows) - len(tested)
        lines.append(f"**{part}: {text}: holds in {len(held)} of {len(tested)} testable "
                     "comparisons.**"
                     + (f" Does not hold: {', '.join(failed)}." if failed else "")
                     + (f" Untested in {untested} (neither agent recovered in any seed)."
                        if untested else ""))
    if h1k:
        trips_ok = sum(r["trips_verdict"] == "holds" for r in h1k)
        trips_tested = sum(r["trips_verdict"] != "untested" for r in h1k)
        time_ok = sum(r["time_verdict"] == "holds" for r in h1k)
        time_tested = sum(r["time_verdict"] in ("holds", "does not hold") for r in h1k)
        lines.append(f"**H1b: fewer trips with larger k in {trips_ok} of {trips_tested} scenarios "
                     f"with recoveries; more time per decision with larger k in {time_ok} of "
                     f"{time_tested} scenarios.**")
    return lines


def summary_markdown(h3, h4, h1=(), h1k=()):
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
    if h1 or h1k:
        lines[0] = "# Hypotheses H1, H3 and H4 (generated by analysis/make_figures.py)"
        lines += [""] + h1_markdown(list(h1), list(h1k))
    return "\n".join(lines) + "\n"
