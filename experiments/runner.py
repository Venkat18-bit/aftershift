"""Experiment runner: Phase 1 (stable building) then Phase 2 (after the change), for ANY agent,
on identical saved scenarios (team plan section 3, "Two-phase runs").

Owner: Shrishail Patil (Member 2) in the team plan; built by Vaenkatakrishnan Srinivasan (Member 3),
who took over the experiment infrastructure.

One run = one agent, one schedule (sim/schedules.py, which names the map), one seed:

    Phase 1     stable building (the schedule's Phase-1 doors), a FIXED number of episodes
                (default 200) for every agent. The levelled-off rule (levelled_off) is applied
                afterwards as a MEASUREMENT (phase1_levelling): the episode at which the agent
                levelled off (its Phase-1 learning cost) and phase1_converged, which flags a run
                that had not levelled off by the end of Phase 1.
                Why fixed, although the team plan says "train until performance levels off": the
                experiment is about count mixing, which depends on how much old experience an
                agent carries into Phase 2. Stopping by the rule gave ADP about 60 and Q-learning
                about 130 Phase-1 episodes in check runs, which would confound the comparison.
                With a fixed length every agent carries the same number of old episodes, and
                phase1_converged checks that each one had levelled off before the change.
    prechange   tau_extra(seed) more stable episodes (0-20, distinct per seed in a seed set):
                the seeded change time. tau = (Phase-1 episodes) + tau_extra = index of the first
                Phase-2 episode. Without it, runs at p = 0 would be identical across seeds.
    Phase 2     the change happens before episode tau; then a fixed number of episodes.
                All measurements are taken here (team plan section 3).

Doors are changed only BETWEEN episodes (GridWorld.set_door), never during one.
The agent is created once and keeps everything it learned across all phases.

Timing. For each step the runner measures the time in agent.act() plus the time in
agent.observe() (time.perf_counter); the simulator's own step() and all logging are outside the
timed part. This counts planning wherever an agent does it (MCTS in act(), ADP in observe()), so
every agent's latency is measured the same way without any agent code.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from experiments.metrics import summarize
from experiments.oracle import oracle_cost
from experiments.registry import make_agent
from logging_utils.run_logger import encode_doors
from sim.grid import GridWorld
from sim.maps.loader import load_map
from sim.schedules import MAX_EXTRA_STABLE, derive_seeds, tau_extra

# Phase 1: a FIXED length for every agent (owner's decision, see the module docstring), with
# the levelled-off rule (levelled_off) kept as a MEASUREMENT. "plateau" mode, which instead stops
# Phase 1 by the rule, is kept for special runs but is not used in the main experiments.
LEVEL_RULE = {"window": 10, "tolerance": 0.05, "max_cv": 0.25}
DEFAULT_PHASE1 = {"mode": "fixed", "episodes": 200, **LEVEL_RULE}
DEFAULT_PHASE2_EPISODES = 100


# ---------- Phase-1 stopping rule ----------

def levelled_off(costs, successes, window=10, tolerance=0.05, max_cv=0.25):
    """Has performance levelled off? (Phase-1 stopping rule.)

    With W = window, after at least 2W episodes:
        (1) all of the last W episodes reached the goal,
        (2) |mean(last W costs) - mean(previous W costs)| <= tolerance * mean(previous W costs), and
        (3) std(last W costs) / mean(last W costs) <= max_cv   (coefficient of variation).

    Why this rule:
      - it never looks at the oracle, so it treats every agent alike and still works with slips,
        where the oracle cost is only a lower bound;
      - it compares window MEANS, so the random spread of costs under slips (or Q-learning's
        noisy episodes) does not keep Phase 1 running forever, while a learner that is still
        improving (mean still falling by more than 5%) keeps going;
      - "all last W reached the goal" stops an agent that is stable only because it always
        times out from being declared levelled off;
      - (3) was added after a check run: Q-learning on map2 met (1) and (2) at episode 22 with
        recent costs 38, 354, 50, 538, 56 -- two equally chaotic windows have similar means. A
        settled agent has CV 0 without slips and a moderate CV with slips; one still exploring
        wildly has CV near 1.
    """
    if window < 1 or tolerance < 0 or max_cv < 0:
        raise ValueError(f"need window >= 1, tolerance >= 0, max_cv >= 0; "
                         f"got {window}, {tolerance}, {max_cv}")
    if len(costs) < 2 * window:
        return False
    if not all(successes[-window:]):
        return False
    recent = np.asarray(costs[-window:], dtype=float)
    last = float(recent.mean())
    prev = float(np.mean(costs[-2 * window:-window]))
    if float(recent.std()) > max_cv * last:
        return False
    return abs(last - prev) <= tolerance * prev


def check_phase1(cfg):
    """Fill defaults and check a Phase-1 config. Both modes carry the rule's window, tolerance and
    max_cv (used for the levelling measurement):
        {"mode": "fixed", "episodes": N, ...rule}          -- the main experiments (default N = 200)
        {"mode": "plateau", "max_episodes": N, ...rule}    -- stop by the rule (special runs)"""
    cfg = dict(DEFAULT_PHASE1 if cfg is None else cfg)
    mode = cfg.get("mode", "fixed")
    rule = {k: cfg.get(k, v) for k, v in LEVEL_RULE.items()}
    if mode == "fixed":
        n = int(cfg.get("episodes", 0))
        if n < 1:
            raise ValueError("fixed phase1 needs episodes >= 1")
        return {"mode": "fixed", "episodes": n, **rule}
    if mode == "plateau":
        n = int(cfg.get("max_episodes", 300))
        if n < 2 * rule["window"]:
            raise ValueError("phase1 max_episodes must be >= 2 * window")
        return {"mode": "plateau", "max_episodes": n, **rule}
    raise ValueError(f"phase1 mode must be 'fixed' or 'plateau', got {mode!r}")


def phase1_levelling(costs, successes, steps, window=10, tolerance=0.05, max_cv=0.25):
    """The levelled-off rule as a MEASUREMENT over a whole Phase-1 curve (looking back).

    Let L(n) = levelled_off(first n episodes). L can switch on and off (an agent may look flat
    for a while, then explore again), so three values are reported:
        first_levelled   -- smallest n with L(n) true (may be only temporary)
        levelled_after   -- smallest n such that L(m) is true for EVERY m from n to the end of
                            Phase 1: the episode count after which the agent stayed levelled off
        converged        -- L(end of Phase 1): False flags a run that had not levelled off
                            before the change
        steps_to_level   -- environment steps in the first levelled_after episodes
                            (the Phase-1 learning cost)
    Values are None when the event never happened.
    """
    n_total = len(costs)
    flags = [levelled_off(costs[:n], successes[:n], window, tolerance, max_cv)
             for n in range(n_total + 1)]
    first = next((n for n, f in enumerate(flags) if f), None)
    after = None
    if flags[-1]:
        after = n_total
        while after - 1 >= 0 and flags[after - 1]:
            after -= 1
    return {
        "first_levelled": first,
        "levelled_after": after,
        "converged": bool(flags[-1]),
        "steps_to_level": None if after is None else int(sum(steps[:after])),
    }


# ---------- results kept in memory (for the metrics, also in timing runs) ----------

@dataclass
class Phase2Episode:
    """What the metrics need about one Phase-2 episode, kept even when detailed logging is off."""
    phase2_episode: int
    doors: dict
    success: bool
    total_cost: float
    oracle_cost: float
    cells: list            # robot cell BEFORE each step
    costs: list            # cost of each step


@dataclass
class RunResult:
    settings: dict
    episodes: list = field(default_factory=list)          # the rows written to episodes.csv
    phase2: list = field(default_factory=list)            # Phase2Episode per Phase-2 episode
    step_times: dict = field(default_factory=dict)        # phase -> np.array of total_step_time
    agent_scalars: dict = field(default_factory=dict)     # "p1" / "pre" / "end" -> scalar log()
    wall_time: dict = field(default_factory=dict)         # phase -> seconds (whole phase loop)
    env_steps: dict = field(default_factory=dict)         # phase -> environment steps
    summary: dict = field(default_factory=dict)           # experiments/metrics.py summarize()


# ---------- one episode ----------

def run_episode(env, agent, logger, episode, phase, phase2_episode, cost):
    """Run one episode to the goal or the step limit. Returns (episode row, cells, step costs,
    step times). Logging happens outside the timed act()/observe() calls."""
    doors = env.door_states()
    best = oracle_cost(env.map_data, doors, cost)
    obs = env.reset()
    agent.reset(obs)
    cells, costs, times = [], [], []
    blocked = {"wall": 0, "door": 0}
    tr = None
    while tr is None or not tr.done:
        t0 = time.perf_counter()
        action = agent.act(obs)
        t1 = time.perf_counter()
        tr = env.step(action)
        t2 = time.perf_counter()
        agent.observe(tr)
        t3 = time.perf_counter()
        step_time = (t1 - t0) + (t3 - t2)

        cells.append(tr.prev_cell)
        costs.append(tr.cost)
        times.append(step_time)
        if tr.blocked is not None:
            blocked[tr.blocked] += 1
        if logger is not None:
            logger.log_step({
                "episode": episode, "phase": phase, "step": len(cells) - 1,
                "row": tr.prev_cell[0], "col": tr.prev_cell[1], "action": tr.action,
                "new_row": tr.new_cell[0], "new_col": tr.new_cell[1],
                "blocked": tr.blocked or "", "slipped": tr.slipped,
                "observation": tr.observation.adjacent_doors, "at_goal": tr.observation.at_goal,
                "cost": tr.cost, "total_step_time": step_time,
            })
        obs = tr.observation

    total = float(sum(costs))
    row = {
        "episode": episode, "phase": phase, "phase2_episode": phase2_episode, "doors": doors,
        "success": bool(obs.at_goal), "total_cost": total, "steps": len(costs),
        "blocked_wall": blocked["wall"], "blocked_door": blocked["door"],
        "oracle_cost": best, "excess_cost": total - best,
        "step_time_sum": float(sum(times)), "step_time_max": float(max(times)),
    }
    return row, cells, costs, times


def _scalars(log):
    """The scalar (non-array) numeric entries of agent.log(), for learning/planning cost."""
    return {k: float(v) for k, v in log.items() if np.ndim(v) == 0}


# ---------- one run ----------

def run_single(schedule, agent_name, agent_params=None, seed=0, *, phase1=None,
               phase2_episodes=DEFAULT_PHASE2_EPISODES, slip_prob=0.0, cost=1.0, penalty=1.0,
               max_steps=None, max_extra=MAX_EXTRA_STABLE, logger=None, registry=None,
               settings_extra=None):
    """Run one agent through Phase 1, the seeded stable episodes and Phase 2 of one schedule.

    schedule        -- a Schedule (sim/schedules.py); its map_name selects the map
    agent_name      -- a name in the registry (experiments/registry.py)
    agent_params    -- the agent's parameters (dict)
    seed            -- run seed; split by derive_seeds into env / agent / tau streams
    phase1          -- Phase-1 config (check_phase1); default: fixed 200 episodes
    phase2_episodes -- fixed Phase-2 length
    slip_prob, cost, penalty, max_steps -- passed to GridWorld
    max_extra       -- tau_extra is drawn from 0..max_extra
    logger          -- a RunLogger, or None to write nothing
    registry        -- agent table (default AGENTS; tests pass their own)
    settings_extra  -- extra fields for settings.json (experiment name, config file, seed set)
    Returns a RunResult (everything the metrics need, also when detailed logging is off).
    """
    phase1 = check_phase1(phase1)
    agent_params = dict(agent_params or {})
    map_data = load_map(schedule.map_name)
    schedule.validate(map_data)
    if phase2_episodes < 1:
        raise ValueError(f"phase2_episodes must be >= 1, got {phase2_episodes}")
    if schedule.horizon is not None and phase2_episodes > schedule.horizon:
        raise ValueError(f"schedule {schedule.name!r} lists changes only up to Phase-2 episode "
                         f"{schedule.horizon}; phase2_episodes={phase2_episodes} is longer")

    seeds = derive_seeds(seed)
    extra = tau_extra(seed, max_extra)
    env = GridWorld(schedule.map_name, cost=cost, penalty=penalty, slip_prob=slip_prob,
                    max_steps=max_steps, seed=seeds["env"])
    agent = make_agent(agent_name, agent_params, seeds["agent"], registry)

    settings = {
        **(settings_extra or {}),
        "map": schedule.map_name,
        "schedule": schedule.to_dict(),
        "seed": seed,
        "derived_seeds": seeds,
        "agent": {"name": agent_name, "class": type(agent).__name__, "params": agent_params},
        "env": {"slip_prob": slip_prob, "cost": cost, "penalty": penalty, "max_steps": env.max_steps},
        "phase1_rule": phase1,
        "phase2_episodes": phase2_episodes,
        "tau_extra": extra,
        "oracle": "experiments/oracle.py (BFS stand-in for agents/astar.py)",
    }
    if logger is not None:
        logger.write_settings({**settings, "status": "running"})   # rewritten at the end

    result = RunResult(settings=settings)
    episode = 0

    def run_phase(phase, n_or_rule):
        """Run episodes of one phase. n_or_rule is an int (fixed count) or the plateau config.
        Returns (episodes run, capped?)."""
        nonlocal episode
        costs, successes, times = [], [], []
        start_ep, steps = episode, 0
        t0 = time.perf_counter()
        capped = False
        while True:
            if isinstance(n_or_rule, int):
                if episode - start_ep >= n_or_rule:
                    break
                k = episode - start_ep if phase == "phase2" else None
            else:
                if levelled_off(costs, successes, n_or_rule["window"], n_or_rule["tolerance"],
                                n_or_rule["max_cv"]):
                    break
                if episode - start_ep >= n_or_rule["max_episodes"]:
                    capped = True
                    break
                k = None
            for d, is_open in schedule.overrides_for(k).items():   # between episodes only
                env.set_door(d, is_open)
            row, cells, step_costs, step_times = run_episode(env, agent, logger, episode, phase, k, cost)
            result.episodes.append(row)
            if logger is not None:
                logger.log_episode(row)
                if logger.detailed:
                    logger.add_episode_snapshot(agent.log())
            if phase == "phase2":
                result.phase2.append(Phase2Episode(k, row["doors"], row["success"], row["total_cost"],
                                                   row["oracle_cost"], cells, step_costs))
            costs.append(row["total_cost"])
            successes.append(row["success"])
            times.extend(step_times)
            steps += row["steps"]
            episode += 1
        result.wall_time[phase] = time.perf_counter() - t0
        result.env_steps[phase] = steps
        result.step_times[phase] = np.array(times, dtype=float)
        return episode - start_ep, capped

    def snapshot(prefix):
        log = agent.log()
        result.agent_scalars[prefix] = _scalars(log)
        if logger is not None:
            logger.add_agent_log(prefix, log)

    if phase1["mode"] == "fixed":
        n1, capped = run_phase("phase1", phase1["episodes"])
    else:
        n1, capped = run_phase("phase1", phase1)
    snapshot("p1")
    p1_rows = result.episodes[:n1]
    levelling = phase1_levelling([e["total_cost"] for e in p1_rows], [e["success"] for e in p1_rows],
                                 [e["steps"] for e in p1_rows], phase1["window"],
                                 phase1["tolerance"], phase1["max_cv"])
    run_phase("prechange", extra)
    snapshot("pre")
    tau = episode                                   # index of the first Phase-2 episode
    run_phase("phase2", phase2_episodes)
    snapshot("end")

    settings.update({
        "phase1_episodes": n1,
        "phase1_capped": capped,                     # plateau mode only: stopped by the cap
        "phase1_first_levelled": levelling["first_levelled"],
        "phase1_levelled_after": levelling["levelled_after"],
        "phase1_converged": levelling["converged"],
        "phase1_steps_to_level": levelling["steps_to_level"],
        "tau": tau,
        "total_episodes": episode,
        "doors_phase1": encode_doors(schedule.door_states(map_data, None)),
        "doors_after_change": encode_doors(schedule.door_states(map_data, 0)),
        "status": "complete",
    })
    result.summary = summarize(result)
    if logger is not None:
        logger.write_settings(settings)
        logger.write_summary(result.summary)
    return result
