"""Disruption schedules: which doors change, and when; saved as JSON; seeds kept separate for
development (tuning) and evaluation (reported results).

Owner: Shrishail Patil (Member 2) in the team plan; built by Vaenkatakrishnan Srinivasan (Member 3),
who took over the experiment infrastructure so experiments can start. Changes need team agreement.
Design: docs/AfterShift_Team_Context.md, sections 3 and 5.

A schedule says WHAT changes and WHEN, never how long Phase 1 lasts:

    initial_doors -- door overrides for Phase 1 (on top of the map file's initially_open values).
                     Usually empty. Used for map1's shortcut test: map1 has no door that starts
                     closed, so the schedule closes A for Phase 1 and opens it at the change.
    changes       -- a list of DoorChange(phase2_episode, doors). phase2_episode counts episodes
                     FROM THE CHANGE: 0 is the first Phase-2 episode. So one schedule file works
                     whatever length Phase 1 and the seeded extra stable episodes turn out to be;
                     the runner decides the absolute change episode tau.

The three tests (team plan section 5):
    blocked_route -- close a door on the preferred route at phase2_episode 0
    new_shortcut  -- open a door that was closed during Phase 1, at phase2_episode 0
    repeated      -- toggle one door every `period` episodes (10, 25 or 50): close, open, close...

Seeds. EVAL_SEEDS give the reported results; DEV_SEEDS are for tuning only, so tuning never
sees the evaluation scenarios. One run seed is split by numpy's SeedSequence into three
independent streams (derive_seeds): the simulator (slips), the agent (e.g. MCTS rollouts), and
tau (used for seeds outside the two sets). They are independent, so switching slips on does not
change tau, and vice versa. Within EVAL_SEEDS and within DEV_SEEDS, tau_extra values are all
distinct (a seeded permutation; see tau_extra).

Why tau comes from the seed: without slips the simulator, ADP and Q-learning are deterministic,
so all 10 seeds would give identical runs. A seeded number of extra stable episodes (0-20) before
the change gives each seed a different amount of old experience to carry into Phase 2 -- exactly
the "count mixing" the experiments measure -- and matches the team plan's "unknown change time tau".

Command line (writes the standard schedules to experiments/configs/schedules/):
    python -m sim.schedules --write-defaults
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sim.maps.loader import load_map, shortest_route_cost

TESTS = ("blocked_route", "new_shortcut", "repeated")

EVAL_SEEDS = tuple(range(0, 10))      # reported results (10 seeds, team plan section 5)
DEV_SEEDS = tuple(range(100, 110))    # tuning only; never overlaps EVAL_SEEDS
SEED_SETS = {"eval": EVAL_SEEDS, "dev": DEV_SEEDS}

MAX_EXTRA_STABLE = 20                 # tau_extra is uniform in 0..MAX_EXTRA_STABLE

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEDULES_DIR = REPO_ROOT / "experiments" / "configs" / "schedules"


# ---------- seeds ----------

def derive_seeds(seed: int) -> dict[str, int]:
    """Split one run seed into three independent seeds: env (slips), agent, tau.

    SeedSequence(seed).spawn(3) is numpy's recommended way to get independent streams from one
    seed; generate_state(1)[0] turns each child into a plain int that can be saved in JSON and
    passed to numpy.random.default_rng.
    """
    env_ss, agent_ss, tau_ss = np.random.SeedSequence(seed).spawn(3)
    return {
        "env": int(env_ss.generate_state(1)[0]),
        "agent": int(agent_ss.generate_state(1)[0]),
        "tau": int(tau_ss.generate_state(1)[0]),
    }


def tau_extra(seed: int, max_extra: int = MAX_EXTRA_STABLE) -> int:
    """Number of extra stable episodes after Phase 1 levels off, before the change.

    Seeds in EVAL_SEEDS or DEV_SEEDS: DISTINCT values within the set. A seeded permutation of
    0..max_extra is drawn once per set (seeded by the set's own seed list), and the seed at
    position i in the set gets the i-th value. Why distinct: at p = 0 the agents are deterministic,
    so two seeds with the same tau would give identical runs, and 10 seeds would really be fewer
    independent runs (confidence intervals too narrow).

    Any other seed (ad-hoc tests): one uniform draw from 0..max_extra with the run's tau stream.
    Both cases are deterministic: same seed -> same number.
    max_extra = 0 switches the seeded change time off (always 0), for tests and special runs.
    """
    if max_extra < 0:
        raise ValueError(f"max_extra must be >= 0, got {max_extra}")
    if max_extra == 0:
        return 0
    for seed_set in SEED_SETS.values():
        if seed in seed_set:
            if max_extra + 1 < len(seed_set):
                raise ValueError(f"max_extra={max_extra} gives fewer than {len(seed_set)} "
                                 "distinct values for the seed set")
            rng = np.random.default_rng(np.random.SeedSequence(list(seed_set)))
            return int(rng.permutation(max_extra + 1)[seed_set.index(seed)])
    rng = np.random.default_rng(derive_seeds(seed)["tau"])
    return int(rng.integers(0, max_extra + 1))       # upper bound is exclusive in numpy


# ---------- the schedule ----------

@dataclass(frozen=True)
class DoorChange:
    """At Phase-2 episode `phase2_episode` (0 = first episode after the change), set these doors
    (door_id -> is_open) before the episode starts."""
    phase2_episode: int
    doors: dict[str, bool]


@dataclass(frozen=True)
class Schedule:
    """One disruption scenario on one map (see the module docstring)."""
    name: str
    map_name: str
    test: str
    changes: tuple[DoorChange, ...]
    initial_doors: dict[str, bool] = field(default_factory=dict)
    period: int | None = None          # repeated only: toggle every `period` episodes
    horizon: int | None = None         # repeated only: changes listed up to this Phase-2 episode
    description: str = ""

    # ----- door states -----

    def overrides_for(self, phase2_episode: int | None) -> dict[str, bool]:
        """Door overrides in force at a Phase-2 episode (None = before the change, i.e. Phase 1
        and the extra stable episodes): initial_doors, then every change with
        change.phase2_episode <= phase2_episode applied in order."""
        doors = dict(self.initial_doors)
        if phase2_episode is not None:
            for ch in self.changes:
                if ch.phase2_episode <= phase2_episode:
                    doors.update(ch.doors)
        return doors

    def door_states(self, map_data, phase2_episode: int | None) -> dict[str, bool]:
        """Every door of the map, door_id -> is_open, at that Phase-2 episode (None = before the
        change). Starts from the map file's initially_open values, sorted by door id (the same
        canonical order as GridWorld.door_states())."""
        states = {d: map_data.doors[d].initially_open for d in sorted(map_data.doors)}
        states.update(self.overrides_for(phase2_episode))
        return states

    def change_episodes(self) -> list[int]:
        """The Phase-2 episodes at which doors change (for the metrics' per-change segments)."""
        return [ch.phase2_episode for ch in self.changes]

    # ----- checks -----

    def validate(self, map_data=None) -> None:
        """Raise ValueError if the schedule does not fit its map. Checks:
          1. test is one of TESTS and map_data matches map_name;
          2. every door named exists on the map;
          3. change episodes are >= 0 and strictly increasing; the first is 0 (the change itself);
          4. each change really changes a door, and changes the best route cost (otherwise the
             'disruption' would be invisible to every metric). Route costs use the map
             checker's breadth-first search, shortest_route_cost in sim/maps/loader.py.
        """
        if map_data is None:
            map_data = load_map(self.map_name)
        problems = []
        if self.test not in TESTS:
            problems.append(f"test {self.test!r} not in {TESTS}")
        if map_data.name != self.map_name:
            problems.append(f"schedule is for {self.map_name!r}, map is {map_data.name!r}")
        named = set(self.initial_doors).union(*(ch.doors for ch in self.changes))
        unknown = sorted(named - set(map_data.doors))
        if unknown:
            problems.append(f"unknown doors {unknown}; map has {sorted(map_data.doors)}")
        episodes = self.change_episodes()
        if not episodes:
            problems.append("no changes")
        elif episodes[0] != 0:
            problems.append(f"first change must be at phase2_episode 0, got {episodes[0]}")
        if any(b <= a for a, b in zip(episodes, episodes[1:])):
            problems.append(f"change episodes must be strictly increasing, got {episodes}")
        if problems:
            raise ValueError(f"schedule {self.name!r} is invalid:\n  - " + "\n  - ".join(problems))

        before = self.door_states(map_data, None)
        for ch in self.changes:
            after = self.door_states(map_data, ch.phase2_episode)
            if after == before:
                problems.append(f"change at episode {ch.phase2_episode} changes no door")
            elif route_cost(map_data, before) == route_cost(map_data, after):
                problems.append(f"change at episode {ch.phase2_episode} does not change the "
                                f"best route cost ({route_cost(map_data, before)})")
            before = after
        if problems:
            raise ValueError(f"schedule {self.name!r} is invalid:\n  - " + "\n  - ".join(problems))

    # ----- JSON -----

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "map": self.map_name,
            "test": self.test,
            "description": self.description,
            "initial_doors": dict(sorted(self.initial_doors.items())),
            "period": self.period,
            "horizon": self.horizon,
            "changes": [{"phase2_episode": ch.phase2_episode, "doors": dict(sorted(ch.doors.items()))}
                        for ch in self.changes],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Schedule":
        return cls(
            name=data["name"],
            map_name=data["map"],
            test=data["test"],
            description=data.get("description", ""),
            initial_doors={d: bool(v) for d, v in data.get("initial_doors", {}).items()},
            period=data.get("period"),
            horizon=data.get("horizon"),
            changes=tuple(DoorChange(int(ch["phase2_episode"]), {d: bool(v) for d, v in ch["doors"].items()})
                          for ch in data["changes"]),
        )

    def save(self, path) -> Path:
        """Write the schedule as JSON (pathlib, UTF-8, '\\n' line endings on every OS)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")
        return path


def load_schedule(path) -> Schedule:
    """Read a schedule JSON file written by Schedule.save()."""
    with Path(path).open(encoding="utf-8") as f:
        return Schedule.from_dict(json.load(f))


def route_cost(map_data, door_states: dict[str, bool]) -> int | None:
    """Fewest moves from S to G with these door states (closed doors are blocked cells)."""
    blocked = frozenset(map_data.doors[d].cell for d, is_open in door_states.items() if not is_open)
    return shortest_route_cost(map_data.grid, map_data.start, map_data.goal, blocked)


# ---------- builders for the three tests ----------

def blocked_route(map_name: str, door: str) -> Schedule:
    """Close `door` (on the preferred route) at the change."""
    s = Schedule(name=f"{map_name}_blocked_route", map_name=map_name, test="blocked_route",
                 changes=(DoorChange(0, {door: False}),),
                 description=f"Door {door} on the preferred route closes at the change.")
    s.validate()
    return s


def new_shortcut(map_name: str, door: str, initial_doors: dict[str, bool] | None = None) -> Schedule:
    """Open `door` at the change. It must be closed during Phase 1: either by the map file, or
    by initial_doors (map1, whose doors all start open: initial_doors={"A": False})."""
    initial = dict(initial_doors or {})
    s = Schedule(name=f"{map_name}_new_shortcut", map_name=map_name, test="new_shortcut",
                 initial_doors=initial, changes=(DoorChange(0, {door: True}),),
                 description=f"Door {door}, closed during Phase 1, opens at the change"
                             + (" (closed by this schedule's initial_doors)." if initial else "."))
    s.validate()
    return s


def repeated(map_name: str, door: str, period: int, horizon: int,
             initial_doors: dict[str, bool] | None = None) -> Schedule:
    """Toggle `door` every `period` Phase-2 episodes, at 0, period, 2*period, ... < horizon.
    The first toggle flips the door from its Phase-1 state (for an open door: the blocked-route
    change), then it alternates. Listed explicitly so the file shows every change."""
    if period < 1 or horizon < 1:
        raise ValueError(f"period and horizon must be >= 1, got {period}, {horizon}")
    initial = dict(initial_doors or {})
    start_open = initial.get(door, load_map(map_name).doors[door].initially_open)
    changes = tuple(DoorChange(k, {door: (not start_open) if i % 2 == 0 else start_open})
                    for i, k in enumerate(range(0, horizon, period)))
    s = Schedule(name=f"{map_name}_repeated_{period}", map_name=map_name, test="repeated",
                 initial_doors=initial, changes=changes, period=period, horizon=horizon,
                 description=f"Door {door} toggles every {period} episodes "
                             f"(Phase-2 episodes 0..{horizon - 1}).")
    s.validate()
    return s


# The standard scenarios. Doors come from paper/notes/member3_maps_notes.md:
#   map1: A on the direct route (12 -> 18); shortcut test closes A in Phase 1 (18 -> 12).
#   map2: A deep on the route (18 -> 36);   B starts closed (18 -> 6).
#   map3: A on the route (22 -> 32);        B starts closed (22 -> 18).
REPEATED_PERIODS = (10, 25, 50)
REPEATED_HORIZON = 200


def default_schedules() -> list[Schedule]:
    out = [
        blocked_route("map1_corridors", "A"),
        new_shortcut("map1_corridors", "A", initial_doors={"A": False}),
        blocked_route("map2_offices", "A"),
        new_shortcut("map2_offices", "B"),
        blocked_route("map3_deadends", "A"),
        new_shortcut("map3_deadends", "B"),
    ]
    for map_name in ("map1_corridors", "map2_offices", "map3_deadends"):
        for period in REPEATED_PERIODS:
            out.append(repeated(map_name, "A", period, REPEATED_HORIZON))
    return out


def write_defaults(out_dir=SCHEDULES_DIR) -> list[Path]:
    """Write every default schedule to out_dir/<name>.json."""
    return [s.save(Path(out_dir) / f"{s.name}.json") for s in default_schedules()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="AfterShift disruption schedules")
    parser.add_argument("--write-defaults", action="store_true",
                        help="write the standard schedules to experiments/configs/schedules/")
    parser.add_argument("--out", default=str(SCHEDULES_DIR), help="output folder")
    args = parser.parse_args(argv)
    if args.write_defaults:
        for path in write_defaults(args.out):
            print(path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
