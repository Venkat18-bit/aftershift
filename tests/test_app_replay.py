"""Tests for app/replay.py on fake map-2 runs (tests/app_fakes.py), checked by hand.

Default episode: S (4,10) -> (5,10) -> (6,10) -> bump into closed door B at (7,10).
Step costs 1, 1, 1 + penalty 1 = 2: total 4, one door bump, the goal is not reached (timed out).
"""

from dataclasses import replace

import pytest

from app.data import index_experiment, load_replay_run
from app.replay import (DOOR_CLOSED, DOOR_OPEN, FLOOR, GOAL, MOVING, NO_EPISODE, REACHED_GOAL,
                        ROBOT, ROUTE, START, TIMED_OUT, WALL, Frame, card_rows, clamp,
                        cost_window, default_selection,
                        episode_costs, finishing_order, frame, max_steps, progress,
                        grid_codes, jump_to_change, offset_range, play_tick, sync_length)
from tests.app_fakes import DEFAULT_EPISODE, MAP, write_experiment, write_run

SCEN = f"{MAP}_blocked_route"
GOAL_EPISODE = [(4, 10, "down", 5, 10, "", "", False, 1.0),
                (5, 10, "down", 6, 10, "", "B=1", True, 1.0)]
LONG_EPISODE = [(4, 10, "up", 3, 10, "", "", False, 1.0),
                (3, 10, "up", 2, 10, "", "", False, 1.0),
                (2, 10, "right", 2, 10, "wall", "", False, 2.0),
                (2, 10, "up", 1, 10, "", "", True, 1.0)]


@pytest.fixture
def runs(tmp_path):
    """Two agents, tau = 2. 'a': default, default, GOAL (change), default.
    'b': default, default, LONG (change)  -- one episode fewer, a longer change episode."""
    exp = tmp_path / "exp"
    rows = [write_run(exp, "a", 0, tau=2, episodes=[DEFAULT_EPISODE, DEFAULT_EPISODE,
                                                     GOAL_EPISODE, DEFAULT_EPISODE]),
            write_run(exp, "b", 0, tau=2, episodes=[DEFAULT_EPISODE, DEFAULT_EPISODE,
                                                     LONG_EPISODE])]
    idx = index_experiment(write_experiment(exp, rows, labels=["a", "b"]))
    return {label: load_replay_run(idx.run(SCEN, label, 0).run_dir) for label in ("a", "b")}


def test_step_zero_is_the_start_cell(runs):
    f = frame(runs["a"], -2, 0)
    assert f.episode == 0 and f.phase == "phase1" and f.episode_length == 3
    assert f.robot == (4, 10) and f.route == ((4, 10),)
    assert (f.cost, f.steps, f.blocked_total, f.last_action) == (0.0, 0, 0, "")
    assert f.status == MOVING and f.doors_seen == {}


def test_counters_and_route_during_the_episode(runs):
    f = frame(runs["a"], -2, 2)
    assert f.robot == (6, 10) and f.route == ((4, 10), (5, 10), (6, 10))
    assert (f.cost, f.blocked_door, f.status) == (2.0, 0, MOVING)
    assert f.doors_seen == {"B": False} and f.last_action == "down"


def test_door_bump_ends_a_timed_out_episode(runs):
    f = frame(runs["a"], -2, 3)
    assert f.robot == (6, 10)                       # the failed move leaves the robot in place
    assert (f.cost, f.blocked_door, f.blocked_wall, f.blocked_total) == (4.0, 1, 0, 1)
    assert f.last_blocked == "door" and f.status == TIMED_OUT


def test_steps_past_the_end_hold_the_last_state(runs):
    # Only the requested t differs; everything shown is the state after the last step.
    assert frame(runs["a"], -2, 50) == replace(frame(runs["a"], -2, 3), t=50)
    assert frame(runs["a"], 0, 9).status == REACHED_GOAL


def test_final_counters_equal_the_episode_log(runs):
    """For every episode of both runs: the replay's totals = the episodes.csv row."""
    for run in runs.values():
        for e, ep in enumerate(run.episodes):
            f = frame(run, e - run.tau, 10**6)
            assert f.steps == ep["steps"] and f.cost == ep["total_cost"]
            assert (f.blocked_wall, f.blocked_door) == (ep["blocked_wall"], ep["blocked_door"])
            assert (f.status == REACHED_GOAL) == ep["success"]


def test_true_door_states_change_at_the_change(runs):
    assert frame(runs["a"], -1, 0).doors == {"A": True, "B": False}
    assert frame(runs["a"], 0, 0).doors == {"A": False, "B": False}


def test_missing_episode(runs):
    f = frame(runs["b"], 1, 0)                      # b has no Phase-2 episode 1
    assert f.episode is None and f.status == NO_EPISODE and f.robot is None


def test_shared_timeline(runs):
    both = list(runs.values())
    assert sync_length(both, 0) == 4                # max(2 for a, 4 for b)
    assert sync_length(both, -1) == 3
    assert sync_length([runs["b"]], 1) == 0
    assert offset_range(both) == (-2, 1)            # a has 4 episodes, b 3; both tau 2
    assert offset_range([]) == (0, 0)
    assert jump_to_change() == (0, 0)


def test_cost_window_keeps_the_change_and_the_shown_episode():
    assert cost_window(0, -214, 99) == (-10, 20)          # default: 10 before, 20 after
    assert cost_window(40, -214, 99) == (-10, 45)         # widened to show episode 40 + 5
    assert cost_window(-50, -214, 99) == (-55, 20)
    assert cost_window(0, -3, 2) == (-3, 2)               # cut to the episodes the runs have


def test_max_steps_and_progress(runs):
    run = runs["a"]
    assert max_steps(run) is None                     # the fake settings log no env
    run.settings["env"] = {"max_steps": 900}
    assert max_steps(run) == 900
    f = frame(run, -2, 3)                             # 3 steps taken
    assert progress(f, 900) == pytest.approx(3 / 900)
    assert progress(f, 2) == 1.0 and progress(f, None) == 0.0


def fake(status, length):
    return Frame(k=0, t=0, episode=None if status == NO_EPISODE else 5, episode_length=length,
                 status=status)


def test_finishing_order_ranks_only_finished_agents_and_shares_ties():
    frames = {"plain": fake(TIMED_OUT, 900), "door": fake(REACHED_GOAL, 507),
              "rec": fake(REACHED_GOAL, 186), "q": fake(REACHED_GOAL, 186),
              "mcts": fake(MOVING, 40), "lss": fake(NO_EPISODE, 0)}
    order = finishing_order(frames)
    assert order["finished"] == [(1, "rec", 186), (1, "q", 186), (3, "door", 507)]
    assert order["timed_out"] == [("plain", 900)]
    assert order["moving"] == ["mcts"] and order["missing"] == ["lss"]


def test_finishing_order_fills_in_as_the_step_advances(runs):
    """At k = 0, a reaches the goal after 2 steps, b after 4."""
    def at(t):
        return finishing_order({label: frame(r, 0, t) for label, r in runs.items()})
    assert at(1)["finished"] == [] and at(1)["moving"] == ["a", "b"]
    assert at(2)["finished"] == [(1, "a", 2)] and at(2)["moving"] == ["b"]
    assert at(4)["finished"] == [(1, "a", 2), (2, "b", 4)]


def test_card_rows_wrap_after_the_row_length():
    four = ["p", "d", "r", "q"]
    assert card_rows(four, 4) == [four]
    assert card_rows(four + ["lrta"], 4) == [four, ["lrta"]]
    assert card_rows(four, 2) == [["p", "d"], ["r", "q"]]
    assert card_rows([], 4) == []


def test_default_selection_one_per_method_in_config_order():
    twelve = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain",
              "astar_replan", "lrta_manhattan", "lrta_zero", "lss_lrta_k10", "lss_lrta_k30",
              "lss_lrta_k100", "mcts", "pure_mc"]
    assert default_selection(twelve) == ["adp_plain", "adp_recency_0.95", "qlearning_plain",
                                         "astar_replan", "lss_lrta_k30", "mcts"]
    assert default_selection(["mcts", "x"]) == ["mcts"]          # only those that have runs
    other = [f"a{i}" for i in range(13)]                         # e.g. tune_dev: none preferred
    assert default_selection(other) == other[:6]
    assert default_selection([]) == []


def test_play_tick_stops_at_the_end():
    assert play_tick(0, 4) == (1, False)
    assert play_tick(3, 4) == (4, True)
    assert play_tick(2, 4, by=25) == (4, True)
    assert clamp(-3, 0, 5) == 0 and clamp(9, 0, 5) == 5


def test_episode_costs_for_the_graph(runs):
    ks, cost, oracle, success = episode_costs(runs["b"], -2, 5)
    assert list(ks) == [-2, -1, 0]                  # b has no episode at k = 1..5
    assert list(cost) == [4.0, 4.0, 5.0] and list(oracle) == [6.0, 6.0, 6.0]
    assert list(success) == [False, False, True]


def test_grid_codes_colour_doors_route_and_robot(runs):
    m = runs["a"].map                               # map2_offices: A (10,12), B (7,10)
    f = frame(runs["a"], 0, 1)                      # after the change: A closed, B closed
    codes = grid_codes(m, f.doors, f.route, f.robot)
    assert codes.shape == (15, 15)
    assert codes[0, 0] == WALL and codes[1, 1] == FLOOR
    assert codes[10, 12] == DOOR_CLOSED and codes[7, 10] == DOOR_CLOSED
    assert codes[4, 10] == START                    # route starts on S, S stays visible
    assert codes[5, 10] == ROBOT
    assert codes[10, 10] == GOAL
    before = grid_codes(m, frame(runs["a"], -1, 0).doors)
    assert before[10, 12] == DOOR_OPEN
    # A route cell over plain floor is ROUTE; over an open door too.
    on_route = grid_codes(m, {"A": True}, route=[(3, 10), (10, 12)])
    assert on_route[3, 10] == ROUTE and on_route[10, 12] == ROUTE
    # A missing door state falls back to the map default (B starts closed).
    assert grid_codes(m, {})[7, 10] == DOOR_CLOSED
