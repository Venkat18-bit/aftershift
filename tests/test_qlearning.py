"""Tests for the Q-learning baseline (agents/qlearning.py)."""

import numpy as np
import pytest

from agents.base import ACTIONS, Observation, Transition
from agents.qlearning import QLearningAgent, decaying_alpha

# Two hand-made states with no doors in view: plain keys are (cell, ()).
C0, C1 = (1, 1), (1, 2)
S0, S1 = (C0, ()), (C1, ())


def obs(cell, at_goal=False):
    return Observation(cell=cell, adjacent_doors={}, at_goal=at_goal)


def step(prev, action, new, cost, at_goal=False, done=False):
    """A hand-made Transition (no slip, not blocked)."""
    return Transition(prev_cell=prev, action=action, new_cell=new, cost=cost, blocked=None,
                      slipped=False, observation=obs(new, at_goal), done=done)


def agent_with_table(**params):
    """An agent at S0 with a hand-set table: Q(S1, .) = up 4, down 3, left 5, right 6; Q(S0, right) = 2."""
    agent = QLearningAgent(n_e=1, **params)
    agent.reset(obs(C0))
    agent.Q.update({(S1, "up"): 4.0, (S1, "down"): 3.0, (S1, "left"): 5.0, (S1, "right"): 6.0,
                    (S0, "right"): 2.0})
    return agent


# ---------- the update rule, checked by hand ----------

def test_one_update_matches_hand_calculation():
    # Q <- 2 + 0.5 * (1 + 1.0 * min(4, 3, 5, 6) - 2) = 2 + 0.5 * 2 = 3.0
    agent = agent_with_table(alpha=0.5)
    agent.observe(step(C0, "right", C1, 1.0))
    assert agent.q(S0, "right") == pytest.approx(3.0)
    assert agent.tried(S0, "right") == 1 and agent.state == S1


def test_one_update_with_discount():
    # Q <- 2 + 0.5 * (1 + 0.9 * 3 - 2) = 2 + 0.5 * 1.7 = 2.85
    agent = agent_with_table(alpha=0.5, gamma=0.9)
    agent.observe(step(C0, "right", C1, 1.0))
    assert agent.q(S0, "right") == pytest.approx(2.85)


def test_decaying_alpha_is_one_on_the_first_visit():
    # N = 1 -> alpha = 60 / 60 = 1, so Q <- target = 1 + 3 = 4.0
    agent = agent_with_table(alpha_schedule="decay")
    agent.observe(step(C0, "right", C1, 1.0))
    assert agent.q(S0, "right") == pytest.approx(4.0)
    assert decaying_alpha(1) == 1.0 and decaying_alpha(11) == pytest.approx(60 / 70)


def test_unvisited_next_state_counts_as_zero():
    # Fresh agent: Q(S1, .) all 0 -> Q <- 0 + 0.5 * (1 + 0 - 0) = 0.5
    agent = QLearningAgent(n_e=1, alpha=0.5)
    agent.reset(obs(C0))
    agent.observe(step(C0, "right", C1, 1.0))
    assert agent.q(S0, "right") == pytest.approx(0.5)


# ---------- goal is terminal, timeout is not ----------

def test_goal_is_terminal():
    # S1 is the goal; its (artificially set) Q values must be ignored: Q <- 2 + 0.5 * (1 - 2) = 1.5
    agent = agent_with_table(alpha=0.5)
    agent.observe(step(C0, "right", C1, 1.0, at_goal=True, done=True))
    assert agent.q(S0, "right") == pytest.approx(1.5)


def test_timeout_is_not_terminal():
    # done=True but not at the goal: bootstrap as usual, Q <- 2 + 0.5 * (1 + 3 - 2) = 3.0
    agent = agent_with_table(alpha=0.5)
    agent.observe(step(C0, "right", C1, 1.0, at_goal=False, done=True))
    assert agent.q(S0, "right") == pytest.approx(3.0)


# ---------- action choice ----------

def test_untried_actions_are_explored_first_in_actions_order():
    agent = QLearningAgent(n_e=1, alpha=0.5)
    agent.reset(obs(C0))
    chosen = []
    for _ in ACTIONS:                         # every step: bump and stay in C0, cost 2
        a = agent.act(obs(C0))
        chosen.append(a)
        agent.observe(step(C0, a, C0, 2.0))
    assert chosen == list(ACTIONS)            # all at c+ = 0 until tried once: taken in fixed order


def test_after_n_e_tries_the_cheapest_q_is_chosen_ties_to_first():
    agent = QLearningAgent(n_e=0)             # n_e = 0: f(q, n) = q, pure greedy argmin
    agent.reset(obs(C0))
    agent.Q.update({(S0, "up"): 5.0, (S0, "down"): 2.0, (S0, "left"): 2.0, (S0, "right"): 3.0})
    assert agent.act(obs(C0)) == "down"       # down and left tie at 2: first in ACTIONS wins


def test_reset_keeps_the_table():
    agent = QLearningAgent(n_e=1)
    agent.reset(obs(C0))
    agent.observe(step(C0, "right", C1, 1.0))
    agent.reset(obs(C0))
    assert agent.state == S0 and agent.tried(S0, "right") == 1


# ---------- log() ----------

COUNT_KEYS = ["q_updates", "q_states", "pairs_tried", "pairs_under_n_e",
              "n_sa_min", "n_sa_mean", "n_sa_max"]
TIME_KEYS = ["decision_time", "update_time_step", "total_step_time"]


def test_log_of_a_fresh_agent_is_empty_but_complete():
    log = QLearningAgent(n_e=1).log()
    assert set(log) == set(COUNT_KEYS) | set(TIME_KEYS)
    assert log["q_updates"] == 0 and log["pairs_tried"] == 0 and log["n_sa_max"] == 0.0
    assert all(len(log[k]) == 0 for k in TIME_KEYS)


def test_log_counts_and_aligned_per_step_times():
    agent = QLearningAgent(n_e=2)
    agent.reset(obs(C0))
    for a in ACTIONS:                                  # 4 scripted bumps in C0: each action N = 1
        agent.act(obs(C0))                             # (with N_e = 2 it would pick "up" again;
        agent.observe(step(C0, a, C0, 2.0))            #  called only so act() time is logged)
    agent.observe(step(C0, "right", C1, 1.0))          # no act() before it: right N = 2

    log = agent.log()
    assert set(log) == set(COUNT_KEYS) | set(TIME_KEYS)
    assert all(isinstance(log[k], (int, float)) for k in COUNT_KEYS)
    assert log["q_updates"] == 5
    assert log["q_states"] == 2                        # S0 and S1
    assert log["pairs_tried"] == 4
    assert log["pairs_under_n_e"] == 3                 # up, down, left tried once, N_e = 2
    assert (log["n_sa_min"], log["n_sa_mean"], log["n_sa_max"]) == (1.0, 1.25, 2.0)

    assert all(isinstance(log[k], np.ndarray) and len(log[k]) == 5 for k in TIME_KEYS)
    assert np.allclose(log["total_step_time"], log["decision_time"] + log["update_time_step"])
    assert log["decision_time"][-1] == 0.0             # the last step had no act()
    assert np.all(log["update_time_step"] > 0)


# ---------- parameters ----------

@pytest.mark.parametrize("params", [{"alpha": 0}, {"alpha": 1.5}, {"gamma": 0}, {"gamma": 1.1},
                                    {"alpha_schedule": "harmonic"}, {"c_plus": -1}])
def test_rejects_bad_parameters(params):
    with pytest.raises(ValueError):
        QLearningAgent(n_e=1, **params)


def test_rejects_negative_n_e():
    with pytest.raises(ValueError):
        QLearningAgent(n_e=-1)


def test_names():
    assert QLearningAgent(n_e=1).name == "qlearning_plain"
    assert QLearningAgent(n_e=1, door_memory=True).name == "qlearning_door_memory"
