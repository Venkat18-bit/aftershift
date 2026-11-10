"""Tests for active ADP (agents/adp.py), using tiny hand-made examples (no grid)."""

import pytest

from agents.adp import TransitionModel, q_value, value_iteration


def chain_model(slip_at_s1=False):
    """s0 -> s1 -> s2 -> goal, action 'go', each move costs 1. Built only through record().
    With slip_at_s1, 'go' from s1 succeeds 9 times out of 10 and stays in s1 once (P = 0.9 / 0.1)."""
    m = TransitionModel()
    m.record("s0", "go", "s1", 1.0)
    if slip_at_s1:
        for _ in range(9):
            m.record("s1", "go", "s2", 1.0)
        m.record("s1", "go", "s1", 1.0)
    else:
        m.record("s1", "go", "s2", 1.0)
    m.record("s2", "go", "goal", 1.0)
    return m


# ---------- TransitionModel: counts -> probabilities and mean costs ----------

def test_model_probabilities_and_costs():
    m = TransitionModel()
    for _ in range(3):
        m.record("s", "a", "x", 1.0)   # 3 normal moves, cost 1
    m.record("s", "a", "y", 5.0)       # 1 different outcome, cost 5 (e.g. blocked + penalty)

    assert m.tried("s", "a") == 4
    assert m.prob("s", "a", "x") == pytest.approx(0.75)
    assert m.prob("s", "a", "y") == pytest.approx(0.25)
    assert m.prob("s", "a", "never") == 0.0
    assert m.outcomes("s", "a") == pytest.approx({"x": 0.75, "y": 0.25})
    # mean cost = (1 + 1 + 1 + 5) / 4 = 2 = 0.75*1 + 0.25*5
    assert m.mean_cost("s", "a") == pytest.approx(2.0)


def test_model_untried_pair_has_no_data():
    m = TransitionModel()
    m.record("s", "a", "x", 1.0)
    assert m.tried("s", "b") == 0
    assert m.prob("s", "b", "x") == 0.0
    assert m.mean_cost("s", "b") is None
    assert m.outcomes("s", "b") == {}


def test_model_states_and_tried_actions():
    m = TransitionModel()
    m.record("s", "a", "x", 1.0)
    m.record("s", "b", "s", 1.0)
    m.record("x", "a", "goal", 1.0)
    assert m.states() == ["s", "x", "goal"]       # first-seen order; "goal" seen only as a result
    assert sorted(m.tried_actions("s")) == ["a", "b"]
    assert m.tried_actions("goal") == []


def test_model_accepts_tuple_states():
    m = TransitionModel()
    m.record((7, 1), "right", (7, 2), 1.0)
    assert m.prob((7, 1), "right", (7, 2)) == 1.0


def test_tried_actions_index_has_no_duplicates():
    m = TransitionModel()
    for _ in range(5):
        m.record("s", "a", "x", 1.0)
    assert m.tried_actions("s") == ["a"]


def test_tried_actions_in_first_tried_order():
    m = TransitionModel()
    for a in ["right", "up", "left", "up", "down", "right"]:   # repeats must not move an action
        m.record("s", a, "x", 1.0)
    assert m.tried_actions("s") == ["right", "up", "left", "down"]


# ---------- value iteration (cost version) ----------

def test_value_iteration_deterministic_chain():
    U, sweeps = value_iteration(chain_model(), goals={"goal"})
    assert U == pytest.approx({"s0": 3.0, "s1": 2.0, "s2": 1.0, "goal": 0.0})
    # Values travel back one state per sweep (3 sweeps), plus 1 sweep with no change to confirm.
    assert sweeps == 4


def test_value_iteration_slip_chain():
    # U(s1) = 1 + 0.9*U(s2) + 0.1*U(s1) with U(s2) = 1  ->  0.9*U(s1) = 1.9  ->  U(s1) = 1.9/0.9
    U, _ = value_iteration(chain_model(slip_at_s1=True), goals={"goal"}, epsilon=1e-9)
    assert U["s2"] == pytest.approx(1.0)
    assert U["s1"] == pytest.approx(1.9 / 0.9, abs=1e-6)
    assert U["s0"] == pytest.approx(1.0 + 1.9 / 0.9, abs=1e-6)


def test_value_iteration_picks_cheaper_action():
    m = chain_model()
    m.record("s0", "jump", "goal", 2.5)   # direct but costs 2.5 < 3 via the chain
    U, _ = value_iteration(m, goals={"goal"})
    assert U["s0"] == pytest.approx(2.5)


def test_outcome_only_state_stays_optimistic():
    m = TransitionModel()
    m.record("s0", "go", "unknown", 1.0)  # 'unknown' never left, not a goal
    U, _ = value_iteration(m, goals={"goal"})
    assert U["unknown"] == 0.0
    assert U["s0"] == pytest.approx(1.0)
    assert U["goal"] == 0.0               # goal included even though the model never saw it


def test_trapped_state_stops_at_max_sweeps():
    m = TransitionModel()
    m.record("t", "stay", "t", 1.0)       # only known action loops forever, cost 1 each time
    U, sweeps = value_iteration(m, goals={"goal"}, max_sweeps=50)
    assert sweeps == 50
    assert U["t"] == pytest.approx(50.0)  # grows by 1 per sweep, never converges


def test_exploration_hook_is_called_for_untried_actions():
    m = chain_model()
    seen = []

    def optimistic(s, a, q, n):
        seen.append((s, a, n))
        return 0.0 if n == 0 else q       # untried action looks free

    U, _ = value_iteration(m, goals={"goal"}, actions=lambda s: ["go", "new"], exploration=optimistic)
    assert ("s0", "new", 0) in seen
    assert U["s0"] == 0.0                 # untried 'new' looks free, so it wins


def test_q_value_matches_bellman_sum():
    m = chain_model(slip_at_s1=True)
    U = {"s1": 2.0, "s2": 1.0}
    # 1 + 0.9*1 + 0.1*2 = 2.1
    assert q_value(m, U, "s1", "go") == pytest.approx(2.1)
    assert q_value(m, U, "s1", "untried") is None


def test_value_iteration_key_order_is_reproducible():
    # Two identical recording sequences must give U dicts with identical key order.
    U1, _ = value_iteration(chain_model(slip_at_s1=True), goals=["goal", "other_goal"])
    U2, _ = value_iteration(chain_model(slip_at_s1=True), goals=["goal", "other_goal"])
    assert list(U1) == list(U2)
    # Within one process a set would also agree with itself, so check the order is the
    # insertion order (independent of string hashing): model states first-seen, then unseen goals.
    assert list(U1) == ["s0", "s1", "s2", "goal", "other_goal"]


def test_gamma_out_of_range_rejected():
    with pytest.raises(ValueError):
        value_iteration(chain_model(), goals={"goal"}, gamma=0.0)
