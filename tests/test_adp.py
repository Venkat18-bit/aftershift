"""Tests for active ADP (agents/adp.py), using tiny hand-made examples (no grid)."""

import pytest

from agents.adp import TransitionModel, best_action, exploration_function, q_value, value_iteration
from agents.base import ACTIONS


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


# ---------- exploration function f(q, n) = c+ if n < N_e else q (cost version) ----------

def test_untried_action_chosen_over_known_expensive_one():
    m = TransitionModel()
    m.record("s0", "right", "goal", 10.0)          # known, but expensive; tried once = N_e
    f = exploration_function(n_e=1)
    U, _ = value_iteration(m, goals=["goal"], actions=lambda s: ACTIONS, exploration=f)
    assert U["s0"] == 0.0                           # an untried action looks free (c+ = 0)
    a, value = best_action(m, U, "s0", ACTIONS, exploration=f)
    assert (a, value) == ("up", 0.0)                # first untried action in ACTIONS order wins the tie


def test_real_q_used_after_n_e_tries():
    m = TransitionModel()
    for _ in range(3):
        m.record("s0", "right", "goal", 10.0)
    only_right = lambda s: ["right"]
    U, _ = value_iteration(m, ["goal"], actions=only_right, exploration=exploration_function(n_e=3))
    assert U["s0"] == pytest.approx(10.0)          # n = 3, not < 3: real q
    U, _ = value_iteration(m, ["goal"], actions=only_right, exploration=exploration_function(n_e=4))
    assert U["s0"] == 0.0                           # n = 3 < 4: still optimistic


@pytest.mark.parametrize("slip", [False, True])
def test_n_e_zero_is_plain_value_iteration(slip):
    plain = value_iteration(chain_model(slip_at_s1=slip), ["goal"])
    explored = value_iteration(chain_model(slip_at_s1=slip), ["goal"],
                               actions=lambda s: ACTIONS + ("go",),
                               exploration=exploration_function(n_e=0))
    assert explored == plain                        # same values AND same number of sweeps


def test_optimism_propagates_backwards():
    # Only s2 has untried actions. U+(s2) = c+ = 0, so s1 and s0 look cheap too: drawn towards s2.
    acts = lambda s: ACTIONS + ("go",) if s == "s2" else ("go",)
    U, _ = value_iteration(chain_model(), ["goal"], actions=acts, exploration=exploration_function(n_e=1))
    assert U == pytest.approx({"s0": 2.0, "s1": 1.0, "s2": 0.0, "goal": 0.0})


def mixed_door_model():
    """State s next to door B. 'right' (through B) was blocked 9 times while B was closed
    (stay in s, cost c + penalty = 2) and succeeded once after B reopened (goal, cost 1).
    'up' is a long detour to the goal, cost 5, tried 3 times."""
    m = TransitionModel()
    for _ in range(9):
        m.record("s", "right", "s", 2.0)
    m.record("s", "right", "goal", 1.0)
    for _ in range(3):
        m.record("s", "up", "goal", 5.0)
    return m


def test_count_mixing_keeps_reopened_door_looking_bad():
    # Illustration of the H3/H4 mechanism, not an experimental result.
    # N_e = 3 is used up, so the real q counts: Q(right) = 1.9 + 0.9 * U(s) = 1.9 + 0.9 * 5 = 6.4 > 5.
    m = mixed_door_model()
    f = exploration_function(n_e=3)
    acts = lambda s: ["right", "up"]
    U, _ = value_iteration(m, ["goal"], actions=acts, exploration=f)
    assert U["s"] == pytest.approx(5.0)
    assert best_action(m, U, "s", ["right", "up"], exploration=f)[0] == "up"   # door really costs 1 now
    assert q_value(m, U, "s", "right") == pytest.approx(6.4)


def test_new_door_memory_state_is_optimistic_again():
    # Door-memory contrast: the same experience, but a state that remembers "B: open" is new (N = 0).
    m = mixed_door_model()
    f = exploration_function(n_e=3)
    U, _ = value_iteration(m, ["goal"], actions=lambda s: ACTIONS, exploration=f)
    assert best_action(m, U, ("s", "B: open"), ACTIONS, exploration=f) == ("up", 0.0)


@pytest.mark.parametrize("kwargs", [{"n_e": -1}, {"n_e": 1, "c_plus": -1.0}])
def test_exploration_function_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        exploration_function(**kwargs)


# ---------- recency-weighted counts (TransitionModel(decay=...)) ----------

def test_decayed_counts_and_mean_cost_by_hand():
    # lambda = 0.5; one pair (s, a) observed three times: x at cost 1, x at cost 1, y at cost 3.
    #   try 1: N = 1,                 N(x) = 1,                C = 1
    #   try 2: N = 0.5*1 + 1 = 1.5,   N(x) = 0.5*1 + 1 = 1.5,  C = 0.5*1 + 1 = 1.5
    #   try 3: N = 0.5*1.5 + 1 = 1.75, N(x) = 0.75, N(y) = 1,  C = 0.5*1.5 + 3 = 3.75
    m = TransitionModel(decay=0.5)
    m.record("s", "a", "x", 1.0)
    m.record("s", "a", "x", 1.0)
    m.record("s", "a", "y", 3.0)
    assert m.tried("s", "a") == pytest.approx(1.75)
    assert m.prob("s", "a", "x") == pytest.approx(0.75 / 1.75)
    assert m.prob("s", "a", "y") == pytest.approx(1.0 / 1.75)
    assert sum(m.outcomes("s", "a").values()) == pytest.approx(1.0)
    assert m.mean_cost("s", "a") == pytest.approx(3.75 / 1.75)   # 2.143; plain counts would give 5/3


def test_decay_touches_only_the_pair_being_updated():
    m = TransitionModel(decay=0.5)
    m.record("s", "a", "x", 1.0)
    m.record("s", "a", "x", 1.0)          # (s, a) is now 1.5
    m.record("s", "b", "y", 2.0)
    for _ in range(5):
        m.record("t", "a", "z", 1.0)      # other pairs, even in other states, leave (s, *) alone
    assert m.tried("s", "a") == pytest.approx(1.5)
    assert m.tried("s", "b") == 1
    assert m.mean_cost("s", "b") == 2.0


def test_decay_none_is_the_plain_model():
    plain, none = TransitionModel(), TransitionModel(decay=None)
    for m in (plain, none):
        for s_next, c in [("x", 1.0), ("x", 1.0), ("y", 3.0)]:
            m.record("s", "a", s_next, c)
    assert none.tried("s", "a") == plain.tried("s", "a") == 3
    assert isinstance(none.tried("s", "a"), int)                 # plain counts stay ints
    assert none.outcomes("s", "a") == plain.outcomes("s", "a")
    assert none.mean_cost("s", "a") == plain.mean_cost("s", "a") == pytest.approx(5 / 3)


@pytest.mark.parametrize("decay", [0, 1, 1.5, -0.2])
def test_bad_decay_rejected(decay):
    with pytest.raises(ValueError):
        TransitionModel(decay=decay)
