"""Tests for MCTS and pure Monte Carlo (agents/mcts.py). No runner needed: the agents get the
map, the Phase-1 doors and the move model directly."""

import numpy as np
import pytest

from agents.base import ACTIONS, Agent
from agents.mcts import BeliefMap, MCTSAgent, PureMonteCarloAgent, rollout, uct_score
from sim.grid import GridWorld
from sim.maps.loader import WALL, load_map, map_from_data

MAPS = ("map1_corridors", "map2_offices", "map3_deadends")


def file_doors(map_data):
    return {d: map_data.doors[d].initially_open for d in sorted(map_data.doors)}


def make_belief(map_name, doors=None, slip_prob=0.0, cost=1.0, penalty=1.0):
    map_data = load_map(map_name)
    doors = file_doors(map_data) if doors is None else doors
    return BeliefMap(map_data, doors, slip_prob, cost, penalty)


def floor_cells(map_data):
    return [(r, c) for r, row in enumerate(map_data.grid) for c, ch in enumerate(row) if ch != WALL]


# ---------- step 1: BeliefMap, what the agent believes about the doors ----------

def test_belief_starts_from_initial_doors_not_from_the_map_file():
    # map2's file says A open, B closed; we pass the opposite.
    belief = make_belief("map2_offices", doors={"A": False, "B": True})
    assert belief.doors() == {"A": False, "B": True}
    assert belief.next_cell((8, 10), "up") == (7, 10)        # B believed open: can enter
    assert belief.next_cell((10, 11), "right") == (10, 11)   # A believed closed: stays


def test_initial_doors_must_name_exactly_the_doors_of_the_map():
    for doors in ({"A": True}, {"A": True, "B": True, "C": True}):
        with pytest.raises(ValueError, match="initial_doors"):
            make_belief("map2_offices", doors=doors)


@pytest.mark.parametrize("bad", [{"slip_prob": -0.1}, {"slip_prob": 1.1}, {"cost": 0.0}, {"penalty": -1.0}])
def test_bad_move_model_is_rejected(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        make_belief("map2_offices", **bad)


def test_belief_copies_initial_doors():
    doors = {"A": True, "B": False}
    belief = make_belief("map2_offices", doors=doors)
    doors["A"] = False                         # editing the caller's dict ...
    belief.doors()["B"] = True                 # ... or the returned dict changes nothing
    assert belief.doors() == {"A": True, "B": False}


def test_update_reports_and_applies_only_a_real_difference():
    belief = make_belief("map2_offices", doors={"A": True, "B": False})
    assert belief.update({}) is False                         # no door in view
    assert belief.update({"A": True}) is False                # seen, as expected
    assert belief.update({"B": True}) is True                 # surprise
    assert belief.doors() == {"A": True, "B": True}           # A untouched
    assert belief.next_cell((8, 10), "up") == (7, 10)         # moves use the new belief
    assert belief.update({"B": False}) is True                # and it can be closed again
    assert belief.next_cell((8, 10), "up") == (8, 10)


def test_update_rejects_an_unknown_door():
    with pytest.raises(KeyError):
        make_belief("map2_offices").update({"Z": True})


def test_belief_does_not_follow_the_real_building():
    env = GridWorld("map2_offices")
    belief = BeliefMap(env.map_data, env.door_states(), 0.0, 1.0, 1.0)
    env.set_door("B", True)                                   # a real change nobody observed
    assert belief.doors()["B"] is False
    belief.update(env.reset().adjacent_doors)                 # B is not visible from S
    assert belief.doors()["B"] is False


# ---------- step 1: the move model ----------

@pytest.mark.parametrize("map_name", MAPS)
@pytest.mark.parametrize("is_open", [True, False])
def test_moves_match_gridworld_for_every_cell_and_action(map_name, is_open):
    env = GridWorld(map_name, cost=2.0, penalty=3.0)
    for d in env.door_states():
        env.set_door(d, is_open)
    belief = BeliefMap(env.map_data, env.door_states(), 0.0, 2.0, 3.0)
    rng = np.random.default_rng(0)
    for cell in floor_cells(env.map_data):
        if cell == env.goal:
            continue                                          # the episode ends there
        legal = []
        for action in ACTIONS:
            env.reset()
            env._cell = cell                                  # put the robot in this cell
            tr = env.step(action)
            assert belief.sample_move(cell, action, rng) == (tr.new_cell, tr.cost)
            if tr.blocked is None:
                legal.append(action)
        assert belief.legal_actions(cell) == tuple(legal)


def test_slip_frequencies_are_p_split_over_the_two_sides():
    # map2 S = (4, 10): up, left and right are all open, so each direction is a different cell.
    belief = make_belief("map2_offices", slip_prob=0.2)
    rng = np.random.default_rng(1)
    n = 20_000
    cells = [belief.sample_move((4, 10), "up", rng)[0] for _ in range(n)]
    freq = {cell: cells.count(cell) / n for cell in set(cells)}
    assert set(freq) == {(3, 10), (4, 9), (4, 11)}            # never backwards
    assert freq[(3, 10)] == pytest.approx(0.8, abs=0.015)     # about 5 standard errors
    assert freq[(4, 9)] == pytest.approx(0.1, abs=0.015)
    assert freq[(4, 11)] == pytest.approx(0.1, abs=0.015)


@pytest.mark.parametrize("action", ACTIONS)
def test_a_certain_slip_goes_to_the_same_sides_as_gridworld(action):
    # slip_prob = 1: both models must reach exactly the same set of cells.
    env = GridWorld("map2_offices", slip_prob=1.0, seed=2)
    belief = BeliefMap(env.map_data, env.door_states(), 1.0, 1.0, 1.0)
    rng = np.random.default_rng(3)
    real = set()
    for _ in range(60):
        env.reset()
        real.add(env.step(action).new_cell)
    assert len(real) == 2
    assert {belief.sample_move(env.start, action, rng)[0] for _ in range(60)} == real


def test_a_slip_into_a_wall_pays_the_penalty():
    # A slip sideways inside a one-cell-wide corridor always bumps.
    belief = make_belief("map2_offices", slip_prob=1.0, cost=1.0, penalty=4.0)
    # (6, 10) is the one-cell gap above door B: walls at (6, 9) and (6, 11).
    assert belief.sample_move((6, 10), "up", np.random.default_rng(0)) == ((6, 10), 5.0)


def test_same_seed_gives_the_same_moves():
    def moves(seed):
        belief, rng = make_belief("map2_offices", slip_prob=0.3), np.random.default_rng(seed)
        return [belief.sample_move((4, 10), "up", rng) for _ in range(50)]
    assert moves(5) == moves(5)
    assert moves(5) != moves(6)


# ---------- step 2: map distance on the belief ----------

# A tiny test-only map with a one-cell pocket (3, 3) that can only be reached through door A.
#   #######
#   #S...G#
#   ###A###
#   ###.###     <- pocket
#   #######
POCKET_MAP = {
    "name": "pocket_test",
    "size": [5, 7],
    "grid": ["#######", "#S...G#", "###A###", "###.###", "#######"],
    "doors": {"A": {"cell": [2, 3], "initially_open": True}},
}


def pocket_belief(a_open):
    return BeliefMap(map_from_data(POCKET_MAP), {"A": a_open}, 0.0, 1.0, 1.0)


def test_distance_is_fewest_moves_on_the_believed_map():
    belief = make_belief("map1_corridors")                    # all doors open
    assert belief.distance(belief.goal) == 0
    assert belief.distance((7, 1)) == 12                      # S, straight through door A
    assert belief.distance((7, 12)) == 1


def test_distance_follows_door_updates():
    belief = make_belief("map1_corridors")
    belief.update({"A": False})                               # robot sees A closed
    assert belief.distance((7, 1)) == 18                      # around via B or C
    assert belief.distance((7, 6)) == 23                      # back to S's column, then around
    belief.update({"A": True})
    assert belief.distance((7, 1)) == 12


def test_cut_off_cell_gets_a_finite_distance_longer_than_any_route():
    # 7 floor cells (S, 3 floor, G, door A, pocket): no real route can be 7 moves or longer.
    assert pocket_belief(True).distance((3, 3)) == 4
    assert pocket_belief(False).distance((3, 3)) == 7


# ---------- step 2: rollout ----------

def test_greedy_rollout_without_slips_follows_a_shortest_route():
    belief, rng = make_belief("map1_corridors"), np.random.default_rng(0)
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) == 12.0
    belief.update({"A": False})
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) == 18.0


def test_rollout_from_the_goal_costs_nothing():
    belief = make_belief("map1_corridors")
    assert rollout(belief, belief.goal, np.random.default_rng(0), epsilon=0.5, max_steps=100) == 0.0


def test_cut_off_rollout_adds_the_cost_of_the_remaining_distance():
    # cost 2 per move. With no steps the whole route is estimated: 12 moves * 2.
    belief = make_belief("map1_corridors", cost=2.0)
    rng = np.random.default_rng(0)
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=0) == 24.0
    # 5 real (imagined) steps cost 10, then 7 moves are left: 10 + 14. A greedy rollout's
    # estimate does not depend on where it is cut off.
    assert rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=5) == 24.0


def test_random_moves_make_rollouts_longer_and_varied():
    belief, rng = make_belief("map1_corridors"), np.random.default_rng(0)
    costs = [rollout(belief, (7, 1), rng, epsilon=1.0, max_steps=100) for _ in range(200)]
    assert min(costs) >= 12.0                                  # never better than the optimum
    assert np.mean(costs) > 20.0
    assert len(set(costs)) > 10


def test_slips_never_make_a_rollout_cheaper_than_the_optimum():
    belief, rng = make_belief("map1_corridors", slip_prob=0.3), np.random.default_rng(0)
    costs = [rollout(belief, (7, 1), rng, epsilon=0.0, max_steps=100) for _ in range(200)]
    assert min(costs) >= 12.0
    assert np.mean(costs) > 12.0


def test_rollout_never_passes_a_door_believed_closed():
    # Start next to closed door A in map1; random moves must never cross it, so G costs >= 23.
    belief = make_belief("map1_corridors", doors={"A": False, "B": True, "C": True})
    rng = np.random.default_rng(0)
    costs = [rollout(belief, (7, 6), rng, epsilon=0.3, max_steps=200) for _ in range(100)]
    assert min(costs) >= 23.0


def test_rollout_is_reproducible_with_the_same_seed():
    def run(seed):
        belief, rng = make_belief("map1_corridors", slip_prob=0.1), np.random.default_rng(seed)
        return [rollout(belief, (7, 1), rng, epsilon=0.3, max_steps=100) for _ in range(20)]
    assert run(4) == run(4)
    assert run(4) != run(5)


def test_random_moves_are_chosen_only_among_legal_actions():
    # A huge bump penalty: one random move into a wall would show up in the cost.
    # 100 moves plus the distance left is far below 1000, so no rollout may bump.
    belief = make_belief("map1_corridors", penalty=1000.0)
    rng = np.random.default_rng(0)
    assert max(rollout(belief, (7, 1), rng, epsilon=1.0, max_steps=100) for _ in range(50)) < 1000.0


# ---------- step 3: pure Monte Carlo agent ----------

S1, G1 = (7, 1), (7, 13)                 # map1 start and goal
NEXT_TO_A = (7, 6)                       # map1: the cell just left of door A (7, 7)


def make_pure_mc(map_name="map1_corridors", doors=None, slip_prob=0.0, **params):
    map_data = load_map(map_name)
    doors = file_doors(map_data) if doors is None else doors
    params = {"n_simulations": 200, "epsilon": 0.2, "max_rollout_steps": 100, "seed": 0, **params}
    return PureMonteCarloAgent(map_data, doors, slip_prob, 1.0, 1.0, **params)


def obs_at(cell, adjacent_doors=None, goal=G1):
    from agents.base import Observation
    return Observation(cell=cell, adjacent_doors=adjacent_doors or {}, at_goal=cell == goal)


def run_episode(env, agent):
    """One real episode in GridWorld. Returns (total cost, reached the goal)."""
    obs = env.reset()
    agent.reset(obs)
    total, done = 0.0, False
    while not done:
        tr = env.step(agent.act(obs))
        agent.observe(tr)
        total, done, obs = total + tr.cost, tr.done, tr.observation
    return total, obs.at_goal


def test_pure_mc_is_an_agent_with_a_name():
    agent = make_pure_mc()
    assert isinstance(agent, Agent)
    assert agent.name == "pure_mc"


def test_pure_mc_takes_the_shortest_route_direction():
    agent = make_pure_mc()
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(S1)) == "right"                   # 12 via A, 18 via up/down


def test_pure_mc_turns_back_when_it_believes_door_a_is_closed():
    agent = make_pure_mc(doors={"A": False, "B": True, "C": True})
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(NEXT_TO_A, {"A": False})) == "left"


def test_pure_mc_corrects_its_belief_from_what_it_sees():
    agent = make_pure_mc()                                    # believes A open
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(NEXT_TO_A, {"A": False})) == "left"   # surprise: A is closed
    assert agent.belief.doors()["A"] is False


def test_pure_mc_does_not_know_about_a_door_it_cannot_see():
    env = GridWorld("map1_corridors")
    agent = make_pure_mc()
    env.set_door("A", False)                                  # real change, robot is far away
    obs = env.reset()
    agent.reset(obs)
    assert agent.act(obs) == "right"                          # still plans through A
    assert agent.belief.doors()["A"] is True


def test_pure_mc_runs_the_given_number_of_simulations_per_decision():
    agent = make_pure_mc(n_simulations=90)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    agent.act(obs_at(S1))
    assert agent.log()["simulations"] == 180
    assert agent.log()["decisions"] == 2


def test_pure_mc_finds_the_optimal_route_in_a_real_episode():
    cost, reached = run_episode(GridWorld("map1_corridors"), make_pure_mc())
    assert reached and cost == 12.0


def test_pure_mc_recovers_from_a_blocked_route_and_remembers_it():
    env, agent = GridWorld("map1_corridors"), make_pure_mc()
    assert run_episode(env, agent) == (12.0, True)            # Phase 1: through A
    env.set_door("A", False)                                  # the change (between episodes)
    assert run_episode(env, agent) == (28.0, True)            # 5 out, 5 back, 18 around
    assert agent.log()["belief_changes"] == 1
    assert run_episode(env, agent) == (18.0, True)            # remembered: straight around


def test_pure_mc_is_reproducible_with_the_same_seed():
    def actions(seed):
        env, agent = GridWorld("map1_corridors", slip_prob=0.1, seed=1), make_pure_mc(slip_prob=0.1, seed=seed)
        obs = env.reset()
        agent.reset(obs)
        out = []
        for _ in range(10):
            out.append(agent.act(obs))
            tr = env.step(out[-1])
            agent.observe(tr)
            obs = tr.observation
        return out
    assert actions(3) == actions(3)


@pytest.mark.parametrize("bad", [{"n_simulations": 0}, {"epsilon": -0.1}, {"epsilon": 1.5},
                                 {"max_rollout_steps": -1}])
def test_pure_mc_rejects_bad_settings(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        make_pure_mc(**bad)


def test_pure_mc_estimates_include_the_first_move_cost():
    # Next to G, no slips, greedy rollouts: "right" costs exactly 1 move, "left" 1 + 2 back.
    agent = make_pure_mc(epsilon=0.0, n_simulations=20)
    agent.reset(obs_at(S1))
    assert agent.act(obs_at((7, 12))) == "right"
    assert agent.last_estimates == {"left": 3.0, "right": 1.0}


def test_pure_mc_learns_from_the_last_observation_of_an_episode():
    # A door seen only in the final transition (act is not called again) must still be noticed.
    from agents.base import Transition
    agent = make_pure_mc()
    agent.reset(obs_at(S1))
    tr = Transition(prev_cell=(7, 5), action="right", new_cell=NEXT_TO_A, cost=1.0, blocked=None,
                    slipped=False, observation=obs_at(NEXT_TO_A, {"A": False}), done=True)
    agent.observe(tr)
    assert agent.belief.doors()["A"] is False


# ---------- step 4: MCTS with UCT ----------

def make_mcts(map_name="map1_corridors", doors=None, slip_prob=0.0, **params):
    map_data = load_map(map_name)
    doors = file_doors(map_data) if doors is None else doors
    params = {"n_simulations": 200, "epsilon": 0.2, "max_rollout_steps": 100, "c": 10.0, "seed": 0,
              **params}
    return MCTSAgent(map_data, doors, slip_prob, 1.0, 1.0, **params)


@pytest.mark.parametrize("mean_cost, n, n_parent, expected", [
    (14.0, 1, 2, -5.67),      # hand trace, simulation 3: Right
    (8.0, 1, 2, 0.33),        # hand trace, simulation 3: Down
    (10.67, 3, 7, -2.61),     # hand trace, simulation 8: Right
    (8.0, 4, 7, -1.03),       # hand trace, simulation 8: Down
])
def test_uct_score_matches_the_hand_trace(mean_cost, n, n_parent, expected):
    assert uct_score(mean_cost, n, n_parent, c=10.0) == pytest.approx(expected, abs=0.01)


def test_uct_score_without_exploration_is_minus_the_mean_cost():
    assert uct_score(12.5, 3, 10, c=0.0) == -12.5


def test_mcts_is_an_agent_with_a_name():
    agent = make_mcts()
    assert isinstance(agent, Agent)
    assert agent.name == "mcts"


def test_mcts_takes_the_shortest_route_direction():
    agent = make_mcts()
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(S1)) == "right"


def test_mcts_turns_back_after_seeing_door_a_closed():
    agent = make_mcts()                                       # believes A open
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(NEXT_TO_A, {"A": False})) == "left"
    assert agent.belief.doors()["A"] is False


def test_mcts_root_visits_add_up_to_the_simulations_and_favour_the_best_move():
    agent = make_mcts(n_simulations=500)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    visits = agent.last_visits
    assert set(visits) == {"up", "down", "right"}             # left is a wall
    assert sum(visits.values()) == 500
    assert visits["right"] > visits["up"] + visits["down"]    # most effort on the best move
    assert agent.last_estimates["right"] < agent.last_estimates["up"]


def test_mcts_tree_estimate_beats_pure_mc_when_playouts_are_random():
    # With purely random playouts (epsilon = 1) pure Monte Carlo averages random walks after its
    # first move. MCTS plans the later moves with its tree, so its estimate for the best move is
    # much closer to the true cost 12. (The hand-traced point of the tree.)
    mcts, pure = make_mcts(epsilon=1.0, n_simulations=3000), make_pure_mc(epsilon=1.0, n_simulations=3000)
    for agent in (mcts, pure):
        agent.reset(obs_at(S1))
        assert agent.act(obs_at(S1)) == "right"
    assert mcts.last_estimates["right"] < pure.last_estimates["right"] - 10.0


def test_mcts_counts_simulations_and_tree_nodes():
    agent = make_mcts(n_simulations=150)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    log = agent.log()
    assert log["simulations"] == 150 and log["decisions"] == 1
    assert 1 < log["tree_nodes"] <= 151                       # the root + at most one per simulation


def test_mcts_finds_the_optimal_route_in_a_real_episode():
    cost, reached = run_episode(GridWorld("map1_corridors"), make_mcts())
    assert reached and cost == 12.0


def test_mcts_recovers_from_a_blocked_route_and_remembers_it():
    env, agent = GridWorld("map1_corridors"), make_mcts()
    assert run_episode(env, agent) == (12.0, True)
    env.set_door("A", False)
    assert run_episode(env, agent) == (28.0, True)            # 5 out, 5 back, 18 around
    assert agent.log()["belief_changes"] == 1
    assert run_episode(env, agent) == (18.0, True)


def test_mcts_with_slips_still_reaches_the_goal():
    env, agent = GridWorld("map1_corridors", slip_prob=0.1, seed=2), make_mcts(slip_prob=0.1)
    cost, reached = run_episode(env, agent)
    assert reached and cost >= 12.0


def test_mcts_is_reproducible_with_the_same_seed():
    def actions(seed):
        env, agent = GridWorld("map1_corridors", slip_prob=0.1, seed=1), make_mcts(slip_prob=0.1, seed=seed)
        obs = env.reset()
        agent.reset(obs)
        out = []
        for _ in range(10):
            out.append(agent.act(obs))
            tr = env.step(out[-1])
            agent.observe(tr)
            obs = tr.observation
        return out, agent.last_visits
    assert actions(3) == actions(3)


@pytest.mark.parametrize("bad", [{"c": -1.0}, {"n_simulations": 0}, {"epsilon": 2.0}])
def test_mcts_rejects_bad_settings(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        make_mcts(**bad)


def test_mcts_estimates_next_to_the_goal():
    # No slips, greedy playouts. "right" reaches the goal, which ends the simulation, so every
    # sample costs exactly 1 (checks that step costs are added and the goal is terminal).
    # "left" is in the tree after the first step, where UCT also tries exploring moves, so its
    # average is above the optimal 3 and comes down as UCT stops exploring with more simulations.
    def estimates(n):
        agent = make_mcts(epsilon=0.0, n_simulations=n)
        agent.reset(obs_at(S1))
        assert agent.act(obs_at((7, 12))) == "right"
        return agent.last_estimates
    few, many = estimates(50), estimates(5000)
    assert few["right"] == many["right"] == 1.0
    assert 3.0 <= many["left"] < few["left"]


# ---------- step 5: tree reuse ----------

def step(agent, prev, action, new, doors=None, done=False):
    """Tell the agent the result of a real move (a Transition built by hand)."""
    from agents.base import Transition
    agent.observe(Transition(prev_cell=prev, action=action, new_cell=new, cost=1.0, blocked=None,
                             slipped=False, observation=obs_at(new, doors), done=done))


def test_mcts_keeps_the_branch_where_the_robot_landed():
    agent = make_mcts(n_simulations=300)
    agent.reset(obs_at(S1))
    assert agent.act(obs_at(S1)) == "right"
    step(agent, S1, "right", (7, 2))
    agent.act(obs_at((7, 2)))
    assert agent.log()["tree_reuses"] == 1
    assert sum(agent.last_visits.values()) > 300        # old visits from the kept branch + 300 new


def test_mcts_without_reuse_starts_every_move_from_scratch():
    agent = make_mcts(n_simulations=300, reuse_tree=False)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    step(agent, S1, "right", (7, 2))
    agent.act(obs_at((7, 2)))
    assert agent.log()["tree_reuses"] == 0
    assert sum(agent.last_visits.values()) == 300


def test_mcts_throws_the_tree_away_after_a_surprise():
    agent = make_mcts(n_simulations=300)
    agent.reset(obs_at(S1))
    agent.act(obs_at((7, 5)))
    step(agent, (7, 5), "right", NEXT_TO_A, doors={"A": False})   # the robot sees A closed
    assert agent.act(obs_at(NEXT_TO_A, {"A": False})) == "left"
    assert agent.log()["tree_reuses"] == 0                      # old tree planned through A
    assert sum(agent.last_visits.values()) == 300


def test_mcts_starts_each_episode_with_a_new_tree():
    agent = make_mcts(n_simulations=300)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    agent.reset(obs_at(S1))                                     # next episode
    agent.act(obs_at(S1))
    assert agent.log()["tree_reuses"] == 0
    assert sum(agent.last_visits.values()) == 300


def test_mcts_builds_a_new_tree_when_the_landing_cell_is_not_in_it():
    # Without slips in the belief, "right" from S always lands on (7, 2) in the tree. A real slip
    # up to (6, 1) has no branch in the tree, so there is nothing to keep.
    agent = make_mcts(n_simulations=300)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    step(agent, S1, "right", (6, 1))
    agent.act(obs_at((6, 1)))
    assert agent.log()["tree_reuses"] == 0
    assert sum(agent.last_visits.values()) == 300


def test_mcts_reuse_ignores_a_tree_for_another_cell():
    # Safety: if act() is called for a cell that is not the kept root, the old tree is not used.
    agent = make_mcts(n_simulations=300)
    agent.reset(obs_at(S1))
    agent.act(obs_at(S1))
    step(agent, S1, "right", (7, 2))
    agent.act(obs_at((7, 9)))
    assert agent.log()["tree_reuses"] == 0


def test_mcts_with_reuse_still_finds_the_routes_of_the_door_a_test():
    env, agent = GridWorld("map1_corridors"), make_mcts(reuse_tree=True)
    assert run_episode(env, agent) == (12.0, True)
    env.set_door("A", False)
    assert run_episode(env, agent) == (28.0, True)
    assert run_episode(env, agent) == (18.0, True)
    assert agent.log()["tree_reuses"] > 0


def test_mcts_act_alone_also_notices_a_surprise_and_honours_reuse_off():
    # Back-up guards in act(), for a call without observe() in between.
    agent = make_mcts(n_simulations=200)
    agent.reset(obs_at(S1))
    agent.act(obs_at(NEXT_TO_A))                                  # door A not in view (artificial)
    assert agent.act(obs_at(NEXT_TO_A, {"A": False})) == "left"   # surprise seen in act itself
    assert agent.log()["tree_reuses"] == 0
    off = make_mcts(n_simulations=200, reuse_tree=False)
    off.reset(obs_at(S1))
    off.act(obs_at(S1))
    off.act(obs_at(S1))
    assert off.log()["tree_reuses"] == 0


# ---------- step 6: more simulations bring MCTS to the oracle ----------
# Excess cost = trip cost - oracle cost (fewest moves on the TRUE map, experiments/oracle.py).
# Setting: no slips and a correct belief, so the oracle is exactly reachable and every bit of
# excess is a search mistake. Every seed is a different random stream for the agent.

from experiments.oracle import oracle_cost   # noqa: E402  (read-only use of the shared oracle)

SEEDS = range(10)


def excess_costs(map_name, n_simulations, seeds=SEEDS, **params):
    """Excess cost of one real episode per seed, for MCTS with n_simulations per move."""
    out = []
    for seed in seeds:
        env = GridWorld(map_name)
        agent = make_mcts(map_name, n_simulations=n_simulations, seed=seed, **params)
        cost, reached = run_episode(env, agent)
        assert reached
        out.append(cost - oracle_cost(env.map_data, env.door_states()))
    return out


@pytest.mark.parametrize("map_name", MAPS)
def test_mcts_reaches_the_oracle_with_enough_simulations(map_name):
    few, many = excess_costs(map_name, 4), excess_costs(map_name, 128)
    assert min(few) >= 0 and min(many) >= 0                   # nobody beats the oracle
    assert sum(few) > 0                                       # 4 simulations make mistakes ...
    assert many == [0.0] * len(SEEDS)                         # ... 128 make none, on every seed


def test_the_tree_alone_reaches_the_oracle_with_random_playouts():
    """epsilon=1: playouts are random walks and know nothing about the map, so all the skill comes
    from the tree. C=100 because random playouts cost about 100 (the max_rollout_steps cap)."""
    few, many = excess_costs("map1_corridors", 32, epsilon=1.0, c=100.0), \
        excess_costs("map1_corridors", 512, epsilon=1.0, c=100.0)
    assert sum(few) > 0
    assert many == [0.0] * len(SEEDS)


def test_too_small_c_for_the_playout_costs_gets_stuck():
    """The reason C must be tuned: with random playouts (cost ~100) and C=10, the first path to
    G found in the tree (cost ~25) looks so much better that the bonus C*sqrt(ln N / n) never
    makes UCT try the other moves again, so more simulations do not help."""
    seeds = range(4)
    at_512 = excess_costs("map1_corridors", 512, seeds, epsilon=1.0, c=10.0)
    at_2048 = excess_costs("map1_corridors", 2048, seeds, epsilon=1.0, c=10.0)
    assert sum(at_2048) > 0
    assert at_2048 == at_512                                  # 4x the simulations, same trips


# ---------- step 9: registered in the shared runner (experiments/registry.py) ----------

from experiments.registry import RunEnv, make_agent  # noqa: E402
from experiments.runner import run_single            # noqa: E402
from sim.schedules import load_schedule              # noqa: E402
from pathlib import Path                              # noqa: E402

SCHEDULES = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "schedules"


@pytest.mark.parametrize("name, cls", [("mcts", MCTSAgent), ("pure_mc", PureMonteCarloAgent)])
def test_registry_builds_the_agent_from_the_run_env(name, cls):
    """The BeliefMap gets the RunEnv's Phase-1 doors and move model; the run's agent seed is used.
    (Edited by Vaenkatakrishnan Srinivasan, 2026-12-08: was built from the map file's doors and a
    slip_prob param.)"""
    map_data = load_map("map1_corridors")
    run_env = RunEnv({"A": False, "B": True, "C": True}, slip_prob=0.1, cost=2.0, penalty=0.5)
    agent = make_agent(name, {"n_simulations": 50}, seed=3, map_data=map_data, run_env=run_env)
    assert type(agent) is cls and agent.n_simulations == 50
    assert agent.belief.doors() == run_env.phase1_doors
    assert (agent.belief.slip_prob, agent.belief.cost, agent.belief.penalty) == (0.1, 2.0, 0.5)
    assert agent._rng.random() == np.random.default_rng(3).random()   # the run's agent seed is used


@pytest.mark.parametrize("name", ["mcts", "pure_mc"])
def test_registry_without_a_run_env_uses_the_map_file(name):
    """Direct make_agent calls with only a map (unit tests) get the map file's doors and 0 / 1 / 1."""
    map_data = load_map("map1_corridors")
    agent = make_agent(name, {"n_simulations": 50}, map_data=map_data)
    assert agent.belief.doors() == file_doors(map_data)
    assert (agent.belief.slip_prob, agent.belief.cost, agent.belief.penalty) == (0.0, 1.0, 1.0)


@pytest.mark.parametrize("key", ["slip_prob", "cost", "penalty"])
def test_registry_rejects_the_move_model_as_an_agent_param(key):
    with pytest.raises(ValueError, match="run settings"):
        make_agent("mcts", {key: 0.1}, map_data=load_map("map1_corridors"))


def test_registry_passes_the_mcts_parameters_and_needs_the_map():
    agent = make_agent("mcts", {"c": 1.0, "reuse_tree": False}, map_data=load_map("map2_offices"))
    assert agent.c == 1.0 and agent.reuse_tree is False
    with pytest.raises(ValueError):
        make_agent("mcts", {}, map_data=None)


@pytest.mark.parametrize("name", ["mcts", "pure_mc"])
def test_runner_runs_the_agent_from_the_phase1_doors(name):
    """map1 new_shortcut: A is closed in Phase 1 (schedule), open in the map file. The runner gives
    the agent the Phase-1 doors, so trip 1 already knows A is closed and is optimal (before the fix:
    trip 1 believed A open and cost 28 instead of 18).
    (Edited by Vaenkatakrishnan Srinivasan, 2026-12-08: expected [10, 0, 0] before the fix.)"""
    schedule = load_schedule(SCHEDULES / "map1_corridors_new_shortcut.json")
    result = run_single(schedule, name, {"n_simulations": 100}, seed=100,
                        phase1={"mode": "fixed", "episodes": 3}, phase2_episodes=2, max_extra=0)
    excess = [row["total_cost"] - row["oracle_cost"] for row in result.episodes]
    assert all(row["success"] for row in result.episodes)
    assert excess[:3] == [0.0, 0.0, 0.0]                      # Phase 1
    assert result.summary["phase1"]["episodes"] == 3
