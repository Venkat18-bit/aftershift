"""Tests for the shared state keys (agents/state_keys.py), used by ADP and Q-learning."""

from agents.base import Observation
from agents.state_keys import StateKeys


def obs(cell, doors):
    return Observation(cell=cell, adjacent_doors=doors, at_goal=False)


def test_plain_key_is_cell_and_adjacent_doors_only():
    keys = StateKeys()
    keys.see(obs((1, 1), {"C": True}))
    assert keys.key(obs((2, 2), {"A": False})) == ((2, 2), (("A", False),))   # C is not visible: left out
    assert keys.key(obs((3, 3), {})) == ((3, 3), ())


def test_door_memory_key_lists_every_seen_door_sorted_by_id():
    keys = StateKeys(door_memory=True)
    keys.see(obs((1, 1), {"C": True}))
    s, _ = keys.see(obs((2, 2), {"A": False}))
    assert list(keys.memory) == ["C", "A"]                      # memory keeps first-seen order ...
    assert s == ((2, 2), (("A", False), ("C", True)))           # ... the key is sorted
    assert keys.key(obs((3, 3), {})) == ((3, 3), (("A", False), ("C", True)))  # remembered, not visible


def test_change_is_reported_only_for_a_door_seen_before_in_the_other_status():
    keys = StateKeys()
    assert keys.see(obs((1, 1), {"A": True}))[1] is False       # first sighting: not a change
    assert keys.see(obs((1, 1), {"A": True}))[1] is False       # same status
    assert keys.see(obs((1, 1), {"A": False}))[1] is True       # differs from memory


def test_key_does_not_change_the_memory_and_memory_is_a_copy():
    keys = StateKeys(door_memory=True)
    keys.key(obs((1, 1), {"A": True}))                          # key() only reads
    assert keys.memory == {}
    keys.see(obs((1, 1), {"A": True}))
    keys.memory["A"] = False                                    # editing the copy changes nothing
    assert keys.memory == {"A": True}
