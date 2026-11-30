"""Tests for the shared records in agents/base.py: ACTIONS, Observation, Transition."""

import dataclasses

import pytest

from agents.base import ACTIONS, Observation, Transition


def test_actions_fixed_order():
    assert ACTIONS == ("up", "down", "left", "right")


def test_observation_fields_in_order():
    names = [f.name for f in dataclasses.fields(Observation)]
    assert names == ["cell", "adjacent_doors", "at_goal"]


def test_transition_fields_in_order():
    names = [f.name for f in dataclasses.fields(Transition)]
    assert names == ["prev_cell", "action", "new_cell", "cost",
                     "blocked", "slipped", "observation", "done"]


def test_records_are_frozen():
    obs = Observation(cell=(7, 1), adjacent_doors={}, at_goal=False)
    tr = Transition(prev_cell=(7, 1), action="left", new_cell=(7, 1), cost=2.0,
                    blocked="wall", slipped=False, observation=obs, done=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.cell = (0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tr.cost = 0.0
