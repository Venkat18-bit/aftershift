"""State keys for the learning agents (ADP and Q-learning), built only from observations.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

Moved here from ADPAgent (agents/adp.py) so that ADP and its Q-learning baseline use exactly the same
state representation (team plan section 3, "Who knows what"; section 4: "same state representation"):

    plain:        s = (cell, statuses of the doors adjacent to the robot now)
    door-memory:  s = (cell, last-seen status of EVERY door seen so far, sorted by door id)

The keys are tuples, so they can be dictionary keys. They never use the map, the goal or doors the
robot cannot see now (except, for door-memory, what it saw earlier itself).
"""


class StateKeys:
    """Builds state keys from observations, and keeps the door memory.

    The memory (door_id -> last-seen is_open) is updated from obs.adjacent_doors on every observation
    passed to remember()/see(), and is never cleared, so it carries across episodes and into Phase 2.
    It is kept in BOTH modes (only the door-memory key uses it), so either agent can detect
    "a door now differs from what was last seen".
    """

    def __init__(self, door_memory=False):
        self.door_memory = bool(door_memory)
        # door_id -> last-seen is_open. A dict keeps first-seen order; the door-memory key sorts it,
        # so the key does not depend on the order in which doors were seen.
        self._memory = {}

    def key(self, obs):
        """The state for an observation. Reads the door memory, never changes it."""
        if self.door_memory:
            return (obs.cell, tuple(sorted(self._memory.items())))
        return (obs.cell, tuple(obs.adjacent_doors.items()))  # GridWorld lists them sorted by id

    def remember(self, obs):
        """Update the door memory from what is visible now. Returns True if a remembered status
        changed (a door already in memory is now seen open/closed the other way)."""
        changed = False
        for door, is_open in obs.adjacent_doors.items():
            if door in self._memory and self._memory[door] != is_open:
                changed = True
            self._memory[door] = is_open
        return changed

    def see(self, obs):
        """Update the memory first, then build the key (so a door-memory key already contains the
        doors visible now). Returns (state, changed)."""
        changed = self.remember(obs)
        return self.key(obs), changed

    @property
    def memory(self):
        """door_id -> last-seen is_open (a copy, so callers cannot change the agent's memory)."""
        return dict(self._memory)
