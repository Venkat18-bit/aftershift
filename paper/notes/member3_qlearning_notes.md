# Member 3 notes: Q-learning baseline (agents/qlearning.py)

## Shared state representation (agents/state_keys.py)
**Equations:**
- Plain: s = (cell, statuses of the doors adjacent to the robot now).
- Door-memory: s = (cell, last-seen status of every door seen so far, sorted by door id).

Q-learning is the base comparison for active ADP, so the two must see the world in exactly the same
way: any difference in their results should come from the learning method, not from the state. The
state-key code that was written for ADP was therefore moved into one small class, StateKeys, that both
agents use. A plain state is the robot's cell plus the doors it can see now; a door-memory state adds
the last status in which the robot saw each door, kept across episodes. Moving the code did not change
ADP: episode costs and logged counts were identical before and after (30 episodes, both versions,
two maps).
