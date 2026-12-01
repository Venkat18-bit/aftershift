"""Behind-the-scenes views: one per agent class, chosen by settings.json -> agent.class.

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead); each member owns their own view.

To add a view for your agent (e.g. Member 1's LRTA*, Member 2's MCTS):
    1. write app/views/<yours>.py with a function  view(ctx)  (ctx: app.internals.ViewContext:
       the run, its agent_log.npz, the agent's name and colour, the selected episode and range);
       show only what your agent's log() actually saves;
    2. add one line to VIEWS below, e.g.  "LRTAAgent": lrta.view.
Any agent without its own view gets the generic view: every logged key and every per-episode
counter, so nothing logged is ever hidden.
"""

from app.views import adp, generic

VIEWS = {
    "ADPAgent": adp.view,
}


def view_for(agent_class):
    """The view function for an agent class (settings.json -> agent.class)."""
    return VIEWS.get(agent_class, generic.view)
