"""Headless smoke tests of the Streamlit dashboard (streamlit.testing.v1.AppTest, no browser).

They run app/dashboard.py on the committed core_eval results, so they check the real default view.
Skipped if results/core_eval is not there (e.g. a fresh clone without results).
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = REPO_ROOT / "app" / "dashboard.py"
pytestmark = pytest.mark.skipif(not (REPO_ROOT / "results" / "core_eval" / "summary.csv").exists(),
                                reason="results/core_eval not available")


def by_key(elements, key):
    return next(e for e in elements if e.key == key)


@pytest.fixture
def app():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_default_view_is_map2_blocked_route_seed0_at_the_change(app):
    assert by_key(app.selectbox, "experiment").value == "core_eval"
    assert by_key(app.selectbox, "replay_scenario").value == "map2_offices_blocked_route"
    assert by_key(app.selectbox, "replay_seed").value == 0
    assert by_key(app.multiselect, "replay_agents").value == [
        "adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain"]
    assert by_key(app.slider, "replay_k").value == 0
    assert by_key(app.slider, "replay_t").value == 0
    assert "Phase-2 episode 0" in " ".join(m.value for m in app.markdown)


def test_header_shows_the_storyline_read_from_the_notes(app):
    from app.story import NOTES, read_text, storyline_message
    message = storyline_message(read_text(NOTES))
    assert message and f"**{message}**" in [m.value for m in app.markdown]
    assert app.title[0].value == "Replay"


def test_buttons_are_icons_with_tooltips(app):
    for name in ("jump", "back", "play", "fwd", "end"):
        button = by_key(app.button, f"replay_{name}")
        assert button.label == "" and button.help, name


def test_step_and_jump_buttons_move_the_shared_timeline(app):
    by_key(app.button, "replay_fwd").click().run()
    by_key(app.button, "replay_fwd").click().run()
    assert by_key(app.slider, "replay_t").value == 2
    by_key(app.button, "replay_end").click().run()
    assert by_key(app.slider, "replay_t").value == 900      # plain ADP's timed-out episode
    by_key(app.slider, "replay_k").set_value(-3).run()
    assert by_key(app.slider, "replay_t").value == 0        # a new episode starts at step 0
    by_key(app.button, "replay_jump").click().run()
    assert (by_key(app.slider, "replay_k").value, by_key(app.slider, "replay_t").value) == (0, 0)
    assert not app.exception


def test_timing_experiment_explains_that_it_cannot_be_replayed(app):
    by_key(app.selectbox, "experiment").set_value("core_eval_timing").run()
    assert not app.exception
    assert any("cannot be replayed" in i.value for i in app.info)
