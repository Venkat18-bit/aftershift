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
def overview():
    """The landing page (the dashboard's default page)."""
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def app(overview):
    """The Replay page."""
    overview.switch_page("pages/replay.py").run()
    assert not overview.exception, overview.exception
    return overview


def test_overview_is_the_landing_page_with_cards_from_the_csvs(overview):
    assert overview.title[0].value == "Overview"
    values = [m.value for m in overview.metric]
    assert values == ["13–27", "1 of 3", "30 / 30", "2.9–4.4×"]
    text = " ".join(m.value for m in overview.markdown)
    assert "**Research question.** When a previously reliable route" in text
    assert "**The model helps.**" in text and "Equal episodes, not equal computation" in text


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


def finishing(app):
    return next(m.value for m in app.markdown if m.value.startswith("**Finishing order:**"))


def test_race_view_finishing_order_and_counters_match_the_logs(app):
    assert "nobody has reached the goal yet" in finishing(app)
    assert "run episode 214" in " ".join(m.value for m in app.markdown)   # shown once, above
    by_key(app.button, "replay_end").click().run()
    assert finishing(app) == (
        "**Finishing order:** 1. recency ADP (λ = 0.95) — 186 steps · "
        "2. Q-learning (α = 1.0) — 379 steps · 3. door-memory ADP — 507 steps · "
        "timed out: plain ADP (900)")
    cost = {m.value for m in app.metric if m.label == "Cost"}
    assert cost == {"904", "652", "190", "498"}        # the logged episode totals (Step 1)


def test_layout_switch_defaults_to_one_row_and_keeps_the_cards(app):
    assert by_key(app.radio, "replay_layout").value == "one row"
    texts = [m.value for m in app.markdown]
    assert any(t.startswith("**plain ADP**") and ":gray-badge[" in t for t in texts)
    by_key(app.button, "replay_end").click().run()
    assert any(t.startswith("**plain ADP**") and ":red-badge[:material/timer_off: timed out]" in t
               for t in (m.value for m in app.markdown))
    by_key(app.radio, "replay_layout").set_value("2 per row").run()
    assert not app.exception
    assert {m.value for m in app.metric if m.label == "Cost"} == {"904", "652", "190", "498"}


def test_behind_the_scenes_shows_the_logged_adp_counters(overview):
    at = overview.switch_page("pages/behind.py").run()
    assert not at.exception, at.exception
    assert by_key(at.selectbox, "behind_agent").value == "adp_plain"
    metrics = {m.label: m.value for m in at.metric}
    # plain ADP, map 2 blocked route, seed 0, the change episode (checked against the npz)
    assert metrics["Value-iteration runs"] == "181" and metrics["Triggered runs"] == "1"
    assert metrics["Sweeps"] == "11797"
    assert any("What is and isn't logged" in i.value for i in at.info)
    by_key(at.selectbox, "behind_agent").set_value("qlearning_plain").run()
    assert not at.exception
    assert any("no dedicated view yet" in i.value for i in at.info)


def test_comparison_page_defaults_and_latency(overview):
    at = overview.switch_page("pages/comparison.py").run()
    assert not at.exception, at.exception
    assert by_key(at.selectbox, "cmp_scenario").value == "map2_offices_blocked_route"
    assert by_key(at.selectbox, "cmp_metric").value == "recovery_episodes.0.10"
    assert len(at.dataframe) == 1
    badges = " ".join(m.value for m in at.markdown)
    assert badges.count("not tested yet") == 2                    # H2 and H5
    by_key(at.selectbox, "cmp_metric").set_value("latency.median").run()
    assert not at.exception
    assert any("Why no t-interval for latency" in m.value for m in at.markdown)


def test_member_page_shows_member3_vs_qlearning_and_teammates_not_run_yet(overview):
    at = overview.switch_page("pages/member.py").run()
    assert not at.exception, at.exception
    assert by_key(at.selectbox, "member_family").value == "member3"   # the first family that ran
    text = " ".join(m.value for m in at.markdown)
    assert "base: **qlearning_plain**" in text
    assert "**H3 holds on 1 of 3 blocked-route maps (map2_offices).**" in text
    assert len(at.dataframe) >= 4                    # metrics, paired, H3, H4
    assert by_key(at.slider, "member_member3_k").value == 0          # its own replay timeline
    by_key(at.selectbox, "member_family").set_value("member1").run()
    assert not at.exception
    assert any(i.value.startswith("not run yet: no runs of lrta, lss_lrta") for i in at.info)
    assert "not tested yet" in " ".join(m.value for m in at.markdown)  # H1
    by_key(at.selectbox, "member_family").set_value("member2").run()
    assert any("no hypothesis of their own" in c.value for c in at.caption)


def test_results_page_shows_every_figure_with_its_caption(overview):
    at = overview.switch_page("pages/results.py").run()
    assert not at.exception, at.exception
    text = [m.value for m in at.markdown]
    assert sum(t.startswith("**Figure ") for t in text) == 8          # 8 figures, all captioned
    assert any(t.startswith("**Figure 4.** Recovery at θ = 10%") for t in text)
    assert any("H3 holds on 1 of 3" in t for t in text)               # the Hypotheses tab
    assert len(at.dataframe) == 1                                     # the selected table
    by_key(at.segmented_control, "results_table").set_value("All statistics").run()
    by_key(at.multiselect, "stats_metric").set_value(["rel_excess"]).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 24                           # 6 scenarios x 4 agents


def test_timing_experiment_explains_that_it_cannot_be_replayed(app):
    by_key(app.selectbox, "experiment").set_value("core_eval_timing").run()
    assert not app.exception
    assert any("cannot be replayed" in i.value for i in app.info)
