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
    assert "**With the map, replanning recovers within about one episode.**" in text
    assert "**Without the map, the model helps.**" in text
    assert "Equal episodes, not equal computation" in text


def test_default_view_is_map2_blocked_route_seed0_at_the_change(app):
    assert by_key(app.selectbox, "experiment").value == "core_eval"
    assert by_key(app.selectbox, "replay_scenario").value == "map2_offices_blocked_route"
    assert by_key(app.selectbox, "replay_seed").value == 0
    # One representative per method (app.replay.DEFAULT_REPLAY), in config order; all 12 can be
    # added from the picker.
    picker = by_key(app.multiselect, "replay_agents")
    assert picker.value == ["adp_plain", "adp_recency_0.95", "qlearning_plain", "astar_replan",
                            "lss_lrta_k30", "mcts"]
    assert len(picker.options) == 12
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
    # Run episode 214 (tau) of each agent's episodes.csv, map 2 blocked route, seed 0: A* replanning
    # and MCTS 60 steps (a shared rank), LSS-LRTA* k=30 76, recency ADP 186, Q-learning 379,
    # plain ADP timed out at 900. Every selected agent is listed.
    assert finishing(app) == (
        "**Finishing order:** 1. A* replanning — 60 steps · 1. MCTS (UCT) — 60 steps · "
        "3. LSS-LRTA* (k = 30) — 76 steps · 4. recency ADP (λ = 0.95) — 186 steps · "
        "5. Q-learning (α = 1.0) — 379 steps · timed out: plain ADP (900)")
    cost = sorted(m.value for m in app.metric if m.label == "Cost")
    assert cost == sorted(COSTS_AT_CHANGE)              # the logged episode totals


def test_all_twelve_agents_race_together(app):
    picker = by_key(app.multiselect, "replay_agents")
    picker.set_value(list(picker.options)).run()
    by_key(app.button, "replay_end").click().run()
    assert not app.exception and not app.warning        # no "select fewer agents" any more
    line = finishing(app)
    # episodes.csv, run episode 214: A* replanning, LSS k=100, MCTS, pure MC 60 steps; LSS k=30
    # 76; LRTA* zero 78; LSS k=10 92; LRTA* grid 112; recency 186; Q 379; door-memory 507;
    # plain ADP timed out.
    assert line.count(" — ") == 11 and line.endswith("timed out: plain ADP (900)")
    assert line.startswith("**Finishing order:** 1. A* replanning — 60 steps · "
                           "1. LSS-LRTA* (k = 100) — 60 steps · 1. MCTS (UCT) — 60 steps · "
                           "1. pure Monte Carlo — 60 steps · 5. LSS-LRTA* (k = 30) — 76 steps")
    assert len([m for m in app.metric if m.label == "Cost"]) == 12


COSTS_AT_CHANGE = ["904", "190", "498", "60", "76", "60"]   # default agents, config order


def test_layout_switch_defaults_to_one_row_and_keeps_the_cards(app):
    assert by_key(app.radio, "replay_layout").value == "one row"
    texts = [m.value for m in app.markdown]
    assert any(t.startswith("**plain ADP**") and ":gray-badge[" in t for t in texts)
    by_key(app.button, "replay_end").click().run()
    assert any(t.startswith("**plain ADP**") and ":red-badge[:material/timer_off: timed out]" in t
               for t in (m.value for m in app.markdown))
    by_key(app.radio, "replay_layout").set_value("2 per row").run()
    assert not app.exception
    assert sorted(m.value for m in app.metric if m.label == "Cost") == sorted(COSTS_AT_CHANGE)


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


def test_member_page_shows_every_family_complete_against_its_base(overview):
    at = overview.switch_page("pages/member.py").run()
    assert not at.exception, at.exception
    assert by_key(at.selectbox, "member_family").value == "member1"   # the first family that ran
    bases = {"member1": "astar_replan", "member2": "pure_mc", "member3": "qlearning_plain"}
    for key, base in bases.items():
        by_key(at.selectbox, "member_family").set_value(key).run()
        assert not at.exception, (key, at.exception)
        text = " ".join(m.value for m in at.markdown)
        assert f":green-badge[runs complete] · base: **{base}**" in text, key
        assert not at.info and not at.warning, key            # nothing "not run yet"
        assert by_key(at.slider, f"member_{key}_k").value == 0   # its own replay timeline
        if key == "member3":
            assert "**H3 holds on 1 of 3 blocked-route maps (map2_offices).**" in text
            assert len(at.dataframe) >= 4                    # metrics, paired, H3, H4
        if key == "member1":                 # H1 tested: its verdict lines and both tables
            assert "not tested yet" not in text
            assert "**H1a: LSS-LRTA* (each k) needs fewer trips than LRTA*: holds in 8 of 9" in text
        if key == "member2":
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
    assert len(at.dataframe[0].value) == 72                           # 6 scenarios x 12 agents


def test_timing_experiment_explains_that_it_cannot_be_replayed(app):
    by_key(app.selectbox, "experiment").set_value("core_eval_timing").run()
    assert not app.exception
    assert any("cannot be replayed" in i.value for i in app.info)
