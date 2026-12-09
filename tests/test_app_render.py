"""Tests for app/render.py: colours, the grid panel, the episode-cost graph and the CI bars.
They check what the figures must show (not pixels)."""

import numpy as np
import pytest
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from analysis.plots import PALETTE
from app.data import index_experiment, load_replay_run
from app.render import (DOOR_CLOSED_COLOR, WALL_COLOR, close, counters_text, draw_ci_bars,
                        draw_counter_panels, draw_episode_costs, draw_grid, draw_step_strip,
                        grid_legend, rgb_image, status_text, styles_for, tint, wrap_name)
from app.replay import episode_costs, frame, grid_codes
from tests.app_fakes import DEFAULT_EPISODE, MAP, write_experiment, write_run

SCEN = f"{MAP}_blocked_route"
GOAL_EPISODE = [(4, 10, "down", 5, 10, "", "", False, 1.0),
                (5, 10, "down", 6, 10, "", "B=1", True, 1.0)]


@pytest.fixture
def run(tmp_path):
    exp = tmp_path / "exp"
    rows = [write_run(exp, "a", 0, tau=2, episodes=[DEFAULT_EPISODE, DEFAULT_EPISODE,
                                                     GOAL_EPISODE, DEFAULT_EPISODE])]
    idx = index_experiment(write_experiment(exp, rows, labels=["a"]))
    return load_replay_run(idx.run(SCEN, "a", 0).run_dir)


def texts(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts]


# ---------- colours ----------

def test_colour_follows_the_agent_not_the_selection():
    agents = ["p", "d", "r", "q"]
    full = styles_for(agents, agents)
    subset = styles_for(agents, ["q", "d"])
    assert full["q"][0] == subset["q"][0] == PALETTE[3]
    assert full["d"][0] == subset["d"][0] == PALETTE[1]


def test_more_than_eight_agents_never_get_an_invented_colour():
    agents = [f"a{i}" for i in range(13)]              # like tune_dev: in no family
    s = styles_for(agents, ["a12", "a3"])              # no fixed colours: follow the selection
    assert [s["a12"][0], s["a3"][0]] == PALETTE[:2]
    with pytest.raises(ValueError, match="palette has 8"):
        styles_for(agents, agents[:9])


TWELVE = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain", "astar_replan",
          "lrta_manhattan", "lrta_zero", "lss_lrta_k10", "lss_lrta_k30", "lss_lrta_k100", "mcts",
          "pure_mc"]


def test_all_twelve_agents_have_fixed_distinct_styles():
    full = styles_for(TWELVE, TWELVE)
    assert len({c for c, _, _ in full.values()}) == 12          # 12 colours
    assert len({m for _, m, _ in full.values()}) == 12          # 12 markers
    subset = styles_for(TWELVE, ["mcts", "adp_plain"])          # a filter never repaints
    assert subset["mcts"] == full["mcts"] and subset["adp_plain"] == full["adp_plain"]


def test_tint_and_image_colours(run):
    assert tint("#ff0000", 0.0) == (1.0, 1.0, 1.0) and tint("#ff0000", 1.0) == (1.0, 0.0, 0.0)
    f = frame(run, 0, 1)                               # after the change: A and B closed
    img = rgb_image(grid_codes(run.map, f.doors, f.route, f.robot), PALETTE[0])
    assert tuple(img[10, 12]) == to_rgb(DOOR_CLOSED_COLOR)      # door A, red
    assert tuple(img[0, 0]) == to_rgb(WALL_COLOR)
    assert tuple(img[5, 10]) == pytest.approx(tint(PALETTE[0]))  # robot cell painted as route
    assert tuple(img[1, 1]) == (1.0, 1.0, 1.0)                  # untouched floor


# ---------- the grid panel ----------

def test_grid_panel_shows_letters_and_robot_only(run):
    f = frame(run, -2, 3)                              # the door bump, end of a timed-out episode
    fig = draw_grid(run.map, f, grid_codes(run.map, f.doors, f.route, f.robot), PALETTE[0])
    ax = fig.axes[0]
    assert {"S", "G", "A", "B"} <= set(texts(fig))
    robots = [p for p in ax.patches if isinstance(p, Circle)]
    assert len(robots) == 1 and robots[0].center == (10, 6)     # (col, row) of cell (6, 10)
    assert ax.get_title(loc="left") == "" and ax.get_xlabel() == ""   # text is in the card
    close(fig)


def test_counter_and_status_texts_for_the_card(run):
    f = frame(run, -2, 3)
    assert counters_text(f) == "cost 4 · 3 steps · blocked 1 (wall 0, door 1)"
    assert status_text(f) == "timed out after 3 steps"
    assert status_text(frame(run, 0, 9)) == "reached goal in 2 steps"
    assert status_text(frame(run, -2, 1)) == "step 1 of 3"
    missing = frame(run, 5, 0)
    assert counters_text(missing) == "no episode here"
    fig = draw_grid(run.map, missing, grid_codes(run.map, {}), PALETTE[0])
    assert not [p for p in fig.axes[0].patches if isinstance(p, Circle)]   # no robot drawn
    close(fig)


def test_grid_legend_has_three_columns():
    fig = grid_legend()
    legend = fig.axes[0].get_legend()
    assert legend._ncols == 3 and len(legend.get_texts()) == 5
    close(fig)


# ---------- the episode-cost graph ----------

def test_episode_costs_marks_timeouts_change_and_current_episode(run):
    styles = styles_for(["a"], ["a"])
    fig = draw_episode_costs({"a": episode_costs(run, -2, 1)}, styles, k_current=0)
    ax = fig.axes[0]
    xs = [line for line in ax.lines if line.get_marker() == "x"]
    assert len(xs) == 1 and list(xs[0].get_xdata()) == [-2, -1, 1]   # the 3 timed-out episodes
    # The current-episode dot: a lone large marker (the agent's line carries small sparse markers).
    current = [line for line in ax.lines if line.get_marker() == "o"
               and line.get_linestyle() == "None" and line.get_markersize() == 8]
    assert len(current) == 1 and list(current[0].get_xdata()) == [0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "timed out at the step limit: cost is a lower bound" in labels
    assert ax.get_yscale() == "linear"                 # costs 4-6 and oracle 6: small span
    change = next(t for t in ax.texts if t.get_text() == "change")
    assert change.get_ha() == "right"                  # left of the line, never across it
    close(fig)


def test_episode_costs_log_scale_for_a_wide_span():
    styles = styles_for(["a"], ["a"])
    series = {"a": (np.array([-1, 0, 1]), np.array([12.0, 904.0, 14.0]),
                    np.array([12.0, 14.0, 14.0]), np.array([True, False, True]))}
    fig = draw_episode_costs(series, styles, k_current=0)
    assert fig.axes[0].get_yscale() == "log"
    close(fig)


# ---------- bars with CIs ----------

def test_ci_bars_lower_bound_distinct_and_not_recovered():
    styles = styles_for(["p", "d", "q"], ["p", "d", "q"])
    rows = [{"agent": "p", "mean": 5.0, "lo": 5.0, "hi": 5.0, "n_distinct": 4, "n_seeds": 10,
             "n_not_recovered": 0, "lower_bound": True},
            {"agent": "d", "mean": 2.0, "lo": 1.5, "hi": 2.5, "n_distinct": 2, "n_seeds": 10,
             "n_not_recovered": 3, "lower_bound": False},
            {"agent": "q", "mean": None, "lo": None, "hi": None, "n_distinct": 0, "n_seeds": 10,
             "n_not_recovered": 10, "lower_bound": False}]
    fig = draw_ci_bars(rows, styles, "recovery (b) episodes")
    ax = fig.axes[0]
    t = texts(fig)
    # One text per agent row, in the column right of the bars: value, d, NR k/n.
    assert t == ["5 · d=4", "2 · d=2 · NR 3/10 →", "NR 10/10 →"]
    assert ax.patches[0].get_hatch() == "////"          # plain ADP's lower bound
    assert [tick.get_text() for tick in ax.get_yticklabels()] == ["p", "d", "q"]
    legend = [x.get_text() for x in fig.legends[0].get_texts()]
    assert "interval: 95% t-CI" in legend
    assert any(x.startswith("NR k/n") for x in legend)
    close(fig)


def test_counter_panels_one_quantity_per_panel():
    ks = np.arange(-2, 2)
    panels = [{"title": "runs", "kind": "bar", "values": [1, 1, 2, 5], "part": [0, 0, 1, 0],
               "part_label": "triggered"},
              {"title": "N(s,a)", "kind": "line", "values": [1, 2, 2, 3], "lo": [1, 1, 1, 1],
               "hi": [1, 3, 3, 5], "band_label": "min to max"}]
    fig = draw_counter_panels(ks, panels, PALETTE[0], k_current=0)
    assert len(fig.axes) == 2                              # small multiples, no twin axes
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["runs", "N(s,a)"]
    assert len(fig.axes[0].patches) == 8                   # 4 bars + 4 triggered overlays
    assert len(fig.axes[0].lines) == 2                     # only the change and current lines
    level = [line for line in fig.axes[1].lines if line.get_linestyle() == "-"
             and len(line.get_xdata()) == 4]
    assert len(level) == 1                                 # the level IS drawn (no legend label)
    close(fig)


def test_level_panel_without_band_is_drawn_and_log_scale_applies():
    fig = draw_counter_panels(np.arange(3), [{"title": "states", "kind": "line",
                                              "values": [5, 6, 8], "log": True}], PALETTE[0], 0)
    ax = fig.axes[0]
    assert ax.get_yscale() == "log" and ax.get_legend() is None
    assert any(list(line.get_ydata()) == [5, 6, 8] for line in ax.lines)
    close(fig)


def test_step_strip():
    fig = draw_step_strip(np.array([False, True, False, True]), PALETTE[0], "ran at 2 of 4")
    assert fig.axes[0].get_title(loc="left") == "ran at 2 of 4"
    close(fig)


def test_wrap_name_breaks_before_the_parameter():
    assert wrap_name("recency ADP (λ = 0.95)") == "recency ADP\n(λ = 0.95)"
    assert wrap_name("door-memory ADP") == "door-memory\nADP"
    assert wrap_name("lss_10") == "lss_10"


def test_ci_bars_without_interval_and_log_scale():
    styles = styles_for(["p"], ["p"])
    rows = [{"agent": "p", "mean": 1.3e-5, "lo": 1.2e-5, "hi": 1.5e-5, "n_distinct": 10,
             "n_seeds": 10, "n_not_recovered": 0, "lower_bound": False}]
    fig = draw_ci_bars(rows, styles, "seconds per step", log=True,
                       interval_label="range of the 10 seeds' medians")
    assert fig.axes[0].get_xscale() == "log"
    assert "interval: range of the 10 seeds' medians" in [
        x.get_text() for x in fig.legends[0].get_texts()]
    assert not fig.axes[0].patches                     # log scale: a dot, never a bar
    assert any(line.get_marker() == "o" for line in fig.axes[0].lines)
    close(fig)


def test_ci_bars_with_no_values_have_no_meaningless_axis():
    styles = styles_for(["p"], ["p"])
    rows = [{"agent": "p", "mean": None, "lo": None, "hi": None, "n_distinct": 0, "n_seeds": 10,
             "n_not_recovered": 10, "lower_bound": False}]
    fig = draw_ci_bars(rows, styles, "episodes")
    ax = fig.axes[0]
    assert list(ax.get_xticks()) == [] and ax.get_xlabel() == "no values: no seed recovered"
    close(fig)
