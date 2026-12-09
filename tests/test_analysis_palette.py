"""The 12-agent palette (analysis/plots.py), measured with analysis/palette_check.py.

The bars below are the measured values on 2026-12-09, kept as floors so a later colour change
cannot quietly make them worse. Member 1 (six shades of one hue) does NOT reach the usual
Delta E >= 15 between its closest pair (12.5); that is reported in the notes, and colour is
never the only cue: unique markers, dashed bases, a legend or axis label for every agent.
"""

import matplotlib
import pytest

from analysis.palette_check import delta_e, grey_lightness, min_pair
from analysis.plots import (AGENT_NAMES, BASE_LINESTYLE, FAMILY_SHADES, MARKERS, SHORT_NAMES,
                            agent_linestyle, agent_styles, check_registry_names, draw_hbars,
                            registry_name)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TWELVE = ["adp_plain", "adp_door_memory", "adp_recency_0.95", "qlearning_plain", "astar_replan",
          "lrta_manhattan", "lrta_zero", "lss_lrta_k10", "lss_lrta_k30", "lss_lrta_k100", "mcts",
          "pure_mc"]
# Closest pair inside a family, normal vision (Delta E x100 in OKLab): measured 12.5 / 29.9 / 15.1.
NORMAL_FLOOR = {"member1": 12.0, "member2": 29.0, "member3": 15.0}
CVD_FLOOR = 10.5          # closest pair inside any family under protan/deutan/tritan: 11.0
GREY_STEP = 11.5          # smallest greyscale lightness step inside a family: 12


@pytest.mark.parametrize("family", sorted(FAMILY_SHADES))
def test_shades_inside_a_family_are_apart(family):
    shades = FAMILY_SHADES[family]
    assert min_pair(shades, delta_e)[0] >= NORMAL_FLOOR[family]
    for cvd in ("protan", "deutan", "tritan"):
        assert min_pair(shades, lambda a, b: delta_e(a, b, cvd))[0] >= CVD_FLOOR, cvd


@pytest.mark.parametrize("family", sorted(FAMILY_SHADES))
def test_shades_step_in_greyscale_lightness_from_dark_base(family):
    grey = [grey_lightness(c) for c in FAMILY_SHADES[family]]
    assert all(b - a >= GREY_STEP for a, b in zip(grey, grey[1:])), grey   # darkest = base


def test_palette_check_basics():
    assert delta_e("#000000", "#ffffff") == pytest.approx(100, abs=0.1)
    assert delta_e("#123456", "#123456") == 0
    assert grey_lightness("#000000") == 0 and grey_lightness("#ffffff") == pytest.approx(100)


def test_every_agent_has_a_unique_marker_name_and_family():
    s = agent_styles(TWELVE)
    assert len({m for _, m, _ in s.values()}) == 12 and len(MARKERS) == 12
    assert set(TWELVE) <= set(AGENT_NAMES) and set(TWELVE) <= set(SHORT_NAMES)
    assert [registry_name(a) for a in TWELVE] == [
        "adp_plain", "adp_door_memory", "adp_recency", "qlearning_plain", "astar_replan", "lrta",
        "lrta", "lss_lrta", "lss_lrta", "lss_lrta", "mcts", "pure_mc"]
    assert registry_name("something_else") is None


def test_bases_are_darkest_and_dashed():
    s = agent_styles(TWELVE)
    for base, family in (("astar_replan", "member1"), ("pure_mc", "member2"),
                         ("qlearning_plain", "member3")):
        assert s[base][0] == FAMILY_SHADES[family][0] and agent_linestyle(base) == BASE_LINESTYLE
    assert agent_linestyle("mcts") == "-" and agent_linestyle("lss_lrta_k30") == "-"


def test_check_registry_names_catches_a_misleading_label():
    good = {"agents": [{"label": "lss_lrta_k30", "agent": "lss_lrta"}, {"agent": "mcts"},
                       {"label": "mine", "agent": "pure_mc"}]}
    check_registry_names(good)
    with pytest.raises(ValueError, match="mcts_fast"):
        check_registry_names({"agents": [{"label": "mcts_fast", "agent": "pure_mc"}]})


def test_d_labels_of_twelve_bars_never_overlap():
    """The "d=" column of a 12-agent bar chart: every text box measured by the Agg renderer."""
    s = agent_styles(TWELVE)
    items = [{"agent": a, "name": s[a][2], "color": s[a][0], "mean": 1.0 + i, "lo": 0.5 + i,
              "hi": 1.5 + i, "text": f"{1 + i} · d=10 · NR 3/10 →"} for i, a in enumerate(TWELVE)]
    fig, ax = plt.subplots(figsize=(4, 4))       # deliberately small
    draw_hbars(ax, items)
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    assert len(boxes) == 12
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert not a.overlaps(b), (a, b)
    plt.close(fig)
