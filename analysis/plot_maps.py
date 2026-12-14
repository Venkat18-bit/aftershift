"""Figure of the three core maps for the paper (fig0_maps.png).

Owner: Vaenkatakrishnan Srinivasan (Member 3, maps and analysis)

Run from the repository root:
    python -m analysis.plot_maps
which writes results/core_eval/analysis/fig0_maps.png.

What is drawn comes only from the map files (sim/maps/<name>.json, read with the validated
loader): walls, the start S, the goal G and every door with its letter. A door that is closed in
the map file is filled red; an open door is a dashed outline, so the meaning never rests on
colour alone. Nothing is computed from the experiments. The scenario costs (e.g. 12 -> 18) are
given in the paper's caption from the schedule table, not drawn here.

Same visual conventions as the dashboard's grid panel (app/render.py, draw_grid) and the
analysis figures (analysis/plots.py): the wall grey, the "critical" red for closed doors, the
text inks and the 200 dpi PNG output.
"""

from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle

# analysis.plots selects the Agg backend before pyplot is imported (no window, same on Windows
# and macOS), so it must be imported before matplotlib.pyplot.
from analysis.plots import DPI, GRID, SURFACE, TEXT, TEXT_2, _style
import matplotlib.pyplot as plt  # noqa: E402
from sim.maps.loader import WALL, load_map

CORE_MAPS = ("map1_corridors", "map2_offices", "map3_deadends")
TITLES = {"map1_corridors": "Map 1: corridors", "map2_offices": "Map 2: offices",
          "map3_deadends": "Map 3: dead ends"}
OUT_DEFAULT = Path("results") / "core_eval" / "analysis" / "fig0_maps.png"

# The same two colours as app/render.py (copied, not imported, so analysis/ does not depend
# on the dashboard package).
WALL_COLOR = "#5c5c5c"
DOOR_CLOSED_COLOR = "#dc3c3d"


def map_marks(map_data):
    """What the figure draws for one map, as plain data (used by the test):
    {"walls": set of cells, "S": cell, "G": cell, "doors": {letter: (cell, initially_open)}}."""
    walls = {(r, c) for r, row in enumerate(map_data.grid) for c, ch in enumerate(row)
             if ch == WALL}
    doors = {d: (door.cell, door.initially_open) for d, door in map_data.doors.items()}
    return {"walls": walls, "S": map_data.start, "G": map_data.goal, "doors": doors}


def _picture(map_data):
    """(rows, cols, 3) RGB image: walls grey, closed doors red, everything else white."""
    rows, cols = map_data.size
    img = np.ones((rows, cols, 3)) * np.array(to_rgb(SURFACE))
    marks = map_marks(map_data)
    for r, c in marks["walls"]:
        img[r, c] = to_rgb(WALL_COLOR)
    for (r, c), is_open in marks["doors"].values():
        if not is_open:
            img[r, c] = to_rgb(DOOR_CLOSED_COLOR)
    return img


def _draw_one(ax, map_data, title):
    marks = map_marks(map_data)
    rows, cols = map_data.size
    ax.imshow(_picture(map_data), interpolation="nearest")
    # Thin cell lines; no ticks (a picture, not a chart).
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.4)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for letter in ("S", "G"):
        r, c = marks[letter]
        ax.text(c, r, letter, ha="center", va="center", fontsize=10, fontweight="bold",
                color=TEXT)
    for letter, ((r, c), is_open) in marks["doors"].items():
        if is_open:   # open door: dashed outline, so it is still visible as a door
            ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fill=False,
                                   edgecolor=TEXT_2, linewidth=1.0, linestyle="--"))
        ax.text(c, r, letter, ha="center", va="center", fontsize=10, fontweight="bold",
                color=SURFACE if not is_open else TEXT_2)
    ax.set_title(title, fontsize=11)


def draw_maps(out_path=OUT_DEFAULT, names=CORE_MAPS):
    """Draw the maps side by side with one shared key and save the PNG. Returns the path."""
    _style()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(names), figsize=(3.0 * len(names), 3.5),
                             layout="constrained")
    for ax, name in zip(np.atleast_1d(axes), names):
        _draw_one(ax, load_map(name), TITLES.get(name, name))
    key = [Patch(color=WALL_COLOR, label="wall"),
           Patch(facecolor=DOOR_CLOSED_COLOR, label="door, closed in the map file"),
           Patch(facecolor=SURFACE, edgecolor=TEXT_2, linestyle="--",
                 label="door, open in the map file")]
    fig.legend(handles=key, loc="outside lower center", ncol=3, fontsize=9)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print(draw_maps())
