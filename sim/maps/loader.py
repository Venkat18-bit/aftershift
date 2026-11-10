"""Map files for AfterShift: loading and validation.

Owner: Vaenkatakrishnan Srinivasan (Member 3)

A map file is JSON in this folder, for example map1_corridors.json:

    {
      "name": "map1_corridors",
      "size": [15, 15],                                   # [rows, cols]
      "grid": ["###############", ...],                   # one string per row
      "doors": {"A": {"cell": [7, 7], "initially_open": true}, ...}
    }

Grid characters:
    '#'  wall
    '.'  floor
    'S'  start (exactly one)
    'G'  goal (exactly one)
    'A', 'B', ...  a door; the letter is drawn on the floor cell where the door sits.
An open door is ordinary floor. A closed door blocks its cell.

Cells are (row, col): row 0 is the top row, col 0 the left column.
"""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

MAPS_DIR = Path(__file__).parent
MAX_DOORS = 4  # team plan: "a small number of changeable doors (at most 4)"

WALL, FLOOR, START, GOAL = "#", ".", "S", "G"

Cell = tuple[int, int]  # (row, col)


@dataclass(frozen=True)
class Door:
    cell: Cell
    initially_open: bool


@dataclass(frozen=True)
class MapData:
    """A validated map, ready for the simulator."""
    name: str
    size: tuple[int, int]      # (rows, cols)
    grid: tuple[str, ...]      # one string per row
    start: Cell
    goal: Cell
    doors: dict[str, Door]     # door letter -> Door


class MapError(ValueError):
    """Raised when a map file breaks one of the map rules."""


def read_map_file(name: str) -> dict:
    """Return the raw JSON of sim/maps/<name>.json, without checking it."""
    with (MAPS_DIR / f"{name}.json").open(encoding="utf-8") as f:
        return json.load(f)


def load_map(name: str) -> MapData:
    """Read sim/maps/<name>.json, validate it, and return the grid, start, goal and doors."""
    return map_from_data(read_map_file(name))


def map_from_data(data: dict) -> MapData:
    """Validate raw map JSON (already read into a dict) and turn it into a MapData."""
    validate_map(data)
    grid = tuple(data["grid"])
    return MapData(
        name=data["name"],
        size=(data["size"][0], data["size"][1]),
        grid=grid,
        start=find_cells(grid, START)[0],
        goal=find_cells(grid, GOAL)[0],
        doors={
            door_id: Door(cell=(info["cell"][0], info["cell"][1]),
                          initially_open=info["initially_open"])
            for door_id, info in data["doors"].items()
        },
    )


def find_cells(grid, char: str) -> list[Cell]:
    """All cells in the grid that hold `char`, in reading order."""
    return [(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch == char]


def shortest_route_cost(grid, start: Cell, goal: Cell, blocked=frozenset()) -> int | None:
    """Fewest moves from start to goal (breadth-first search), or None if unreachable.

    Every move costs 1, so the number of moves is the route cost. Walls and the cells
    in `blocked` (closed doors) cannot be entered. Used only to check maps; the A*
    oracle in agents/astar.py is separate.
    """
    dist = {start: 0}           # cell -> number of moves from start
    frontier = deque([start])   # cells to expand, nearest first
    while frontier:
        cell = frontier.popleft()
        if cell == goal:
            return dist[cell]
        r, c = cell
        for nxt in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):  # up, down, left, right
            nr, nc = nxt
            if not (0 <= nr < len(grid) and 0 <= nc < len(grid[nr])):
                continue
            if grid[nr][nc] == WALL or nxt in blocked or nxt in dist:
                continue
            dist[nxt] = dist[cell] + 1
            frontier.append(nxt)
    return None


def validate_map(data: dict) -> None:
    """Check the raw JSON of a map. Raises MapError listing every problem found.

    Rules:
      1. The grid matches the declared size.
      2. Exactly one S and exactly one G.
      3. At most MAX_DOORS doors.
      4. Every door sits on a floor cell, marked in the grid by its own letter.
      5. G is reachable from S with every door closed (no map can ever trap the robot).
    """
    problems = []
    grid = data.get("grid", [])
    rows, cols = data.get("size", [0, 0])
    doors = data.get("doors", {})

    # 1. Size.
    if len(grid) != rows:
        problems.append(f"grid has {len(grid)} rows, size says {rows}")
    for r, row in enumerate(grid):
        if len(row) != cols:
            problems.append(f"row {r} has {len(row)} cells, size says {cols}")

    # 2. One start, one goal.
    starts, goals = find_cells(grid, START), find_cells(grid, GOAL)
    if len(starts) != 1:
        problems.append(f"need exactly one S, found {len(starts)}")
    if len(goals) != 1:
        problems.append(f"need exactly one G, found {len(goals)}")

    # 3. Door count.
    if len(doors) > MAX_DOORS:
        problems.append(f"{len(doors)} doors, at most {MAX_DOORS} allowed")

    # 4. Each door is a single letter drawn on exactly one floor cell: its declared cell.
    for door_id, info in doors.items():
        if len(door_id) != 1 or not door_id.isupper() or door_id in (START, GOAL):
            problems.append(f"door name '{door_id}' must be one capital letter other than S and G")
            continue
        r, c = info["cell"]
        if not (0 <= r < len(grid) and 0 <= c < len(grid[r])):
            problems.append(f"door {door_id} at {(r, c)} is outside the grid")
            continue
        if grid[r][c] != door_id:
            problems.append(f"door {door_id} at {(r, c)} is on '{grid[r][c]}', "
                            f"expected a floor cell marked '{door_id}'")
        if len(find_cells(grid, door_id)) != 1:
            problems.append(f"letter {door_id} must appear exactly once in the grid")

    # Any other character in the grid is a typo or an undeclared door.
    allowed = {WALL, FLOOR, START, GOAL, *doors}
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch not in allowed:
                problems.append(f"unknown character '{ch}' at {(r, c)}")

    # 5. Reachability with all doors closed. Only meaningful if the map is otherwise sound.
    if not problems:
        all_closed = {(info["cell"][0], info["cell"][1]) for info in doors.values()}
        if shortest_route_cost(grid, starts[0], goals[0], all_closed) is None:
            problems.append("G is not reachable from S when every door is closed")

    if problems:
        raise MapError(f"map '{data.get('name', '?')}' is invalid:\n  - " + "\n  - ".join(problems))
