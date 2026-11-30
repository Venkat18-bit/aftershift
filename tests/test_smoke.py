"""Smoke test: every module imports. If this fails, the setup or a file is broken."""

import importlib

MODULES = [
    "sim.grid", "sim.schedules",
    "agents.base", "agents.lrta", "agents.astar", "agents.mcts",
    "agents.adp", "agents.qlearning",
    "logging_utils.run_logger", "experiments.runner", "experiments.oracle", "experiments.metrics",
    "experiments.registry", "analysis.plots",
]


def test_all_modules_import():
    for name in MODULES:
        importlib.import_module(name)


def test_libraries_installed():
    import numpy, matplotlib, streamlit  # noqa: F401
