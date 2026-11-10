# CLAUDE.md — rules for Claude Code in the AfterShift repo

Read `docs/AfterShift_Team_Context.md` for the full, agreed project plan. Stay within it.

## Course rules (CS5100, Prof. Chris Amato) — never break these
- Claude Code may write code, including the algorithms, but always in small steps, and it must
  explain each piece (the AIMA equation it implements, every variable, why it is written this way)
  so the owner can explain it to the professor. The owner reviews and approves every change.
- No LLM calls, no API keys, no AI/planning/RL libraries (no gym, stable-baselines, networkx
  search, etc.). Only Python standard library, NumPy, Matplotlib, Streamlit, pytest.
- Algorithms must come from AIMA 4th ed. or the syllabus (LSS-LRTA* is approved).
- Never invent experimental results. Hypotheses are hypotheses until runs are logged.

## How to help
- Work in small, testable steps. Before each change, say what it does and why.
- After writing an algorithm piece, give a short summary the owner can use in the paper and presentation.
- Keep the shared agent interface (`agents/base.py`) and logging format identical across agents.
  Changes to `sim/`, `agents/base.py` or `logging_utils/` need team agreement: point this out.
- Prefer clear, commented code over clever code. Add a pytest test for each new piece.

## Ownership
- Jimil Patel: `sim/grid.py`, `agents/lrta.py`, `agents/astar.py`
- Shrishail Patil: `sim/schedules.py`, `agents/mcts.py`, `logging_utils/`, `experiments/`
- Vaenkatakrishnan Srinivasan: `sim/maps/`, `agents/adp.py`, `agents/qlearning.py`, `analysis/`, `app/` (lead)

## Environment
- Python 3.14, versions pinned in `requirements.txt`. Virtual environment in `.venv`.
- Team uses Windows (Vaenkatakrishnan, Jimil) and macOS (Shrishail). Code must run on both:
  use pathlib for all file paths, never hard-coded "\" or "/" separators. Run tests with `pytest`.
- Git: one branch per member, pull requests into `main`, reviewed by a teammate.
