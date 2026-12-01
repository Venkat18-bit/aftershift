"""Tests for app/story.py: reading the title and storyline from the project's documents."""

import pytest

from app.story import (NOTES, PROJECT_SECTION, STORYLINE_SECTION, TEAM_DOC, markdown_section,
                       project_title, read_text, storyline_message)

DOC = f"""# Team context

## 1. Course
Something.

{PROJECT_SECTION}

**AfterShift: Comparing Methods Under Disruptions.** A delivery robot repeats a delivery.

**Research question:** Which approach adapts fastest?

---

## 3. Environment
"""

NOTES_SAMPLE = f"""# Notes

{STORYLINE_SECTION}
Core message (blocked routes). Each number is from the tables.

**A model helps, but only if it can forget.**
- **The model helps.** Every ADP version recovers faster.

### A subsection stays inside
text

## Outputs
"""


def test_markdown_section_stops_at_the_next_heading_of_the_same_level():
    body = markdown_section(NOTES_SAMPLE, STORYLINE_SECTION)
    assert body.startswith("Core message") and "A subsection stays inside" in body
    assert "Outputs" not in body
    assert markdown_section(NOTES_SAMPLE, "## Missing") is None
    assert markdown_section(None, STORYLINE_SECTION) is None


def test_project_title_and_storyline_message_from_sample_text():
    assert project_title(DOC) == "AfterShift: Comparing Methods Under Disruptions"
    assert storyline_message(NOTES_SAMPLE) == "A model helps, but only if it can forget."
    assert project_title("no such section") is None
    assert storyline_message(f"{STORYLINE_SECTION}\nno bold line\n") is None


def test_read_text_missing_file(tmp_path):
    assert read_text(tmp_path / "nope.md") is None


@pytest.mark.skipif(not (TEAM_DOC.exists() and NOTES.exists()), reason="project documents missing")
def test_real_documents_give_title_and_message():
    assert project_title(read_text(TEAM_DOC)).startswith("AfterShift: Comparing Real-Time Search")
    assert storyline_message(read_text(NOTES)) == ("A learned model helps enormously, but only "
                                                   "if it can forget.")
