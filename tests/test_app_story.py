"""Tests for app/story.py: reading the title and storyline from the project's documents."""

import pytest

from app.story import (NOTES, PROJECT_SECTION, STORYLINE_SECTION, TEAM_DOC, figure_captions,
                       markdown_section, project_title, read_text, research_question, storyline,
                       storyline_message)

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


STORY_SAMPLE = f"""{STORYLINE_SECTION}
Core message.

**A model helps, but only if it can forget.**
- **The model helps.** Faster.
  - a sub-point
- **Forgetting matters.** Plain ADP pays.

**Caveats (say these with the message):**
- **Equal episodes.** Not equal computation.

## Next section
"""


def test_research_question_and_storyline_parts():
    assert research_question(DOC) == "Which approach adapts fastest?"
    assert research_question("nothing") is None
    s = storyline(STORY_SAMPLE)
    assert s["message"] == "A model helps, but only if it can forget."
    assert s["points"].startswith("- **The model helps.**") and "  - a sub-point" in s["points"]
    assert "Caveats" not in s["points"]
    assert s["caveats_title"] == "Caveats (say these with the message)"
    assert s["caveats"] == "- **Equal episodes.** Not equal computation."
    assert storyline("no section") is None


def test_storyline_without_caveats():
    s = storyline(STORY_SAMPLE.split("**Caveats")[0])
    assert s["caveats"] == "" and s["points"].endswith("Plain ADP pays.")


CAPTIONS_SAMPLE = """## Figures
### Figure captions (draft, for the paper)
- **Figure 1.** Episode cost around a blocked route
  on map 2 (mean of 10 seeds).
- **Figure 6 (detailed runs, for comparison; appendix).** The same measurement.
- A note that is not a caption
  with a continued line.

### Summary for the paper
- **Figure 5 deviates from the plan:** not a caption.
"""


def test_figure_captions_read_only_the_captions_section():
    captions = figure_captions(CAPTIONS_SAMPLE)
    assert captions == {
        "Figure 1": "Episode cost around a blocked route on map 2 (mean of 10 seeds).",
        "Figure 6 (detailed runs, for comparison; appendix)": "The same measurement."}
    assert figure_captions(None) == {} and figure_captions("no section") == {}


def test_read_text_missing_file(tmp_path):
    assert read_text(tmp_path / "nope.md") is None


@pytest.mark.skipif(not (TEAM_DOC.exists() and NOTES.exists()), reason="project documents missing")
def test_real_documents_give_title_and_message():
    assert project_title(read_text(TEAM_DOC)).startswith("AfterShift: Comparing Real-Time Search")
    assert storyline_message(read_text(NOTES)) == (
        "With the map, replanning recovers within about one episode; without it, a learned model "
        "helps, but only "
        "if it can forget.")
    assert research_question(read_text(TEAM_DOC)).startswith("When a previously reliable route")
    captions = figure_captions(read_text(NOTES))
    assert sorted(captions) == ["Figure 1", "Figure 2", "Figure 3", "Figure 4", "Figure 5",
                                "Figure 6", "Figure 6 (detailed runs, for comparison; appendix)"]
    assert captions["Figure 4"].startswith("Recovery at θ = 10%")
    s = storyline(read_text(NOTES))
    assert s["points"].startswith("- **Who knows what**")
    assert "- **Without the map, the model helps.**" in s["points"]
    assert "- **No agent finds a new shortcut**" in s["points"]
    assert s["caveats"].startswith("- **Equal episodes, not equal computation.**")
