"""Text the dashboard shows about the project, READ from the project's own documents so the
dashboard never drifts from them: the title (docs/AfterShift_Team_Context.md, section 2) and the
storyline (paper/notes/member3_analysis_notes.md, "Storyline for the presentation and paper").

Owner: Vaenkatakrishnan Srinivasan (Member 3, dashboard lead)

Plain functions (no Streamlit), tested on sample text and on the real files. A function returns
None when its source is missing or has changed shape; the page then shows nothing rather than
an invented text.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TEAM_DOC = REPO_ROOT / "docs" / "AfterShift_Team_Context.md"
NOTES = REPO_ROOT / "paper" / "notes" / "member3_analysis_notes.md"

PROJECT_SECTION = "## 2. The project in one paragraph"
STORYLINE_SECTION = "## Storyline for the presentation and paper"


def read_text(path):
    """The file's text, or None if it does not exist."""
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.is_file() else None


def markdown_section(text, heading):
    """The body of the section that starts with the exact line `heading`, up to the next heading
    of the same or a higher level (or the end). None if the heading is not there."""
    if text is None:
        return None
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    except StopIteration:
        return None
    level = len(heading) - len(heading.lstrip("#"))
    body = []
    for line in lines[start + 1:]:
        m = re.match(r"^(#+)\s", line)
        if m and len(m.group(1)) <= level:
            break
        body.append(line)
    return "\n".join(body).strip()


def project_title(doc_text):
    """The bold title that opens section 2 of the team document, without its final full stop,
    e.g. "AfterShift: Comparing Real-Time Search, ... Unexpected Route Disruptions"."""
    section = markdown_section(doc_text, PROJECT_SECTION)
    m = re.match(r"\*\*(.+?)\*\*", section or "")
    return m.group(1).rstrip(".") if m else None


def research_question(doc_text):
    """The sentence after "**Research question:**" in section 2 of the team document."""
    section = markdown_section(doc_text, PROJECT_SECTION)
    m = re.search(r"\*\*Research question:\*\*\s*(.+)", section or "")
    return m.group(1).strip() if m else None


def storyline(notes_text):
    """The storyline section split for the Overview page, as markdown exactly as in the notes:
        message  -- the core message (the first all-bold line)
        points   -- the bullets between the message and the caveats
        caveats_title, caveats -- the "**Caveats ...**" line (without the stars) and its bullets
    None if the section or its message is missing; caveats are '' if there is no caveats line."""
    section = markdown_section(notes_text, STORYLINE_SECTION)
    message = storyline_message(notes_text)
    if section is None or message is None:
        return None
    after = section.split(f"**{message}**", 1)[1]
    m = re.search(r"^\*\*(Caveats[^*]*)\*\*\s*$", after, flags=re.MULTILINE)
    if m:
        points, caveats = after[:m.start()], after[m.end():]
        title = m.group(1).rstrip(":").strip()
    else:
        points, caveats, title = after, "", ""
    return {"message": message, "points": points.strip(), "caveats_title": title,
            "caveats": caveats.strip()}


CAPTIONS_HEADING = "### Figure captions"


def figure_captions(notes_text):
    """{label: caption} from the notes' "### Figure captions ..." section, whose bullets read
    "- **Figure 1.** text" (continued on indented lines). The label is the bold part without its
    final full stop, e.g. "Figure 1" or "Figure 6 (detailed runs, for comparison; appendix)".
    Only that section is read, so other "**Figure ...**" bullets elsewhere never count."""
    if notes_text is None:
        return {}
    heading = next((line.strip() for line in notes_text.splitlines()
                    if line.startswith(CAPTIONS_HEADING)), None)
    section = markdown_section(notes_text, heading) if heading else None
    captions, label = {}, None
    for line in (section or "").splitlines():
        m = re.match(r"^- \*\*(Figure .+?)\.\*\*\s*(.*)$", line)
        if m:
            label = m.group(1)
            captions[label] = m.group(2).strip()
        elif label and line.startswith("  ") and line.strip():
            captions[label] += " " + line.strip()          # a continued line of the bullet
        elif line.startswith("- "):
            label = None                                   # a bullet that is not a caption
    return captions


def storyline_message(notes_text):
    """The core message: the first line of the storyline section that is entirely bold,
    e.g. "A learned model helps enormously, but only if it can forget." """
    section = markdown_section(notes_text, STORYLINE_SECTION)
    for line in (section or "").splitlines():
        m = re.fullmatch(r"\*\*(.+)\*\*", line.strip())
        if m:
            return m.group(1)
    return None
