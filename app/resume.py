"""Résumé reading — the material the interview questions are built from.

Turns an uploaded résumé into the lines an interview can ask about, grouped by
the section each came from, so the planner (``app/interview.py``) asks about the
candidate's own projects, employers and courses instead of the field in general::

    résumé.pdf / résumé.docx / résumé.txt  ──▶  text  ──▶  ResumeItem[]
                                                  (section, label, detail)

Design notes
------------
* **Read here, not in the browser.** Browsers can read a ``.txt`` and nothing
  else, and falling back to a sample outline made the loop ask about somebody
  else's résumé — the bug this module exists to remove. PDF text comes from
  PyMuPDF, Word text from ``python-docx``, both already in ``rag/requirements.txt``
  and imported lazily so ``/health`` never waits for them.
* **Sections are kept.** A résumé line is only useful with the heading above it:
  ``[projects] SmartMirror`` is what lets a question say "on SmartMirror", while a
  bare ``SmartMirror`` label is indistinguishable from a skill.
* **An entry keeps its detail.** Experience and project entries carry the bullets
  underneath them (capped at :data:`MAX_DETAIL_CHARS`), because that detail is
  where the trade-off to probe actually is.
* **Nothing is invented.** A file with no readable text returns no items and a
  note saying so; the caller shows that instead of substituting a sample résumé.
* **Failures are typed.** Every recoverable problem is a
  :class:`ResumeReadError` with a sentence a candidate can act on.

Example
-------
>>> from app.resume import read_resume
>>> reading = read_resume(open("cv.pdf", "rb").read(), filename="cv.pdf")
>>> reading.items[0].section
'experience'
"""

from __future__ import annotations

import io
import re
from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "MAX_DETAIL_CHARS",
    "MAX_ITEMS",
    "MAX_RESUME_BYTES",
    "ResumeItem",
    "ResumeReadError",
    "ResumeReading",
    "Section",
    "extract_text",
    "parse_resume",
    "read_resume",
]

#: The reading the studio uploads (its own limit is the same).
MAX_RESUME_BYTES = 10 * 1024 * 1024

#: The most lines one résumé contributes to the material.
MAX_ITEMS = 24

#: How much of an entry's bullets travels with it.
MAX_DETAIL_CHARS = 300

Section = Literal[
    "summary",
    "experience",
    "projects",
    "education",
    "skills",
    "subjects",
    "other",
]

#: How a résumé heading is written, mapped to the section it opens. A heading is
#: recognised on its own line or before a colon (``Skills: Python, SQL``).
SECTION_ALIASES: dict[str, Section] = {
    "summary": "summary",
    "profile": "summary",
    "about": "summary",
    "about me": "summary",
    "objective": "summary",
    "career objective": "summary",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "work history": "experience",
    "employment": "experience",
    "employment history": "experience",
    "internship": "experience",
    "internships": "experience",
    "research": "projects",
    "research experience": "projects",
    "projects": "projects",
    "project": "projects",
    "personal projects": "projects",
    "selected projects": "projects",
    "academic projects": "projects",
    "key projects": "projects",
    "technical projects": "projects",
    "education": "education",
    "academics": "education",
    "academic background": "education",
    "education background": "education",
    "qualifications": "education",
    "skills": "skills",
    "skill set": "skills",
    "technical skills": "skills",
    "core skills": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "tools": "skills",
    "toolkit": "skills",
    "languages": "skills",
    "frameworks": "skills",
    "libraries": "skills",
    "competencies": "skills",
    "core competencies": "skills",
    "skills & interests": "skills",
    "coursework": "subjects",
    "relevant coursework": "subjects",
    "courses": "subjects",
    "subjects": "subjects",
    "certifications": "other",
    "certification": "other",
    "achievements": "other",
    "awards": "other",
    "honors": "other",
    "publications": "other",
    "activities": "other",
    "leadership": "other",
    "volunteering": "other",
}

#: A line that starts a bullet in the extracted text.
BULLET = re.compile(r"^[-–—•*·▪◦o]\s+")

#: Lines that carry no material: contact details, page footers, lone dates.
_CONTACT = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+|https?://|www\.|linkedin|github\.com"
    r"|^\+?\d[\d\s()+-]{6,}$|^page\s+\d+(\s+of\s+\d+)?$",
    re.IGNORECASE,
)

_SPLIT = re.compile(r"[,;|·•/]|\s{2,}|\s+\+\s+|\s+and\s+", re.IGNORECASE)


class ResumeReadError(RuntimeError):
    """The résumé could not be read, with a sentence the candidate can act on."""


class ResumeItem(BaseModel):
    """One line of the résumé: an entry, a course or a skill.

    ``section`` is what makes the line usable: it is the heading the line was
    listed under, so the planner can ask about a project *as a project*.
    ``detail`` is the bullets of an experience or project entry, already trimmed.
    """

    label: str = Field(min_length=2, max_length=120)
    kind: Literal["subject", "skill"] = "subject"
    section: Section = "other"
    detail: str | None = Field(default=None, max_length=MAX_DETAIL_CHARS)


class ResumeReading(BaseModel):
    """The lines one uploaded résumé contributed, and how to read them."""

    source: str = Field(max_length=200)
    items: list[ResumeItem] = Field(default_factory=list)
    note: str


def _decode(data: bytes) -> str:
    """Text from a plain-text file, trying the encodings a résumé arrives in."""
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="replace")


def _pdf_text(data: bytes) -> str:
    """The text of every page of a PDF, via PyMuPDF."""
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - dependency is installed
        raise ResumeReadError(
            "PDF reading needs PyMuPDF; install it with "
            "`.venv/Scripts/python -m pip install pymupdf`."
        ) from exc

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ResumeReadError(
            "That PDF could not be opened. Export it again, or upload a .docx "
            "or .txt copy."
        ) from exc

    try:
        if document.needs_pass:
            raise ResumeReadError(
                "That PDF is password protected. Remove the password and upload "
                "it again."
            )

        return "\n".join(page.get_text("text") for page in document)
    finally:
        document.close()


def _docx_text(data: bytes) -> str:
    """The paragraphs and table cells of a Word document, bullets kept."""
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - dependency is installed
        raise ResumeReadError(
            "Word reading needs python-docx; install it with "
            "`.venv/Scripts/python -m pip install python-docx`."
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ResumeReadError(
            "That Word file could not be opened. Save it as .docx or PDF and "
            "upload it again."
        ) from exc

    lines: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if not text:
            continue

        if paragraph.style is not None and "list" in str(paragraph.style.name).lower():
            text = f"• {text}"

        lines.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]

            if cells:
                lines.append(" | ".join(cells))

    return "\n".join(lines)


def extract_text(data: bytes, *, filename: str) -> str:
    """The plain text of one uploaded résumé.

    Args:
        data: the file exactly as it was uploaded.
        filename: its name, used for the type when the bytes do not decide it.

    Raises:
        ResumeReadError: empty, unsupported, encrypted or unreadable.
    """
    if not data:
        raise ResumeReadError("That file is empty.")

    if len(data) > MAX_RESUME_BYTES:
        raise ResumeReadError(
            f"That file is larger than {MAX_RESUME_BYTES // (1024 * 1024)} MB. "
            "Upload the résumé on its own."
        )

    name = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    head = data[:5]

    if head.startswith(b"%PDF") or name == "pdf":
        return _pdf_text(data)

    if head.startswith(b"PK") or name in ("docx", "doc"):
        if name == "doc" or not head.startswith(b"PK"):
            raise ResumeReadError(
                "Old .doc files are not supported. Save the résumé as .docx or "
                "PDF and upload it again."
            )

        return _docx_text(data)

    if head.startswith(b"{\\rtf") or name == "rtf":
        text = _decode(data)
        text = re.sub(r"\\[a-z]+-?\d* ?", " ", text)
        return text.replace("{", " ").replace("}", " ")

    if name in ("txt", "md", "markdown", "text", ""):
        return _decode(data)

    raise ResumeReadError(
        f"'{filename}' is not a résumé type this reads. Upload a PDF, .docx or "
        ".txt copy."
    )


def _heading(line: str) -> Section | None:
    """The section a heading line opens, or ``None`` when it is not a heading."""
    stripped = line.strip().strip(":").strip()

    if not stripped or len(stripped) > 44 or BULLET.match(line):
        return None

    key = " ".join(re.sub(r"[^a-z& ]", " ", stripped.lower()).split())

    return SECTION_ALIASES.get(key)


def _clean(line: str) -> str:
    """One line with its whitespace collapsed."""
    return " ".join(line.split())


def _looks_like_entry(line: str) -> bool:
    """Whether a line under experience or projects starts a new entry.

    A title line is short, has no closing full stop and usually carries the
    employer, the role or a date range; a bullet's text is longer or reads as a
    sentence. Extracted PDFs lose bullets often enough that this is the only
    reliable signal left.
    """
    if BULLET.match(line):
        return False

    body = line.strip()

    if len(body) > 90 or body.endswith("."):
        return False

    # A titled entry: "SmartMirror: an AI mirror on a Raspberry Pi". Names come
    # before the colon and a sentence's own punctuation does not.
    if len(body) <= 90 and re.match(r"^[A-Z][\w&.'+-]*( [\w&.'+-]+){0,4}: ", body):
        return True

    if re.search(r"\b(19|20)\d{2}\b", body) or "—" in body or " - " in body:
        return True

    if "|" in body or " at " in body.lower():
        return True

    words = body.split()
    capitalised = sum(1 for word in words if word[:1].isupper())

    return bool(words) and capitalised >= max(1, len(words) // 2) and len(words) <= 12


def _trim(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters at a word boundary."""
    value = _clean(text)

    if len(value) <= limit:
        return value

    cut = value[:limit].rsplit(" ", 1)[0]

    return f"{cut or value[:limit]}…"


def _add_detail(item: ResumeItem, line: str) -> None:
    """Append a bullet to an entry, up to :data:`MAX_DETAIL_CHARS`."""
    if len(item.detail or "") >= MAX_DETAIL_CHARS:
        return

    body = _clean(line)

    if not item.detail:
        item.detail = _trim(body, MAX_DETAIL_CHARS)
        return

    # Bullets are separate sentences; a full stop already ends one, otherwise the
    # two would run together as "…to 90ms Led the migration…".
    separator = " " if item.detail.endswith(".") else "; "
    item.detail = _trim(f"{item.detail}{separator}{body}", MAX_DETAIL_CHARS)


def _skill_items(line: str, section: Section) -> list[ResumeItem]:
    """The skills or subjects one line lists, split on its separators."""
    kind: Literal["subject", "skill"] = (
        "skill" if section == "skills" else "subject"
    )
    items: list[ResumeItem] = []

    for part in _SPLIT.split(BULLET.sub("", line)):
        label = _clean(part).strip(" .;,-–—:")

        if 2 <= len(label) <= 120:
            items.append(ResumeItem(label=label, kind=kind, section=section))

    return items


def _dedupe(items: list[ResumeItem]) -> list[ResumeItem]:
    """The items once, in document order, within :data:`MAX_ITEMS`."""
    seen: set[str] = set()
    kept: list[ResumeItem] = []

    for item in items:
        key = f"{item.section}:{item.label.lower()}"

        if key in seen:
            continue

        seen.add(key)
        kept.append(item)

        if len(kept) == MAX_ITEMS:
            break

    return kept


def parse_resume(text: str) -> list[ResumeItem]:
    """The sectioned lines of one résumé, in the order they appear.

    Skills and coursework become one item per entry; experience, projects and
    education become one item per heading line with its bullets as ``detail``.
    A résumé with no headings keeps every non-empty line as an item, so a plain
    list of work still produces material rather than nothing.
    """
    items: list[ResumeItem] = []
    summary: list[str] = []
    section: Section = "other"
    current: ResumeItem | None = None
    # Everything above the first heading is the name and contact block, which is
    # never material for a question.
    seen_heading = False

    def flush_summary() -> None:
        if summary:
            items.append(
                ResumeItem(
                    label="Summary",
                    section="summary",
                    detail=_trim(" ".join(summary), MAX_DETAIL_CHARS),
                )
            )
            summary.clear()

    for raw in text.splitlines():
        line = _clean(raw)

        if not line or _CONTACT.search(line) or _CONTACT.search(line.replace(" ", "")):
            continue

        head, colon, rest = line.partition(":")
        alias = _heading(head) if colon else None

        if alias is not None:
            flush_summary()
            seen_heading = True
            section, current = alias, None
            line = rest.strip()

            if not line:
                continue
        else:
            heading = _heading(line)

            if heading is not None:
                flush_summary()
                seen_heading = True
                section, current = heading, None
                continue

        if not seen_heading:
            continue

        if section == "summary":
            summary.append(line)
            continue

        if section in ("skills", "subjects"):
            items.extend(_skill_items(line, section))
            continue

        if BULLET.match(line) or not _looks_like_entry(line):
            if current is not None:
                _add_detail(current, BULLET.sub("", line))
                continue

            label = _trim(BULLET.sub("", line), 120)

            if len(label) < 2:
                continue

            current = ResumeItem(label=label, section=section)
            items.append(current)
            continue

        current = ResumeItem(label=_trim(line, 120), section=section)
        items.append(current)

    flush_summary()

    if not items:
        # No headings, no bullets: keep what is there rather than nothing.
        for raw in text.splitlines():
            line = _clean(raw)

            if line and len(line) >= 12 and not _CONTACT.search(line):
                items.append(ResumeItem(label=_trim(line, 120), section="other"))

    return _dedupe(items)


def _note(items: list[ResumeItem]) -> str:
    """The one line under the uploaded file, describing what was read."""
    if not items:
        return (
            "No text could be read from that file — a scanned or image-only "
            "résumé has no text to read. Upload a PDF or .docx exported from the "
            "original document, or a .txt copy."
        )

    sections = {item.section for item in items}
    labels = [
        name
        for name, key in (
            ("summary", "summary"),
            ("experience", "experience"),
            ("projects", "projects"),
            ("education", "education"),
            ("coursework", "subjects"),
            ("skills", "skills"),
        )
        if key in sections
    ]
    joined = ", ".join(labels) if labels else "this résumé"

    return (
        f"Read {len(items)} lines from {joined}. The questions are built from "
        "these, with what they describe. Untick anything you would not want "
        "asked about."
    )


def read_resume(data: bytes, *, filename: str) -> ResumeReading:
    """Read one uploaded résumé into the lines an interview asks about.

    Raises:
        ResumeReadError: empty, oversized, unsupported, encrypted or unreadable.
    """
    text = extract_text(data, filename=filename)
    items = parse_resume(text)

    return ResumeReading(
        source=(filename or "résumé")[:200],
        items=items,
        note=_note(items),
    )
