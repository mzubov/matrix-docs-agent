"""Stage 2 — extract the main specification content from a rendered spec page.

Structure discovered on ``spec.matrix.org/v1.19/client-server-api/`` (a single ~3 MB
page):

* The real content lives in ``main div.td-content``; everything else (top nav, in-page
  table-of-contents ``<nav>``, footer) is boilerplate.
* Prose is organized by a normal heading tree: one ``h1`` page title, then ``h2``–``h6``
  with anchor ``id``s, interleaved with ``<p>``/``<ul>``/``<table>``/``<pre>``/``<div>``.
* **Endpoints and events** are each rendered as a self-contained collapsible block:
  ``<section class="rendered-data"><details><summary><h1 id=…>TITLE</h1></summary>
  …body…</details></section>``. The title is ``GET /_matrix/…`` for an endpoint and a
  dotted identifier like ``m.room.message`` for an event. These sections are direct
  children of ``td-content``, interspersed with the prose.

Extraction walks ``td-content`` in document order, maintaining the prose heading stack,
and emits the **smallest natural pieces** ("leaf sections"): the body under each prose
heading up to the next heading, plus one piece per endpoint/event block. Tables and code
blocks are preserved by converting each piece's inner HTML to Markdown with
``markdownify`` (tables become pipe tables; ``div.highlight`` becomes fenced code).

Token-size splitting of oversized leaves is intentionally *not* done here — that belongs
to the later chunking stage.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify as html_to_markdown
from pydantic import BaseModel

from ingestion.models import SectionKind

_HEADING_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6")

#: Endpoint title, e.g. ``GET /_matrix/client/v3/sync``.
_ENDPOINT_RE = re.compile(r"^(GET|POST|PUT|DELETE|PATCH|OPTIONS|HEAD)\s+(/\S*)", re.IGNORECASE)
#: Event / dotted-identifier title, e.g. ``m.room.message``.
_EVENT_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")


class ExtractedSection(BaseModel):
    """A single leaf piece of a rendered page, as Markdown.

    ``heading_path`` is the full hierarchy from the page title down to this piece's
    heading (or endpoint/event title). ``anchor`` is the heading's ``id`` on the page,
    used to build a citable URL. For ``endpoint``/``event`` pieces the parsed
    ``http_method``/``http_path``/``event_type`` are filled in.
    """

    heading_path: list[str]
    anchor: str | None
    kind: SectionKind
    markdown: str
    http_method: str | None = None
    http_path: str | None = None
    event_type: str | None = None


def _heading_level(tag: Tag) -> int:
    """Return 1–6 for an ``h1``–``h6`` tag."""
    return int(tag.name[1])


def _classify(title: str) -> tuple[SectionKind, str | None, str | None, str | None]:
    """Classify a ``rendered-data`` title into (kind, method, path, event_type)."""
    endpoint = _ENDPOINT_RE.match(title)
    if endpoint:
        return "endpoint", endpoint.group(1).upper(), endpoint.group(2), None
    if _EVENT_RE.match(title):
        return "event", None, None, title
    return "prose", None, None, None


def _anchor(tag: Tag) -> str | None:
    """Return a heading's ``id`` anchor, or ``None`` when absent/empty."""
    value = tag.get("id")
    if isinstance(value, list):  # multi-valued attrs come back as a list
        value = " ".join(value)
    return value or None


def _to_markdown(fragments: list[Tag]) -> str:
    """Convert a list of sibling elements to a single Markdown string."""
    html = "".join(str(fragment) for fragment in fragments)
    return html_to_markdown(html, heading_style="ATX", bullets="-").strip()


def _rendered_data_section(section: Tag, prose_path: list[str]) -> ExtractedSection | None:
    """Build a leaf from an endpoint/event ``<section class="rendered-data">`` block."""
    details = section.find("details")
    if details is None:
        return None
    summary = details.find("summary")
    heading = summary.find(_HEADING_TAGS) if summary else None
    if heading is None:
        return None

    title = heading.get_text(" ", strip=True)
    kind, method, path, event_type = _classify(title)

    # Body = everything in <details> except the <summary> title.
    body = [child for child in details.find_all(recursive=False) if child is not summary]
    return ExtractedSection(
        heading_path=[*prose_path, title],
        anchor=_anchor(heading),
        kind=kind,
        markdown=_to_markdown(body),
        http_method=method,
        http_path=path,
        event_type=event_type,
    )


def extract_sections(html: str) -> list[ExtractedSection]:
    """Extract ordered leaf sections from a rendered spec page's ``html``.

    Walks ``main div.td-content`` in document order, tracking the prose heading stack,
    and returns one :class:`ExtractedSection` per prose leaf and per endpoint/event
    block. Prose headings with no body text of their own (pure containers) are skipped.
    """
    soup = BeautifulSoup(html, "lxml")
    content = soup.select_one("main div.td-content")
    if content is None:
        return []

    sections: list[ExtractedSection] = []
    # Heading stack entries: (level, text, anchor).
    stack: list[tuple[int, str, str | None]] = []
    buffer: list[Tag] = []

    def prose_path() -> list[str]:
        return [text for _, text, _ in stack]

    def flush_prose() -> None:
        """Emit the accumulated body under the current heading, if it has text."""
        if not stack or not buffer:
            buffer.clear()
            return
        markdown = _to_markdown(buffer)
        buffer.clear()
        if not markdown:
            return
        _, _, anchor = stack[-1]
        sections.append(
            ExtractedSection(
                heading_path=prose_path(),
                anchor=anchor,
                kind="prose",
                markdown=markdown,
            )
        )

    for child in content.find_all(recursive=False):
        if not isinstance(child, Tag):
            continue

        if child.name in _HEADING_TAGS:
            flush_prose()
            level = _heading_level(child)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, child.get_text(" ", strip=True), _anchor(child)))
        elif child.name == "section" and "rendered-data" in (child.get("class") or []):
            flush_prose()  # emit any prose that preceded this block under the same heading
            leaf = _rendered_data_section(child, prose_path())
            if leaf is not None:
                sections.append(leaf)
        else:
            buffer.append(child)

    flush_prose()
    return sections
