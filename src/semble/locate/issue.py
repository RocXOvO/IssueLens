"""Turn a GitHub issue into retrieval signals.

An issue is not a search query: it mixes prose, code, shell output and tracebacks. Embedding all of it as one string
averages away the few tokens that name the faulty code, so they are parsed out here and looked up exactly.
"""

from __future__ import annotations

import builtins
import keyword
import re
from dataclasses import dataclass, field

_FENCE_RE = re.compile(r"^[ \t]*(```|~~~)[^\n]*\n(.*?)(?:^[ \t]*\1[ \t]*$|\Z)", re.MULTILINE | re.DOTALL)
_PROMPT_LINE_RE = re.compile(r"^[ \t]*(?:>>>|\.\.\.|In \[\d+\]:)[ \t]?(.*)$", re.MULTILINE)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)  # Issue template instructions.
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_FRAME_RE = re.compile(r'File "(?P<path>[^"\n]+)", line (?P<line>\d+)(?:, in (?P<function>\w+))?')
_PYTEST_FRAME_RE = re.compile(r"^(?P<path>[\w./\\-]+\.py):(?P<line>\d+): (?:in (?P<function>\w+))?", re.MULTILINE)
_PATH_RE = re.compile(r"(?P<path>(?:[\w.-]+[/\\])*[\w-]+\.py)\b(?:(?:#L|:)(?P<start>\d+)(?:-L?(?P<end>\d+))?)?")
_URL_RE = re.compile(r"https?://[^\s)>\]]+")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_CODE_LIKE_RE = re.compile(r"_|\.|[a-z0-9][A-Z]|[A-Z]{2,}[a-z]")  # snake_case, dotted, camelCase, HTTPServer

# How much a mention says about where the fault is, by the place it appears in.
_TITLE_WEIGHT = 2.0
_INLINE_CODE_WEIGHT = 1.5
_PROSE_WEIGHT = 1.0
_CODE_WEIGHT = 0.5

_IGNORED_NAMES = frozenset(keyword.kwlist) | frozenset(dir(builtins)) | {"self", "cls", "e.g", "i.e", "py"}


@dataclass(frozen=True, slots=True)
class Frame:
    """One traceback entry, outermost call first."""

    path: str
    line: int
    function: str | None


@dataclass(slots=True)
class Issue:
    """Signals parsed from an issue."""

    title: str
    prose: str
    code: str
    mentions: dict[str, float] = field(default_factory=dict)  # identifier -> weight
    paths: dict[str, set[int]] = field(default_factory=dict)  # file path as written -> line numbers
    frames: list[Frame] = field(default_factory=list)


def _identifiers(text: str, code_like_only: bool) -> set[str]:
    """Return identifiers in text, optionally only those that can't be plain English words."""
    found = set()
    for match in _IDENTIFIER_RE.finditer(text):
        name = match.group()
        if len(name) < 3 or name.lower() in _IGNORED_NAMES or name in _IGNORED_NAMES:
            continue
        is_call = text[match.end() : match.end() + 1] == "("
        if not code_like_only or is_call or _CODE_LIKE_RE.search(name):
            found.add(name)
    return found


def _paths(text: str) -> dict[str, set[int]]:
    """Return mentioned Python files with the line numbers given for them."""
    paths: dict[str, set[int]] = {}
    for match in _PATH_RE.finditer(text):
        lines = paths.setdefault(match["path"].replace("\\", "/"), set())
        if match["start"]:
            start, end = int(match["start"]), int(match["end"] or match["start"])
            lines.update(range(start, min(end, start + 200) + 1))
    return paths


def parse_issue(text: str) -> Issue:
    """Parse an issue whose first line is its title."""
    text = _COMMENT_RE.sub("", text.replace("\r\n", "\n"))
    title, _, body = text.strip().partition("\n")

    code_parts = [match.group(2) for match in _FENCE_RE.finditer(body)]
    prose = _FENCE_RE.sub("\n", body)
    code_parts += _PROMPT_LINE_RE.findall(prose)
    prose = _PROMPT_LINE_RE.sub("", prose)
    code = "\n".join(code_parts)

    frames = [
        Frame(match["path"].replace("\\", "/"), int(match["line"]), match["function"])
        for pattern in (_FRAME_RE, _PYTEST_FRAME_RE)
        for match in pattern.finditer(text)
    ]
    paths = _paths(_FRAME_RE.sub("", _PYTEST_FRAME_RE.sub("", text)))

    mentions: dict[str, float] = {}
    readable = _URL_RE.sub(" ", prose)
    for source, weight, code_like_only in (
        (title, _TITLE_WEIGHT, True),
        (" ".join(_INLINE_CODE_RE.findall(f"{title}\n{readable}")), _INLINE_CODE_WEIGHT, False),
        (readable, _PROSE_WEIGHT, True),
        (_FRAME_RE.sub("", code), _CODE_WEIGHT, False),
    ):
        for name in _identifiers(source, code_like_only):
            mentions[name] = max(mentions.get(name, 0.0), weight)
    return Issue(title.strip(), readable.strip(), code.strip(), mentions, paths, frames)
