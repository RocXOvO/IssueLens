"""Derive the files and functions a reference patch changes.

Gold labels are computed here without using `semble.locate`, so a bug in the system under test can't hide in them.
"""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass, field

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


@dataclass
class FilePatch:
    """The hunks of one file, as (old start line, old line count, lines)."""

    old_path: str | None  # None for a new file
    new_path: str | None  # None for a deleted file
    hunks: list[tuple[int, int, list[str]]] = field(default_factory=list)


def parse_patch(patch: str) -> list[FilePatch]:
    """Split a git diff into files."""
    files: list[FilePatch] = []
    old_left = new_left = 0
    lines = patch.split("\n")
    for i, line in enumerate(lines):
        if old_left > 0 or new_left > 0:
            files[-1].hunks[-1][2].append(line)
            old_left -= line[:1] in (" ", "-", "")
            new_left -= line[:1] in (" ", "+", "")
        elif line.startswith("--- ") and lines[i + 1].startswith("+++ "):
            old, new = line[4:].split("\t")[0], lines[i + 1][4:].split("\t")[0]
            files.append(
                FilePatch(
                    None if old == "/dev/null" else old.removeprefix("a/"),
                    None if new == "/dev/null" else new.removeprefix("b/"),
                )
            )
        elif match := _HUNK_RE.match(line):
            old_count = int(match[2]) if match[2] is not None else 1
            new_count = int(line.split("+")[1].split(" ")[0].partition(",")[2] or 1)
            files[-1].hunks.append((int(match[1]), old_count, []))
            old_left, new_left = old_count, new_count
        elif line.startswith("\\") and files and files[-1].hunks:
            continue  # "\ No newline at end of file"
    return files


def _locate_hunk(source: list[str], expected: list[str], begin: int) -> int:
    """Find the position closest to begin where the expected lines occur, as some patches are off by a few lines."""
    for distance in range(len(source) + 1):
        for position in (begin + distance, begin - distance):
            if 0 <= position <= len(source) - len(expected) and source[position : position + len(expected)] == expected:
                return position
    raise ValueError(f"line {begin + 1}: patch does not apply")


def apply_hunks(source: str, file_patch: FilePatch) -> str:
    """Apply a file's hunks. The context has to match exactly, possibly at another line, as with ``git apply``."""
    old = [line.rstrip("\r") for line in source.split("\n")]
    result: list[str] = []
    position = 0
    for start, count, raw_lines in file_patch.hunks:
        lines = [line.rstrip("\r") or " " for line in raw_lines if not line.startswith("\\")]
        expected = [line[1:] for line in lines if line[0] != "+"]
        begin = _locate_hunk(old, expected, start - 1 if count else start)
        result += old[position:begin]
        result += [line[1:] for line in lines if line[0] != "-"]
        position = begin + len(expected)
    return "\n".join(result + old[position:])


def function_sources(source: str) -> dict[str, list[str]]:
    """Map the qualified name of each top-level function and method to its source (several for redefinitions)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    lines = re.split(r"\r\n|\r|\n", source)
    functions: dict[str, list[str]] = {}

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                text = "\n".join(line.rstrip() for line in lines[start - 1 : node.end_lineno])
                functions.setdefault(prefix + node.name, []).append(text)
            elif isinstance(node, ast.ClassDef):
                visit(node.body, f"{prefix}{node.name}.")
            else:
                for name in ("body", "orelse", "finalbody"):
                    visit([n for n in getattr(node, name, []) if isinstance(n, ast.stmt)], prefix)
                for handler in getattr(node, "handlers", []):
                    visit(handler.body, prefix)

    visit(tree.body, "")
    return functions


def changed_functions(before: str, after: str) -> set[str]:
    """Return the functions of the old version that the new version changes or removes."""
    old, new = function_sources(before), function_sources(after)
    return {name for name, sources in old.items() if new.get(name) != sources}
