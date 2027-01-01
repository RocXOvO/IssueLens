import difflib

import pytest

from benchmarks.swebench.gold import apply_hunks, changed_functions, parse_patch

BEFORE = """\
import os


def untouched():
    return 1


class Query:
    flag = True

    def filter(self, x):
        y = x
        return y

    @property
    def name(self):
        return "a"


def removed():
    pass
"""
AFTER = """\
import os
import sys


def untouched():
    return 1


class Query:
    flag = False

    def filter(self, x):
        y = x + 1
        return y

    @property
    def name(self):
        return "a"

    def added(self):
        return 2
"""


def _diff(before: str, after: str, path: str = "pkg/query.py") -> str:
    lines = difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{path}", f"b/{path}"
    )
    return f"diff --git a/{path} b/{path}\n" + "".join(lines)


def test_patch_round_trip() -> None:
    """Applying the parsed patch to the old file gives the new one."""
    (file_patch,) = parse_patch(_diff(BEFORE, AFTER))
    assert file_patch.old_path == "pkg/query.py"
    assert apply_hunks(BEFORE, file_patch) == AFTER


def test_changed_functions_ignores_additions_and_class_attributes() -> None:
    """Only functions that exist before the fix can be retrieved, so new ones aren't gold."""
    assert changed_functions(BEFORE, AFTER) == {"Query.filter", "removed"}


def test_patch_lines_that_look_like_headers() -> None:
    """A removed line starting with "-- " shows up as "--- " inside a hunk and must not start a new file."""
    before, after = "a\n-- old sql\nb\n", "a\n++ new\nb\n"
    (file_patch,) = parse_patch(_diff(before, after))
    assert apply_hunks(before, file_patch) == after


def test_new_files_have_no_old_path() -> None:
    """New files can't be retrieved at the base commit."""
    (file_patch,) = parse_patch("--- /dev/null\n+++ b/new.py\n@@ -0,0 +1 @@\n+x = 1\n")
    assert file_patch.old_path is None


def test_hunks_may_be_shifted() -> None:
    """Some SWE-bench patches were made against a file with a few more or fewer lines."""
    (file_patch,) = parse_patch(_diff(BEFORE, AFTER))
    assert apply_hunks("# moved\n" + BEFORE, file_patch) == "# moved\n" + AFTER


def test_mismatching_patch_is_rejected() -> None:
    """A patch for another version must fail loudly instead of producing wrong labels."""
    (file_patch,) = parse_patch(_diff(BEFORE, AFTER))
    with pytest.raises(ValueError, match="does not apply"):
        apply_hunks(BEFORE.replace("import os", "import re"), file_patch)
