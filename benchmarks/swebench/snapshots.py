"""SWE-bench cases and the repo snapshots they refer to."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from benchmarks.swebench.gold import apply_hunks, changed_functions, parse_patch

DATA = Path(__file__).resolve().parents[2] / "data"
SPLITS = {"dev": DATA / "swebench" / "dev.jsonl", "test": DATA / "swebench" / "lite_test.jsonl"}


@dataclass(frozen=True)
class Case:
    """One issue with the code locations its reference patch changes."""

    instance_id: str
    repo: str
    base_commit: str
    created_at: str
    issue: str  # the problem statement only; SWE-bench's hints come from later comments and could leak the fix
    patch: str

    @property
    def clone(self) -> Path:
        """Return the local clone of the repo."""
        return DATA / "repos" / self.repo.replace("/", "__")


def load_cases(split: str) -> list[Case]:
    """Load a split's cases, sorted so that consecutive snapshots of a repo are close in history."""
    with SPLITS[split].open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    cases = [
        Case(r["instance_id"], r["repo"], r["base_commit"], r["created_at"], r["problem_statement"], r["patch"])
        for r in rows
    ]
    return sorted(cases, key=lambda case: (case.repo, case.created_at))


def git(clone: Path, *args: str) -> str:
    """Run git in a clone and return its output."""
    done = subprocess.run(["git", "-C", str(clone), *args], capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args[:3])} failed in {clone.name}: {done.stderr.decode(errors='replace')}")
    return done.stdout.decode("utf-8", errors="replace")


def gold_labels(case: Case) -> tuple[list[str], list[str]]:
    """Return the existing Python files and the existing functions that the reference patch changes."""
    files, functions = [], []
    for file_patch in parse_patch(case.patch):
        path = file_patch.old_path
        if path is None or not path.endswith(".py"):
            continue
        files.append(path)
        before = git(case.clone, "show", f"{case.base_commit}:{path}")
        after = apply_hunks(before, file_patch) if file_patch.new_path else ""
        functions += [f"{path}::{name}" for name in sorted(changed_functions(before, after))]
    return files, functions


class Worktree:
    """A checkout of a clone holding only its Python files, moved between snapshots."""

    def __init__(self, clone: Path, name: str) -> None:
        """Create the worktree, or reuse it if it exists."""
        self.path = DATA / "worktrees" / f"{clone.name}-{name}"
        if not (self.path / ".git").exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            git(clone, "worktree", "prune")
            git(clone, "worktree", "add", "--force", "--detach", "--no-checkout", str(self.path))
            git(self.path, "config", "extensions.worktreeConfig", "true")
            git(self.path, "config", "--worktree", "core.autocrlf", "false")
            git(self.path, "config", "--worktree", "core.eol", "lf")
            git(self.path, "sparse-checkout", "set", "--no-cone", "*.py")

    def checkout(self, commit: str) -> Path:
        """Move the worktree to a commit. Git rewrites only the files that differ, so their mtimes stay meaningful."""
        git(self.path, "checkout", "--quiet", "--force", "--detach", commit)
        return self.path


def shards(cases: list[Case], size: int) -> Iterator[tuple[int, list[Case]]]:
    """Split cases into runs of consecutive snapshots of one repo, numbered per repo."""
    by_repo: dict[str, list[Case]] = {}
    for case in cases:
        by_repo.setdefault(case.repo, []).append(case)
    for repo_cases in by_repo.values():
        for number, start in enumerate(range(0, len(repo_cases), size)):
            yield number, repo_cases[start : start + size]
