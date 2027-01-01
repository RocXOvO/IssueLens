"""Download the SWE-bench cases and clone the repos they refer to (about 2 GB).

Usage: python -m benchmarks.swebench.prepare
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.swebench.snapshots import SPLITS, git, load_cases

# The tuning split ("dev") covers other repos than the test split, so nothing tuned on it has seen a test repo.
DATASETS = {"dev": ("princeton-nlp/SWE-bench", "dev", 225), "test": ("princeton-nlp/SWE-bench_Lite", "test", 300)}
_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_PAGE = 50


def _fetch_json(url: str, attempts: int = 5) -> dict:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(3 * attempt)
    raise AssertionError("unreachable")


def download_split(split: str) -> None:
    """Store a split as JSON lines."""
    dataset, name, size = DATASETS[split]
    rows = []
    for offset in range(0, size, _PAGE):
        query = {"dataset": dataset, "config": "default", "split": name, "offset": offset, "length": _PAGE}
        page = _fetch_json(f"{_ROWS_URL}?{urllib.parse.urlencode(query)}")
        if any(row["truncated_cells"] for row in page["rows"]):
            raise RuntimeError(f"{dataset}: the server truncated a row")
        rows += [row["row"] for row in page["rows"]]
    if len(rows) != size:
        raise RuntimeError(f"{dataset}: expected {size} rows, got {len(rows)}")
    SPLITS[split].parent.mkdir(parents=True, exist_ok=True)
    SPLITS[split].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def clone_repo(repo: str, clone: Path, commits: set[str]) -> str:
    """Clone a repo without large binary files and make sure that all commits are present."""
    if not (clone / ".git").exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        options = ["--quiet", "--no-checkout", "--no-tags", "--single-branch", "--filter=blob:limit=300k"]
        url = f"https://github.com/{repo}.git"
        subprocess.run(["git", "-c", "core.longpaths=true", "clone", *options, url, str(clone)], check=True)
        git(clone, "config", "core.longpaths", "true")
    missing = []
    for commit in sorted(commits):
        try:
            git(clone, "cat-file", "-e", f"{commit}^{{commit}}")
        except RuntimeError:
            missing.append(commit)
    if missing:  # Some issues were fixed on maintenance branches, outside the default branch's history.
        git(clone, "fetch", "--quiet", "--no-tags", "origin", *missing)
    return f"{repo}: {len(commits)} snapshots, {len(missing)} fetched separately"


def main() -> None:
    """Download whatever is missing."""
    for split, path in SPLITS.items():
        if not path.exists():
            download_split(split)
    commits: dict[tuple[str, Path], set[str]] = {}
    for split in SPLITS:
        for case in load_cases(split):
            commits.setdefault((case.repo, case.clone), set()).add(case.base_commit)
    with ThreadPoolExecutor(6) as pool:
        for line in pool.map(lambda item: clone_repo(item[0][0], item[0][1], item[1]), commits.items()):
            print(line, flush=True)


if __name__ == "__main__":
    main()
