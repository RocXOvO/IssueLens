"""Summarize stored rankings as tables.

Usage: python -m benchmarks.swebench.report data/results/test.jsonl [--details]
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benchmarks.swebench.metrics import accuracy_at, paired_bootstrap, recall_at, reciprocal_rank

COLUMNS: list[tuple[str, str, Callable[[list[str], list[str]], float]]] = [
    ("file Acc@1", "files", lambda ranked, gold: accuracy_at(ranked, gold, 1)),
    ("file Acc@3", "files", lambda ranked, gold: accuracy_at(ranked, gold, 3)),
    ("file Acc@5", "files", lambda ranked, gold: accuracy_at(ranked, gold, 5)),
    ("func Acc@5", "functions", lambda ranked, gold: accuracy_at(ranked, gold, 5)),
    ("func Acc@10", "functions", lambda ranked, gold: accuracy_at(ranked, gold, 10)),
    ("func R@10", "functions", lambda ranked, gold: recall_at(ranked, gold, 10)),
    ("func MRR", "functions", reciprocal_rank),
]
LOCATE = "6: + paths and tracebacks (locate)"


def score(rows: list[dict], method: str) -> dict[str, list[float]]:
    """Return per-case scores of a method for every column."""
    return {
        name: [function(row["rankings"][method][level], row[f"gold_{level}"]) for row in rows]
        for name, level, function in COLUMNS
    }


def best_scores(rows: list[dict], methods: list[str]) -> dict[str, tuple[str, list[float]]]:
    """Return the method with the highest mean for every column, with its per-case scores."""
    scores = {method: score(rows, method) for method in methods}
    best = {name: max(methods, key=lambda method: float(np.mean(scores[method][name]))) for name, _, _ in COLUMNS}
    return {name: (method, scores[method][name]) for name, method in best.items()}


def families(methods: list[str]) -> dict[str, list[str]]:
    """Group the methods that differ only in the number of results asked for."""
    groups: dict[str, list[str]] = {}
    for method in methods:
        groups.setdefault(method.partition(" top ")[0], []).append(method)
    return groups


def table(rows: list[dict], groups: dict[str, list[str]]) -> None:
    """Print the mean scores of each group, taking its best method for every column."""
    print("| method | " + " | ".join(name for name, _, _ in COLUMNS) + " |")
    print("|---" + "|---:" * len(COLUMNS) + "|")
    for group, methods in groups.items():
        scores = best_scores(rows, methods)
        print(f"| {group} | " + " | ".join(f"{100 * np.mean(scores[name][1]):.1f}" for name, _, _ in COLUMNS) + " |")


def gains(rows: list[dict], baselines: list[str]) -> None:
    """Compare the locator with the best baseline, chosen separately for each column."""
    after = score(rows, LOCATE)
    print("\n| metric | best baseline | baseline | locate | gain | 95% CI |\n|---|---|---:|---:|---:|---|")
    for name, (best, before) in best_scores(rows, baselines).items():
        low, high = paired_bootstrap(before, after[name])
        old, new = 100 * np.mean(before), 100 * np.mean(after[name])
        print(f"| {name} | {best} | {old:.1f} | {new:.1f} | {new - old:+.1f} | [{100 * low:+.1f}, {100 * high:+.1f}] |")


def main() -> None:
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--details", action="store_true", help="Also break results down by issue type and repo.")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()]
    usable = [row for row in rows if row["gold_functions"]]
    methods = list(rows[0]["rankings"])
    print(f"{len(usable)} of {len(rows)} cases change an existing function; the others are left out.\n")
    groups = families(methods)
    table(usable, groups)
    if LOCATE not in methods:
        return
    baselines = {name: [method for method in methods if method.startswith(name)] for name in ("BM25", "semble")}
    baselines = {name: members for name, members in baselines.items() if members}
    for members in baselines.values():
        gains(usable, members)
    index_seconds = [row["index_seconds"] for row in rows]
    query_ms = [1000 * row["query_seconds"][LOCATE] for row in rows]
    symbols = [row["indexed_symbols"] for row in rows]
    print(
        f"\nlocate index: median {np.median(index_seconds):.2f}s, p95 {np.percentile(index_seconds, 95):.2f}s;", end=" "
    )
    print(f"query: median {np.median(query_ms):.0f}ms, p95 {np.percentile(query_ms, 95):.0f}ms;", end=" ")
    print(f"symbols per repo: median {np.median(symbols):.0f}, max {max(symbols)}")
    if args.details:
        shown = baselines | {"locate": [LOCATE]}
        for label, keep in (
            ("issue names a changed function", lambda row: row["names_gold_function"]),
            ("issue doesn't name any changed function", lambda row: not row["names_gold_function"]),
            ("issue points to a repo file, line or frame", lambda row: row["has_location"]),
            ("issue points to no repo file", lambda row: not row["has_location"]),
        ):
            subset = [row for row in usable if keep(row)]
            print(f"\n{label} (n={len(subset)})\n")
            table(subset, shown)
        for repo in sorted({row["repo"] for row in usable}):
            subset = [row for row in usable if row["repo"] == repo]
            cells = []
            for group, members in shown.items():
                scores = best_scores(subset, members)
                file, function = (100 * np.mean(scores[name][1]) for name in ("file Acc@5", "func Acc@10"))
                cells.append(f"{group}: {file:.0f}/{function:.0f}")
            print(f"{repo:30} n={len(subset):3}  file Acc@5/func Acc@10  " + "  ".join(cells))


if __name__ == "__main__":
    main()
