"""Time indexing and querying on one snapshot of each test repo, without other load on the machine.

Usage: python -m benchmarks.swebench.speed
"""

from __future__ import annotations

import gc
import os
import statistics
import time
from collections.abc import Callable

from benchmarks.swebench import run  # noqa: F401  # Sets the model and cache folders.
from benchmarks.swebench.snapshots import Worktree, load_cases
from semble import SembleIndex
from semble.index.dense import load_model
from semble.index.sparse_index import load_sparse_model
from semble.locate.repo import RepoSymbols, _extract_file


def seconds(function: Callable[[], object]) -> float:
    """Time one call."""
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


def main() -> None:
    """Print one row per repo."""
    model, _ = load_model()
    load_sparse_model()
    cases = {case.repo: case for case in load_cases("test")}  # The latest snapshot of each repo.
    print(
        "| repo | functions | semble index | + locate index | locate query | + call graph | call graph after an edit |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    added, queries = [], []
    for repo, case in sorted(cases.items()):
        _extract_file.cache_clear()  # Otherwise the files of all earlier repos slow down garbage collection.
        gc.collect()
        root = Worktree(case.clone, "0").checkout(case.base_commit)
        os.chdir(root)
        indexes: list[SembleIndex] = []
        semble = seconds(lambda: indexes.append(SembleIndex.from_path(root)))  # noqa: B023
        symbols = indexes[0].symbols
        locate = seconds(lambda: symbols.locate_index)  # noqa: B023
        graph = seconds(lambda: symbols.call_graph.calls)  # noqa: B023
        os.utime(root / symbols.code_paths[0])  # The server starts over with a new index, but the parsed files stay.
        edited = RepoSymbols(
            root, {chunk.file_path for chunk in indexes[0].chunks if chunk.language == "python"}, model
        )
        again = seconds(lambda: edited.call_graph.calls)  # noqa: B023
        index = symbols.locate_index
        query = statistics.median(seconds(lambda: index.locate(case.issue)) for _ in range(5))  # noqa: B023
        functions = sum(symbol.is_callable for symbol in index.table.symbols)
        added.append(locate)
        queries.append(query)
        cells = [f"{semble:.2f} s", f"{locate:.2f} s", f"{1000 * query:.0f} ms", f"{graph:.2f} s", f"{again:.2f} s"]
        print(f"| {repo} | {functions} | {' | '.join(cells)} |")
    print(f"\nlocate index: median {statistics.median(added):.2f} s, max {max(added):.2f} s", end="; ")
    print(f"query: median {1000 * statistics.median(queries):.0f} ms, max {1000 * max(queries):.0f} ms")


if __name__ == "__main__":
    main()
