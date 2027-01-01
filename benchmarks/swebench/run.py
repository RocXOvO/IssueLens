"""Rank code locations for SWE-bench issues and store the rankings.

Usage: python -m benchmarks.swebench.run dev [--workers 7] [--repos pydicom/pydicom] [--methods "BM25 (issue)"]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SEMBLE_CACHE_LOCATION", str(Path(__file__).resolve().parents[2] / "data" / "cache" / "semble"))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_variable, "2")  # Parallelism comes from processes.

import numpy as np  # noqa: E402

from benchmarks.swebench.bm25 import BM25  # noqa: E402
from benchmarks.swebench.graph_expansion import locate_with_graph  # noqa: E402
from benchmarks.swebench.snapshots import DATA, Case, Worktree, gold_labels, load_cases, shards  # noqa: E402
from semble import SembleIndex  # noqa: E402
from semble.index.dense import load_model  # noqa: E402
from semble.locate import LocateConfig, LocateIndex, LocateResult  # noqa: E402
from semble.locate.graph import CodeGraph  # noqa: E402
from semble.locate.issue import Issue, parse_issue  # noqa: E402
from semble.locate.locator import _document, is_test_or_example  # noqa: E402
from semble.locate.repo import RepoSymbols  # noqa: E402
from semble.locate.symbols import SymbolTable  # noqa: E402
from semble.types import SearchResult  # noqa: E402

DEPTH = 50  # Length of the stored rankings.
Ranking = dict[str, list[str]]  # {"files": [...], "functions": [...]}

FULL = LocateConfig()
TEXT_ONLY = replace(FULL, mention=0, member=0, location=0)
# Each step adds one change to the previous one. The first two use the whole issue as a single query. The first has
# semble's own equal weights and rank constant, so it differs from "semble raw (issue)" only in indexing functions.
STEPS: dict[str, LocateConfig] = {
    "1: function index": LocateConfig(
        sparse_title=1,
        sparse_prose=0,
        sparse_code=0,
        dense_title=1,
        dense_prose=0,
        mention=0,
        member=0,
        location=0,
        rrf_k=60,
        repo_rarity=False,
    ),
    "2: + tuned fusion": replace(TEXT_ONLY, repo_rarity=False),
    "3: + title/prose/code queries": replace(TEXT_ONLY, repo_rarity=False),
    "4: + term rarity in the repo": TEXT_ONLY,
    "5: + mentioned names": replace(FULL, location=0),
    "6: + paths and tracebacks (locate)": FULL,
}
WHOLE_ISSUE_STEPS = ("1: function index", "2: + tuned fusion")
ABLATIONS: dict[str, LocateConfig] = {
    "locate without dense": replace(FULL, dense_title=0, dense_prose=0),
    "locate without sparse": replace(FULL, sparse_title=0, sparse_prose=0, sparse_code=0),
    "locate without names": replace(FULL, mention=0, member=0),
    "locate without term rarity": replace(FULL, repo_rarity=False),
}
SEMBLE_VARIANTS = {
    "semble (issue)": ("issue", True),
    "semble (title)": ("title", True),
    "semble raw (issue)": ("issue", False),
    "semble raw (title)": ("title", False),
}
# The number of results asked for and a path filter change semble's candidate pool and boosts, and so even its first
# results. Each variant therefore runs with all of these, and the report keeps the best one for every metric.
RESULT_SIZES = (5, 10, 20, 50, 200)
SEMBLE_METHODS = {
    f"{name} top {size}{' filtered' if filtered else ''}": (query, rerank, filtered, size)
    for name, (query, rerank) in SEMBLE_VARIANTS.items()
    for filtered in (False, True)
    for size in RESULT_SIZES
}
BM25_METHODS = {"BM25 (issue)": "issue", "BM25 (title)": "title"}
GRAPH = "locate with graph expansion"
METHODS = [*BM25_METHODS, *SEMBLE_METHODS, *STEPS, *ABLATIONS, GRAPH]


def rank_semble(
    search: Callable[..., list[SearchResult]], table: SymbolTable, paths: list[str], query: str, size: int
) -> Ranking:
    """Rank with semble's own search for `size` results, mapping each chunk to the functions it overlaps.

    Results outside paths are dropped. Places that this leaves empty are filled from the searches for more results.
    """
    allowed = set(paths)
    files: dict[str, None] = {}
    functions: dict[str, None] = {}
    sizes = RESULT_SIZES[RESULT_SIZES.index(size) :]
    for chunk in (result.chunk for top_k in sizes for result in search(query, top_k=top_k)):
        if chunk.file_path not in allowed:
            continue
        path = chunk.file_path.replace("\\", "/")
        files[path] = None
        overlaps = []
        for i in table.in_file(path):
            symbol = table.symbols[i]
            lines = min(symbol.end_line, chunk.end_line) - max(symbol.start_line, chunk.start_line) + 1
            if symbol.is_callable and lines > 0:
                overlaps.append((-lines, symbol.start_line, symbol.id))
        functions.update((identifier, None) for _, _, identifier in sorted(overlaps))
    return {"files": list(files)[:DEPTH], "functions": list(functions)[:DEPTH]}


def rank_bm25(bm25: BM25, table: SymbolTable, query: str) -> Ranking:
    """Rank functions with BM25, and files by their best symbol."""
    order = np.argsort(-bm25.scores(query), kind="stable")
    ranked = [table.symbols[i] for i in order]
    return {
        "files": list(dict.fromkeys(symbol.file_path for symbol in ranked))[:DEPTH],
        "functions": list(dict.fromkeys(symbol.id for symbol in ranked if symbol.is_callable))[:DEPTH],
    }


def rank_locate(index: LocateIndex, issue: str | Issue, config: LocateConfig) -> Ranking:
    """Rank with the locator."""
    return to_ranking(index.locate(issue, top_k=DEPTH, config=config))


def rank_with_graph(index: LocateIndex, symbols: RepoSymbols, issue: str) -> Ranking:
    """Rank with the locator and the rejected graph expansion."""
    graph = CodeGraph(symbols.extract(symbols.code_paths, with_names=True))
    return to_ranking(locate_with_graph(index, graph, issue, top_k=DEPTH))


def to_ranking(result: LocateResult) -> Ranking:
    """Keep only the identifiers of a result."""
    return {
        "files": [path for path, _ in result.files],
        "functions": [location.symbol.id for location in result.functions],
    }


def run_shard(number: int, cases: list[Case], methods: list[str], save_indexes: bool) -> list[dict]:
    """Rank all cases of one shard in its own worktree."""
    load_model()  # Up front, so that it doesn't count as indexing time.
    worktree = Worktree(cases[0].clone, str(number))
    os.chdir(worktree.path)  # semble applies the ignore files between the working directory and the indexed root.
    rows = []
    for case in cases:
        gold_files, gold_functions = gold_labels(case)
        root = worktree.checkout(case.base_commit)
        index = SembleIndex.from_path(root)
        start = time.perf_counter()
        locate_index = index.symbols.locate_index
        index_seconds = time.perf_counter() - start
        # All methods search the same files: what semble indexes, minus tests and examples.
        paths = sorted({chunk.file_path for chunk in index.chunks if chunk.language == "python"})
        paths = [path for path in paths if not is_test_or_example(path.replace("\\", "/"))]

        issue = case.issue
        texts = {"issue": issue, "title": issue.strip().partition("\n")[0]}
        runners: dict[str, Callable[[], Ranking]] = {}
        table = locate_index.table
        documents = [_document(s, t) for file in table.files for s, t in zip(file.symbols, file.texts, strict=True)]
        bm25 = BM25(documents)
        for name, query in BM25_METHODS.items():
            runners[name] = partial(rank_bm25, bm25, table, texts[query])
        searches = {  # Cached, as the smaller sizes reuse the results of the larger ones.
            (rerank, filtered): lru_cache(None)(
                partial(index.search, rerank=rerank, filter_paths=paths if filtered else None)
            )
            for rerank in (True, False)
            for filtered in (True, False)
        }
        for name, (query, rerank, filtered, size) in SEMBLE_METHODS.items():
            runners[name] = partial(rank_semble, searches[rerank, filtered], table, paths, texts[query], size)
        for name, config in (STEPS | ABLATIONS).items():
            whole = Issue(issue, "", "") if name in WHOLE_ISSUE_STEPS else issue
            runners[name] = partial(rank_locate, locate_index, whole, config)
        runners[GRAPH] = partial(rank_with_graph, locate_index, index.symbols, issue)
        rankings, seconds = {}, {}
        for method in methods:
            start = time.perf_counter()
            rankings[method] = runners[method]()
            seconds[method] = time.perf_counter() - start
        rows.append(
            {
                "instance_id": case.instance_id,
                "repo": case.repo,
                "gold_files": gold_files,
                "gold_functions": gold_functions,
                "names_gold_function": any(f.rpartition("::")[2].rpartition(".")[2] in issue for f in gold_functions),
                "has_location": bool(locate_index._location_scores(parse_issue(issue)).any()),
                "rankings": rankings,
                "query_seconds": seconds,
                "index_seconds": index_seconds,
                "indexed_files": len(paths),
                "indexed_symbols": len(locate_index.table.symbols),
            }
        )
        if save_indexes:
            target = DATA / "cache" / "indexes" / f"{case.instance_id}.pkl"
            target.parent.mkdir(parents=True, exist_ok=True)
            locate_index._model = None  # type: ignore[assignment]  # shared, reloaded by the reader
            target.write_bytes(pickle.dumps((case, gold_files, gold_functions, locate_index)))
    return rows


def main() -> None:
    """Parse arguments and run all shards."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--methods", help="Comma-separated subset of the methods.")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--shard-size", type=int, default=16)
    parser.add_argument("--repos", help="Comma-separated repo names to run.")
    parser.add_argument("--save-indexes", action="store_true", help="Pickle the indexes for tuning.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = load_cases(args.split)
    if args.repos:
        cases = [case for case in cases if case.repo in args.repos.split(",")]
    methods = args.methods.split(",") if args.methods else METHODS
    work = list(shards(cases, args.shard_size))
    for number, shard in work:  # Up front, as `git worktree add` locks the clone.
        Worktree(shard[0].clone, str(number))
    # Start with the repos that take longest, so that no worker is left with a slow shard at the end.
    work.sort(key=lambda item: (item[1][0].repo not in ("django/django", "sympy/sympy"), -len(item[1])))
    output = args.output or DATA / "results" / f"{args.split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(run_shard, number, shard, methods, args.save_indexes): shard[0].repo for number, shard in work
        }
        for future in as_completed(futures):
            rows += future.result()
            print(f"{len(rows)}/{len(cases)} {futures[future]}", flush=True)
    rows.sort(key=lambda row: row["instance_id"])
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"wrote {output} in {time.perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
