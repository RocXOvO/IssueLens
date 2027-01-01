"""Check statically resolved callers against the calls that actually happen while semble's test suite runs.

Calls are recorded in two codebases: semble, whose code was used to improve the resolution rules, and pytest, which
executes the tests and was not looked at.

Usage: python -m benchmarks.call_graph [--show-errors]
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path
from types import FrameType

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("SEMBLE_CACHE_LOCATION", str(ROOT / "data" / "cache" / "semble"))

import _pytest  # noqa: E402
import pytest  # noqa: E402

from semble import SembleIndex  # noqa: E402
from semble.locate.graph import CodeGraph  # noqa: E402
from semble.utils import resolve_chunk  # noqa: E402

CodeLocation = tuple[str, int]  # (file, first line)
PYTEST = Path(_pytest.__file__).resolve().parent
CODEBASES = {  # name -> (indexed root, directories whose calls are recorded)
    "semble": (ROOT, (ROOT / "src", ROOT / "tests")),
    "pytest (held out)": (PYTEST, (PYTEST,)),
}


class CallRecorder:
    """Pytest plugin that stores every (caller, callee) pair of functions defined in this repo."""

    def __init__(self, output: Path) -> None:
        """Write the calls to output when the test session ends."""
        self._output = output
        self._calls: set[tuple[CodeLocation, CodeLocation]] = set()
        self._groups = [tuple(map(str, directories)) for _, directories in CODEBASES.values()]

    def _profile(self, frame: FrameType, event: str, _: object) -> None:
        code, caller = frame.f_code, frame.f_back
        if event != "call" or caller is None:
            return
        if code.co_flags & inspect.CO_GENERATOR and frame.f_lasti > 2:
            return  # A resumed generator; only its start is a call.
        for prefixes in self._groups:
            if code.co_filename.startswith(prefixes) and caller.f_code.co_filename.startswith(prefixes):
                self._calls.add(
                    ((caller.f_code.co_filename, caller.f_lineno), (code.co_filename, code.co_firstlineno)),
                )

    def pytest_sessionstart(self) -> None:
        """Start recording, in threads as well."""
        threading.setprofile(self._profile)
        sys.setprofile(self._profile)

    def pytest_sessionfinish(self) -> None:
        """Stop recording and write the calls."""
        sys.setprofile(None)
        threading.setprofile(None)  # type: ignore[arg-type]
        self._output.write_text(json.dumps(sorted(self._calls)), encoding="utf-8")


def record_calls() -> set[tuple[CodeLocation, CodeLocation]]:
    """Run the test suite in a process of its own, as some tests leave threads behind that exit it."""
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "calls.json"
        subprocess.run([sys.executable, "-m", "benchmarks.call_graph", "--record", str(output)], cwd=ROOT, check=False)
        return {((a, b), (c, d)) for (a, b), (c, d) in json.loads(output.read_text(encoding="utf-8"))}


def to_edges(calls: set[tuple[CodeLocation, CodeLocation]], graph: CodeGraph, root: Path) -> set[tuple[int, int]]:
    """Map recorded code locations inside root to pairs of distinct symbols.

    A call made by a closure counts for the function around it. Calls of closures are left out: they aren't symbols.
    """
    edges = set()
    for (caller_file, caller_line), (callee_file, callee_line) in calls:
        if not Path(callee_file).is_relative_to(root) or not Path(caller_file).is_relative_to(root):
            continue
        caller = graph.at_line(Path(caller_file).relative_to(root).as_posix(), caller_line)
        callee = graph.at_line(Path(callee_file).relative_to(root).as_posix(), callee_line)
        if caller is None or callee is None or caller == callee:
            continue
        if graph.symbols[callee].is_callable and graph.symbols[callee].start_line == callee_line:
            edges.add((caller, callee))
    return edges


def related_callers(index: SembleIndex, graph: CodeGraph, callee: int, top_k: int) -> set[int]:
    """Return the functions overlapping the chunks that semble's find_related returns for a function."""
    symbol = graph.symbols[callee]
    chunk = resolve_chunk(index.chunks, symbol.file_path, symbol.start_line)
    if chunk is None:
        return set()
    found = set()
    for result in index.find_related(chunk, top_k=top_k):
        path = result.chunk.file_path.replace("\\", "/")
        found |= {
            i
            for i in graph.in_file(path)
            if graph.symbols[i].start_line <= result.chunk.end_line
            and graph.symbols[i].end_line >= result.chunk.start_line
        }
    return found - {callee}


def evaluate(name: str, calls: set[tuple[CodeLocation, CodeLocation]], show_errors: bool) -> None:
    """Print recall and precision for one codebase."""
    root, directories = CODEBASES[name]
    inside = {pair for pair in calls if all(any(Path(file).is_relative_to(d) for d in directories) for file, _ in pair)}
    os.chdir(root)  # semble applies the ignore files between the working directory and root, which skip .venv.
    index = SembleIndex.from_path(root)
    graph = index.symbols.call_graph
    actual = to_edges(inside, graph, root)
    callees = {callee for _, callee in actual}
    ran = {caller for caller, _ in actual} | callees
    # A function that never ran says nothing about its calls, so only edges between observed functions are judged.
    # A resolved call that didn't happen may still be right (an untested branch), so precision is a lower bound.
    static = {
        (int(s), int(t))
        for s, t in zip(graph.calls.sources, graph.calls.targets, strict=True)
        if int(s) in ran and int(t) in callees
    }
    hits = len(actual & static)
    print(f"\n{name}: {len(actual)} observed calls of {len(callees)} functions")
    print(f"  call graph             recall {hits / len(actual):6.1%}  precision >= {hits / len(static):.1%}")
    by_callee = defaultdict(set)
    for caller, callee in actual:
        by_callee[callee].add(caller)
    for top_k in (5, 10):
        found = {callee: related_callers(index, graph, callee, top_k) for callee in by_callee}
        hits = sum(len(found[callee] & callers) for callee, callers in by_callee.items())
        returned = max(sum(len(functions) for functions in found.values()), 1)
        print(f"  find_related (top {top_k:2})  recall {hits / len(actual):6.1%}  precision    {hits / returned:.1%}")
    if show_errors:
        symbols = graph.symbols
        for title, edges in (("missed", actual - static), ("not observed", static - actual)):
            print(f"\n{title} ({len(edges)}):")
            for caller, callee in sorted(edges, key=lambda edge: (symbols[edge[1]].id, symbols[edge[0]].id)):
                print(f"  {symbols[caller].id} -> {symbols[callee].id}")


def main() -> None:
    """Record calls, then evaluate both codebases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-errors", action="store_true")
    parser.add_argument("--record", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.record:
        options = ["tests", "-q", "--tb=no", "--no-header", "-o", "addopts=", "-p", "no:cacheprovider"]
        pytest.main([*options, "-W", "ignore"], plugins=[CallRecorder(args.record)])
        return
    calls = record_calls()
    for name in CODEBASES:
        evaluate(name, calls, args.show_errors)


if __name__ == "__main__":
    main()
