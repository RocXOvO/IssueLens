"""Symbols of an indexed repo on disk, parsed when first needed."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from functools import cached_property, lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from model2vec import StaticModel

from semble.index.files import read_file_text
from semble.locate.graph import CodeGraph
from semble.locate.locator import LocateIndex, LocateResult, is_test_or_example
from semble.locate.symbols import FileSymbols, Symbol, extract_symbols, module_names

logger = logging.getLogger(__name__)


@lru_cache(maxsize=20_000)
def _extract_file(path: Path, mtime_ns: int, file_path: str, module: str, with_names: bool) -> FileSymbols | None:
    """Parse a file. Cached by modification time, as an edit to one file makes the MCP server replace the whole index.

    :param path: Where to read the file.
    :param mtime_ns: Its modification time; only part of the cache key.
    :param file_path: Its repo-relative path.
    :param module: Its dotted module name.
    :param with_names: See `extract_symbols`.
    :return: The file's symbols, or None if it isn't valid Python 3.
    """
    return extract_symbols(read_file_text(path), file_path, module, with_names)


class RepoSymbols:
    """Answers questions about the functions of one repo.

    Issues are located among the repo's own code, while callers are looked up everywhere: a rename has to update the
    tests as well.
    """

    def __init__(self, root: Path, file_paths: Iterable[str], model: StaticModel) -> None:
        """Describe the Python files of a repo, given relative to its root. Nothing is read yet."""
        self._root = root
        self._paths = sorted({path.replace("\\", "/") for path in file_paths})
        self._model = model

    def extract(self, file_paths: Iterable[str], with_names: bool) -> list[FileSymbols]:
        """Parse files, skipping those that are gone or aren't valid Python 3."""
        files: list[FileSymbols] = []
        for path in file_paths:
            source = self._root / path
            try:
                extracted = _extract_file(source, source.stat().st_mtime_ns, path, self._modules[path], with_names)
            except OSError:  # Deleted since the repo was indexed.
                continue
            if extracted is None:
                logger.debug("Skipped %s, which isn't valid Python 3", path)
            else:
                files.append(extracted)
        return files

    @property
    def code_paths(self) -> list[str]:
        """Files that aren't tests or examples."""
        return [path for path in self._paths if not is_test_or_example(path)]

    @cached_property
    def _modules(self) -> dict[str, str]:
        """Dotted name of each file's module, also if the indexed directory is itself inside a package."""
        outside, prefix = self._root, ""
        while (outside / "__init__.py").is_file():
            outside, prefix = outside.parent, f"{outside.name}/{prefix}"
        # Empty files aren't indexed, and most __init__.py files are empty, so packages are looked up on disk.
        directories = {parent.as_posix() for path in self._paths for parent in PurePosixPath(prefix + path).parents}
        packages = {directory for directory in directories if (outside / directory / "__init__.py").is_file()}
        names = module_names((prefix + path for path in self._paths), packages)
        return {path: names[prefix + path] for path in self._paths}

    @cached_property
    def locate_index(self) -> LocateIndex:
        """Index of the repo's functions, without tests and examples."""
        return LocateIndex(self.extract(self.code_paths, with_names=False), self._model)

    @cached_property
    def call_graph(self) -> CodeGraph:
        """Call graph of the whole repo."""
        return CodeGraph(self.extract(self._paths, with_names=True))

    def callers(self, name: str) -> list[tuple[Symbol, list[Symbol]]]:
        """Return the definitions that a name refers to, each with the functions that call it.

        :param name: A function, method or class name, optionally qualified: ``filter``, ``QuerySet.filter`` or
            ``django.db.models.query.QuerySet.filter``.
        :return: Pairs of a definition and its callers, in file order.
        """
        graph = self.call_graph
        if (exact := graph.resolve(name)) is not None:
            definitions = [exact]
        else:
            last = name.rpartition(".")[2]
            definitions = [i for i in graph.named(last) if f".{graph.symbols[i].qualname}".endswith(f".{name}")]
        found = []
        for definition in definitions:
            symbol, target = graph.symbols[definition], definition
            if symbol.kind == "class" and (constructor := graph.find_method(definition, "__init__")) is not None:
                target = constructor  # Calls of a class are linked to its constructor.
            found.append((symbol, [graph.symbols[i] for i in graph.callers(target)]))
        return found


def _symbol_dict(symbol: Symbol) -> dict[str, Any]:
    return {
        "symbol": symbol.qualname or "<module>",
        "file_path": symbol.file_path,
        "start_line": symbol.start_line,
        "end_line": symbol.end_line,
    }


def format_locations(result: LocateResult) -> dict[str, Any]:
    """Render located functions and files as a JSONable object."""
    return {
        "functions": [
            {**_symbol_dict(location.symbol), "score": round(location.score, 3), "evidence": list(location.evidence)}
            for location in result.functions
        ],
        "files": [{"file_path": path, "score": round(score, 3)} for path, score in result.files],
    }


def format_callers(name: str, found: list[tuple[Symbol, list[Symbol]]]) -> dict[str, Any]:
    """Render definitions and their callers as a JSONable object."""
    return {
        "name": name,
        "definitions": [
            {**_symbol_dict(definition), "callers": [_symbol_dict(caller) for caller in callers]}
            for definition, callers in found
        ],
    }
