"""Extract function-level symbols and their raw references from Python source with the standard library AST.

semble chunks files by size, so a chunk has no identity: it can hold half a function or four small ones. Issue
localization needs answers such as "``QuerySet.filter`` in ``query.py``", so here every function, method, class body
and module body becomes one symbol, together with the names it uses, imports and inherits from. Names stay relative to
their file; `semble.locate.graph` links them across files.
"""

from __future__ import annotations

import ast
import re
import warnings
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

from semble.locate.names import (
    FUNCTION_NODES,
    Function,
    FunctionNode,
    attribute_types,
    dotted_name,
    import_targets,
    used_names,
    with_types,
)

SymbolKind: TypeAlias = Literal["function", "method", "class", "module"]

_NEWLINE_RE = re.compile(r"\r\n|\r|\n")  # What the parser counts as a line; str.splitlines also splits on form feeds.


@dataclass(frozen=True, slots=True)
class Symbol:
    """A function, method, class body or module body."""

    file_path: str
    qualname: str  # "QuerySet.filter"; empty for a module body
    kind: SymbolKind
    start_line: int  # includes decorators
    end_line: int

    @property
    def id(self) -> str:
        """Repo-wide identifier. Redefinitions, such as a property and its setter, share one."""
        return f"{self.file_path}::{self.qualname}"

    @property
    def name(self) -> str:
        """Last component of the qualified name."""
        return self.qualname.rpartition(".")[2]

    @property
    def owner(self) -> str:
        """Qualified name of the enclosing class, or an empty string."""
        return self.qualname.rpartition(".")[0]

    @property
    def is_callable(self) -> bool:
        """Whether this is a function or method, the unit that localization ranks."""
        return self.kind in ("function", "method")


@dataclass(slots=True)
class FileSymbols:
    """Everything extracted from one file. `texts`, `calls` and `references` are parallel to `symbols`.

    Everything after `texts` stays empty unless names were asked for. In calls and references, a variable whose class
    is known is replaced by that class: with ``index: SembleIndex``, ``index.search()`` is stored as
    ``SembleIndex.search``.
    """

    file_path: str
    module: str
    symbols: list[Symbol] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    references: list[tuple[str, ...]] = field(default_factory=list)  # names used without calling them
    imports: dict[str, str] = field(default_factory=dict)  # local name -> absolute dotted target
    bases: dict[str, tuple[str, ...]] = field(default_factory=dict)  # class qualname -> base names as written


def module_names(file_paths: Iterable[str], packages: Collection[str] | None = None) -> dict[str, str]:
    """Map each file to the dotted name it is imported as.

    The import root is the closest ancestor directory that isn't a package, so ``lib/matplotlib/axes/_axes.py``
    becomes ``matplotlib.axes._axes`` and source layouts such as ``src/`` need no configuration.

    :param file_paths: Repo-relative paths with forward slashes.
    :param packages: Directories with an ``__init__.py``. Taken from file_paths by default, which is only right if
        those include empty files.
    :return: A dotted name per path.
    """
    paths = list(file_paths)
    if packages is None:
        packages = {path.rpartition("/")[0] for path in paths if path.rpartition("/")[2] == "__init__.py"}
    names: dict[str, str] = {}
    for path in paths:
        directory, _, filename = path.rpartition("/")
        parts = [] if filename == "__init__.py" else [filename.removesuffix(".py")]
        while directory in packages and directory:
            directory, _, package = directory.rpartition("/")
            parts.append(package)
        names[path] = ".".join(reversed(parts))
    return names


def _definitions(body: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield a body's statements, looking inside if/try/with blocks that guard definitions."""
    for node in body:
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            nested = [*node.body, *getattr(node, "orelse", []), *getattr(node, "finalbody", [])]
            for handler in getattr(node, "handlers", []):
                nested.extend(handler.body)
            if any(isinstance(child, (*FUNCTION_NODES, ast.ClassDef)) for child in nested):
                yield from _definitions(nested)
                continue
        yield node


def _start_line(node: FunctionNode | ast.ClassDef) -> int:
    """Return the line of the first decorator, or of the definition itself."""
    return min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])


class _Extractor:
    """Collects the symbols of one parsed file."""

    def __init__(self, result: FileSymbols, lines: list[str], with_names: bool) -> None:
        """Write symbols of a file with the given source lines to result."""
        self._result = result
        self._lines = lines
        self._with_names = with_names

    def _source(self, start_line: int, end_line: int) -> str:
        return "\n".join(self._lines[start_line - 1 : end_line])

    def _add_names(self, nodes: Iterable[ast.AST], variables: Mapping[str, str], attributes: Mapping[str, str]) -> None:
        calls, references = used_names(nodes)
        self._result.calls.append(with_types(calls, variables, attributes))
        self._result.references.append(with_types(references, variables, attributes))

    def add_scope(self, body: list[ast.stmt], qualname: str, span: tuple[int, int], header: str) -> None:
        """Add a class or module: its functions, its nested classes, and a symbol for the statements left over."""
        body = list(_definitions(body))
        functions: dict[int, Function] = {}
        attributes: dict[str, str] = {}
        if self._with_names:
            functions = {id(n): Function.read(n) for n in body if isinstance(n, FUNCTION_NODES)}
            attributes = attribute_types(body, functions) if qualname else {}
        rest: list[ast.stmt] = []
        prefix = f"{qualname}." if qualname else ""
        for node in body:
            if isinstance(node, FUNCTION_NODES):
                start, end = _start_line(node), node.end_lineno or node.lineno
                kind: SymbolKind = "method" if qualname else "function"
                self._result.symbols.append(Symbol(self._result.file_path, prefix + node.name, kind, start, end))
                self._result.texts.append(self._source(start, end))
                if self._with_names:
                    function = functions[id(node)]
                    self._add_names(function.nodes, function.variables, attributes)
            elif isinstance(node, ast.ClassDef):
                self._add_class(node, prefix + node.name)
            else:
                rest.append(node)
        text = "\n".join([header, *(self._source(_first_line(node), node.end_lineno or node.lineno) for node in rest)])
        self._result.symbols.append(Symbol(self._result.file_path, qualname, "class" if qualname else "module", *span))
        self._result.texts.append(text.strip())
        if self._with_names:
            self._add_names((node for statement in rest for node in ast.walk(statement)), {}, {})

    def _add_class(self, node: ast.ClassDef, qualname: str) -> None:
        if self._with_names:
            self._result.bases[qualname] = tuple(filter(None, map(dotted_name, node.bases)))
        start, end = _start_line(node), node.end_lineno or node.lineno
        signature = self._source(start, max(node.lineno, _first_line(node.body[0]) - 1))
        self.add_scope(node.body, qualname, (start, end), signature)


def _first_line(node: ast.stmt) -> int:
    """Return the first line of a statement, including decorators."""
    return _start_line(node) if isinstance(node, (*FUNCTION_NODES, ast.ClassDef)) else node.lineno


def extract_symbols(source: str, file_path: str, module: str, with_names: bool = True) -> FileSymbols | None:
    """Parse one file, or return None if it isn't valid Python (e.g. a Python 2 file or a template).

    :param source: The file's source code.
    :param file_path: Repo-relative path with forward slashes.
    :param module: The dotted name the file is imported as, see `module_names`.
    :param with_names: Also extract the names that symbols use, which takes several times longer than parsing.
    :return: The file's symbols.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Invalid escape sequences in indexed code aren't ours to report.
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    result = FileSymbols(file_path, module)
    if with_names:
        result.imports = import_targets(tree, module, file_path.rpartition("/")[2] == "__init__.py")
    lines = _NEWLINE_RE.split(source)
    _Extractor(result, lines, with_names).add_scope(tree.body, "", (1, max(len(lines), 1)), "")
    return result


class SymbolTable:
    """The symbols of a repo with the lookups that need nothing but their names and positions."""

    def __init__(self, files: Iterable[FileSymbols]) -> None:
        """Collect the symbols of the given files. A symbol is identified by its index in `symbols`."""
        self.files = list(files)
        self.symbols: list[Symbol] = [symbol for file in self.files for symbol in file.symbols]
        self._by_name: dict[str, list[int]] = defaultdict(list)
        self._by_file: dict[str, list[int]] = defaultdict(list)
        for i, symbol in enumerate(self.symbols):
            self._by_file[symbol.file_path].append(i)
            if symbol.kind != "module":
                self._by_name[symbol.name].append(i)

    @property
    def file_paths(self) -> Iterable[str]:
        """Paths of all files."""
        return self._by_file.keys()

    def named(self, name: str) -> Sequence[int]:
        """Return the symbols whose last name component is name."""
        return self._by_name.get(name, ())

    def in_file(self, file_path: str) -> Sequence[int]:
        """Return the symbols of a file."""
        return self._by_file.get(file_path, ())

    def at_line(self, file_path: str, line: int) -> int | None:
        """Return the innermost symbol that contains a line of a file."""
        best: int | None = None
        for i in self.in_file(file_path):
            symbol = self.symbols[i]
            if symbol.start_line <= line <= symbol.end_line and (
                best is None or symbol.start_line >= self.symbols[best].start_line and symbol.kind != "module"
            ):
                best = i
        return best

    def members_of(self, class_index: int) -> list[int]:
        """Return the symbols defined directly in a class."""
        owner = self.symbols[class_index]
        return [i for i in self.in_file(owner.file_path) if self.symbols[i].owner == owner.qualname]
