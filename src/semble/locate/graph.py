"""Link per-file symbols into a repo-wide graph of calls and inheritance."""

from __future__ import annotations

import io
import re
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import numpy.typing as npt

from semble.locate.names import UNKNOWN_RECEIVER
from semble.locate.symbols import FileSymbols, SymbolTable

_MAX_REEXPORT_HOPS = 8  # Packages re-export names through chains of __init__.py files, occasionally in a cycle.
_MAX_NAME_CANDIDATES = 3  # obj.method() on an unknown receiver is linked by name only if the name is this rare.
# Methods of common built-in types: on an unknown receiver, get() is far more likely dict.get than one of the repo's.
_BUILTIN_METHODS = frozenset(
    name
    for builtin in (str, bytes, int, float, list, tuple, dict, set, re.Pattern, re.Match, Path, io.TextIOWrapper)
    for name in dir(builtin)
) | frozenset(dir(np.ndarray))


@dataclass(frozen=True, slots=True)
class Edges:
    """A directed edge list over symbol indices."""

    sources: npt.NDArray[np.int64]
    targets: npt.NDArray[np.int64]
    weights: npt.NDArray[np.float32]


class CodeGraph(SymbolTable):
    """A symbol table that also knows the calls and base classes connecting its symbols.

    Python has no static types to rely on, so linking is best effort. A name is resolved through, in order: the
    enclosing class and its bases for ``self``/``cls``/``super()``, the module's own definitions, and its imports,
    following re-exports. Functions that are only referred to, such as callbacks and properties, count as called.
    A method call on an object of unknown type is linked by name if at most `_MAX_NAME_CANDIDATES` methods have that
    name and no built-in type does; the candidates then share one unit of weight.
    """

    def __init__(self, files: Iterable[FileSymbols]) -> None:
        """Link the given files, which must have been extracted with names."""
        super().__init__(files)
        self._by_location: dict[tuple[str, str], int] = {}  # (file, qualname) -> first definition
        self._methods: dict[str, list[int]] = defaultdict(list)
        for i, symbol in enumerate(self.symbols):
            self._by_location.setdefault((symbol.file_path, symbol.qualname), i)
            if symbol.kind == "method":
                self._methods[symbol.name].append(i)
        self._by_module: dict[str, FileSymbols] = {}
        for file in self.files:
            self._by_module.setdefault(file.module, file)
        self._bases: dict[int, list[int]] = self._link_bases()

    def find(self, file_path: str, qualname: str) -> int | None:
        """Return the symbol defined as qualname in a file."""
        return self._by_location.get((file_path, qualname))

    def callers(self, index: int) -> list[int]:
        """Return the symbols that call a symbol."""
        return sorted({int(i) for i in self.calls.sources[self.calls.targets == index]})

    def callees(self, index: int) -> list[int]:
        """Return the symbols a symbol calls."""
        return sorted({int(i) for i in self.calls.targets[self.calls.sources == index]})

    def find_method(self, class_index: int, name: str) -> int | None:
        """Find a method on a class or, breadth first, on its bases."""
        queue, seen = deque([class_index]), {class_index}
        while queue:
            current = queue.popleft()
            symbol = self.symbols[current]
            if (found := self.find(symbol.file_path, f"{symbol.qualname}.{name}")) is not None:
                return found
            for base in self._bases.get(current, ()):
                if base not in seen:
                    seen.add(base)
                    queue.append(base)
        return None

    def _link_bases(self) -> dict[int, list[int]]:
        links: dict[int, list[int]] = {}
        self._bases = links  # Resolving an inherited nested class may look at bases linked so far.
        for file in self.files:
            for qualname, names in file.bases.items():
                resolved = [self._resolve_in_file(file, name) for name in names]
                classes = [i for i in resolved if i is not None and self.symbols[i].kind == "class"]
                if classes and (index := self.find(file.file_path, qualname)) is not None:
                    links[index] = classes
        return links

    @cached_property
    def calls(self) -> Edges:
        """All calls between symbols, linked on first use."""
        sources: list[int] = []
        targets: list[int] = []
        weights: list[float] = []
        index = 0
        for file in self.files:
            for calls, references in zip(file.calls, file.references, strict=True):
                callees: dict[int, float] = {}
                for name in references:
                    found = self._resolve(file, index, name)
                    if found is not None and self.symbols[found].is_callable:
                        callees[found] = 1.0
                for name in calls:
                    callees.update(self._resolve_call(file, index, name))
                callees.pop(index, None)  # Recursion says nothing about other symbols.
                sources.extend([index] * len(callees))
                targets.extend(callees)
                weights.extend(callees.values())
                index += 1
        return Edges(
            np.array(sources, dtype=np.int64), np.array(targets, dtype=np.int64), np.array(weights, dtype=np.float32)
        )

    def _resolve_call(self, file: FileSymbols, caller: int, name: str) -> dict[int, float]:
        """Return the possible targets of a call with their weights."""
        if (found := self._resolve(file, caller, name)) is not None:
            # Calling a class runs its constructor, which is where the behavior is.
            if self.symbols[found].kind == "class" and (init := self.find_method(found, "__init__")) is not None:
                found = init
            return {found: 1.0}
        receiver, _, method = name.rpartition(".")
        if receiver in (UNKNOWN_RECEIVER, "self", "cls", "super") and method not in _BUILTIN_METHODS:
            candidates = self._methods.get(method, ())
            if 0 < len(candidates) <= _MAX_NAME_CANDIDATES:
                return {candidate: 1.0 / len(candidates) for candidate in candidates}
        return {}

    def _resolve(self, file: FileSymbols, user: int, name: str) -> int | None:
        """Resolve a name used inside a symbol."""
        head, _, member = name.partition(".")
        owner = self.symbols[user].owner
        if head in ("self", "cls", "super"):
            class_index = self.find(file.file_path, owner) if owner else None
            if class_index is None:
                return None
            if not member:
                return class_index if head == "cls" else None
            starts = self._bases.get(class_index, []) if head == "super" else [class_index]
            return next((found for start in starts if (found := self.find_method(start, member)) is not None), None)
        return None if head == UNKNOWN_RECEIVER else self._resolve_in_file(file, name)

    def _resolve_in_file(self, file: FileSymbols, name: str) -> int | None:
        """Resolve a dotted name as seen from a file's module scope."""
        head, _, rest = name.partition(".")
        if self.find(file.file_path, head) is not None:
            return self._resolve_member(file, name)
        if (target := file.imports.get(head)) is not None:
            return self.resolve(f"{target}.{rest}" if rest else target)
        return None

    def resolve(self, name: str, hops: int = 0) -> int | None:
        """Resolve an absolute dotted name such as ``django.db.models.QuerySet.filter``, following re-exports."""
        if hops > _MAX_REEXPORT_HOPS:
            return None
        parts = name.split(".")
        for split in range(len(parts), 0, -1):
            file = self._by_module.get(".".join(parts[:split]))
            if file is None:
                continue
            member = ".".join(parts[split:])
            if not member:
                return self.find(file.file_path, "")
            if (found := self._resolve_member(file, member)) is not None:
                return found
            head, _, rest = member.partition(".")
            target = file.imports.get(head)
            if target is None:
                return None
            return self.resolve(f"{target}.{rest}" if rest else target, hops + 1)
        return None

    def _resolve_member(self, file: FileSymbols, member: str) -> int | None:
        """Resolve a qualified name inside a file, looking up methods on base classes."""
        if (found := self.find(file.file_path, member)) is not None:
            return found
        owner, _, method = member.rpartition(".")
        if owner and (class_index := self.find(file.file_path, owner)) is not None:
            return self.find_method(class_index, method)
        return None
