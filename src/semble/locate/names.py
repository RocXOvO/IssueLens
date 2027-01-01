"""Find the names a piece of Python code uses, and what is known about the objects behind them."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TypeAlias

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
UNKNOWN_RECEIVER = "?"  # Stands for an object of unknown type, as in ``build().run()``.


def dotted_name(node: ast.expr) -> str | None:
    """Return ``a.b.c`` for a name or attribute chain, ``?.c`` if it starts from another expression, else None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "super" and parts:
        parts.append("super")
    elif parts:
        parts = [parts[0], UNKNOWN_RECEIVER]
    return ".".join(reversed(parts)) or None


def import_targets(tree: ast.Module, module: str, is_package: bool) -> dict[str, str]:
    """Map every locally bound import to its absolute target, including imports made inside functions."""
    targets: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    targets[alias.asname] = alias.name
                else:
                    root = alias.name.partition(".")[0]
                    targets[root] = root
        elif isinstance(node, ast.ImportFrom):
            source = node.module or ""
            if node.level:
                # Level 1 is the containing package: the module itself for an __init__.py, its parent otherwise.
                ancestors = module.split(".") if module else []
                drop = node.level - 1 if is_package else node.level
                ancestors = ancestors[: len(ancestors) - drop] if drop else ancestors
                source = ".".join([*ancestors, source] if source else ancestors)
            for alias in node.names:
                if alias.name != "*":
                    targets[alias.asname or alias.name] = f"{source}.{alias.name}" if source else alias.name
    return targets


def used_names(nodes: Iterable[ast.AST]) -> tuple[list[str], list[str]]:
    """Return the distinct names that are called, or applied as decorators, and those that are only referred to.

    :param nodes: Nodes in the order of `ast.walk`: parents first, so that a call is seen before its function.
    :return: Called names and other names.
    """
    calls: dict[str, None] = {}
    references: dict[str, None] = {}
    called: set[int] = set()
    for node in nodes:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Call):
            targets = [node.func]
        elif isinstance(node, (*FUNCTION_NODES, ast.ClassDef)):
            targets = [d for d in node.decorator_list if not isinstance(d, ast.Call)]
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            if id(node) not in called and (name := dotted_name(node)):
                references[name] = None
        for target in targets:
            called.add(id(target))
            if name := dotted_name(target):
                calls[name] = None
    return list(calls), list(references)


def _annotated_type(node: ast.expr | None) -> str | None:
    """Return the class that an annotation names, looking through strings, Optional and unions with None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            node = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        options = [option for side in (node.left, node.right) if (option := _annotated_type(side))]
        return options[0] if len(options) == 1 else None
    if isinstance(node, ast.Subscript):
        outer = dotted_name(node.value)
        return _annotated_type(node.slice) if outer and outer.rpartition(".")[2] == "Optional" else outer
    return dotted_name(node) if isinstance(node, (ast.Name, ast.Attribute)) else None


def _created_type(node: ast.expr | None, types: Mapping[str, str]) -> str | None:
    """Return the class of a new object: ``Query(...)``, or ``Query.from_sql(...)`` as its class method.

    Classes are recognized by their capitalized name, since the file may import them from anywhere.
    """
    if isinstance(node, ast.Await):
        node = node.value
    if isinstance(node, ast.Name):
        return types.get(node.id)
    if isinstance(node, ast.Call) and (name := dotted_name(node.func)):
        while name:
            if name.rpartition(".")[2].lstrip("_")[:1].isupper():
                return name
            name = name.rpartition(".")[0]
    return None


def _assignments(nodes: Iterable[ast.AST]) -> Iterator[tuple[ast.expr, ast.expr | None, ast.expr | None]]:
    """Yield the (target, annotation, value) of every simple assignment and ``with ... as`` among the nodes."""
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            yield node.targets[0], None, node.value
        elif isinstance(node, ast.AnnAssign):
            yield node.target, node.annotation, node.value
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    yield item.optional_vars, None, item.context_expr


def _variable_types(arguments: ast.arguments, nodes: list[ast.AST]) -> dict[str, str]:
    """Map a function's parameters and local variables to their class, or to UNKNOWN_RECEIVER.

    Unknown ones are listed because they hide a module-level function or import of the same name.
    """
    parameters = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    types = {parameter.arg: _annotated_type(parameter.annotation) or UNKNOWN_RECEIVER for parameter in parameters}
    for target, annotation, value in _assignments(nodes):
        if isinstance(target, ast.Name):
            found = _annotated_type(annotation) or _created_type(value, types)
            if found or target.id not in types:
                types[target.id] = found or UNKNOWN_RECEIVER
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):  # Loops, comprehensions, unpacking.
            types.setdefault(node.id, UNKNOWN_RECEIVER)
    for name in ("self", "cls"):
        types.pop(name, None)  # Resolved through the enclosing class.
    return types


@dataclass(slots=True)
class Function:
    """A function with everything below it, walked once because several steps need it."""

    node: FunctionNode
    nodes: list[ast.AST]
    variables: dict[str, str]

    @classmethod
    def read(cls, node: FunctionNode) -> Function:
        """Walk a function."""
        nodes = list(ast.walk(node))
        return cls(node, nodes, _variable_types(node.args, nodes))


def attribute_types(body: list[ast.stmt], functions: Mapping[int, Function]) -> dict[str, str]:
    """Map a class's attributes to their class, from annotations and from what its methods assign to ``self``."""
    types: dict[str, str] = {}
    for child in body:
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name):
            if found := _annotated_type(child.annotation):
                types[child.target.id] = found
        elif isinstance(child, FUNCTION_NODES):
            if any((dotted_name(d) or "").endswith("property") for d in child.decorator_list):
                if found := _annotated_type(child.returns):
                    types.setdefault(child.name, found)
            function = functions[id(child)]
            for target, annotation, value in _assignments(function.nodes):
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    found = _annotated_type(annotation) or _created_type(value, function.variables)
                    if found and found != UNKNOWN_RECEIVER:
                        types.setdefault(target.attr, found)
    return types


def with_types(names: list[str], variables: Mapping[str, str], attributes: Mapping[str, str]) -> tuple[str, ...]:
    """Replace variables and attributes of ``self`` by their class; drop variables that are used on their own."""
    result: dict[str, None] = {}
    for name in names:
        head, _, rest = name.partition(".")
        if head in variables:
            if not rest:
                continue
            name = f"{variables[head]}.{rest}"
        elif head in ("self", "cls") and rest.partition(".")[2]:
            attribute, _, member = rest.partition(".")
            name = f"{attributes.get(attribute, UNKNOWN_RECEIVER)}.{member}"
        result[name] = None
    return tuple(result)
