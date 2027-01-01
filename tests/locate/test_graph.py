import textwrap

from semble.locate.graph import CodeGraph
from semble.locate.symbols import extract_symbols, module_names


def _graph(files: dict[str, str]) -> CodeGraph:
    modules = module_names(files)
    extracted = [extract_symbols(textwrap.dedent(source), path, modules[path]) for path, source in files.items()]
    return CodeGraph([file for file in extracted if file is not None])


def _callees(graph: CodeGraph, path: str, qualname: str) -> set[str]:
    index = graph.find(path, qualname)
    assert index is not None
    return {graph.symbols[i].id for i in graph.callees(index)}


PACKAGE = {
    "src/pkg/__init__.py": "from .base import Base as Root\nfrom .util import helper\n",
    "src/pkg/base.py": """\
        class Base:
            def __init__(self):
                self.reset()
            def reset(self):
                pass
            def run(self):
                return self.step()
            def step(self):
                return 0
        """,
    "src/pkg/util.py": "def helper(a):\n    return a\n",
    "src/pkg/impl.py": """\
        import pkg
        from . import Root

        class Impl(Root):
            def step(self):
                pkg.helper(1)
                return super().step()

        def main():
            return Impl()
        """,
}


def test_calls_are_linked_across_files() -> None:
    """Imports, re-exports through __init__.py and super() lead to the defining file."""
    graph = _graph(PACKAGE)
    assert _callees(graph, "src/pkg/impl.py", "Impl.step") == {
        "src/pkg/util.py::helper",
        "src/pkg/base.py::Base.step",
    }


def test_instantiation_links_to_the_inherited_constructor() -> None:
    """Calling a class runs __init__, here the one of its base."""
    assert _callees(_graph(PACKAGE), "src/pkg/impl.py", "main") == {"src/pkg/base.py::Base.__init__"}


def test_callers_mirror_callees() -> None:
    """The caller lookup is the inverse of the callee lookup."""
    graph = _graph(PACKAGE)
    step = graph.find("src/pkg/base.py", "Base.step")
    assert step is not None
    assert {graph.symbols[i].qualname for i in graph.callers(step)} == {"Base.run", "Impl.step"}


def test_unknown_receivers_are_linked_only_for_rare_names() -> None:
    """obj.method() is linked by name if few methods have it, sharing the weight, and ignored if many do."""
    files = {f"m{i}.py": "class C:\n    def common(self): pass\n" for i in range(4)}
    files |= {f"r{i}.py": "class D:\n    def rare(self): pass\n" for i in range(2)}
    files["use.py"] = "def go(obj):\n    obj.common()\n    obj.rare()\n"
    graph = _graph(files)
    assert _callees(graph, "use.py", "go") == {"r0.py::D.rare", "r1.py::D.rare"}
    assert graph.calls.weights.tolist() == [0.5, 0.5]


def test_receiver_types_come_from_annotations_and_constructors() -> None:
    """A variable's class is known from its annotation or its constructor, and decides which method is called."""
    classes = "class {0}:\n    def get(self): pass\n    @classmethod\n    def make(cls): return cls()\n"
    files = {
        "a.py": classes.format("A"),
        "b.py": classes.format("B"),
        "use.py": """\
            from a import A
            from b import B

            def annotated(x: A | None): x.get()
            def quoted(x: "B"): x.get()
            def constructed():
                x = B()
                x.get()
            def alternative():
                with A.make() as x:
                    x.get()
            def unknown(x): x.get()

            class Holder:
                item: A
                def __init__(self): self.other = B()
                def first(self): self.item.get()
                def second(self): self.other.get()
            """,
    }
    graph = _graph(files)
    expected = {
        "annotated": {"a.py::A.get"},
        "quoted": {"b.py::B.get"},
        "constructed": {"b.py::B", "b.py::B.get"},  # B has no constructor, so the class itself is linked.
        "alternative": {"a.py::A.make", "a.py::A.get"},
        "unknown": set(),  # Most likely dict.get.
        "Holder.first": {"a.py::A.get"},
        "Holder.second": {"b.py::B.get"},
    }
    assert {name: _callees(graph, "use.py", name) for name in expected} == expected


def test_local_names_hide_module_level_ones() -> None:
    """A parameter or loop variable named like a function isn't that function."""
    files = {"a.py": "def run(): pass\ndef f(run): run()\ndef g(xs):\n    for run in xs: run()\ndef h(): run()\n"}
    graph = _graph(files)
    assert [_callees(graph, "a.py", name) for name in "fgh"] == [set(), set(), {"a.py::run"}]


def test_properties_and_callbacks_count_as_calls() -> None:
    """Renaming a property or a function passed as a value breaks its users as well."""
    source = """\
        class Box:
            @property
            def size(self): return 1
            def area(self): return self.size ** 2
            def copy(self): return self.__class__()
            @classmethod
            def empty(cls): return cls()
            def __init__(self): pass

        def convert(x): return x
        def use(xs): return map(convert, xs)
        """
    graph = _graph({"a.py": source})
    assert _callees(graph, "a.py", "Box.area") == {"a.py::Box.size"}
    assert _callees(graph, "a.py", "Box.empty") == {"a.py::Box.__init__"}
    assert _callees(graph, "a.py", "use") == {"a.py::convert"}


def test_methods_of_external_modules_are_not_guessed() -> None:
    """np.rare() is numpy's business even if exactly one class in the repo has a method of that name."""
    graph = _graph({"a.py": "import np\nclass C:\n    def rare(self): pass\ndef f(): np.rare()\n"})
    assert _callees(graph, "a.py", "f") == set()


def test_import_cycles_terminate() -> None:
    """Two packages re-exporting a missing name from each other must not recurse forever."""
    graph = _graph(
        {"a.py": "from b import x\n", "b.py": "from a import x\n", "c.py": "import a\ndef f():\n    a.x()\n"}
    )
    assert graph.resolve("a.x") is None


def test_inheritance_cycles_terminate() -> None:
    """Invalid but parsable code can have classes that inherit from each other."""
    graph = _graph({"a.py": "class A(B):\n    def f(self): self.g()\nclass B(A):\n    pass\n"})
    assert _callees(graph, "a.py", "A.f") == set()


def test_at_line_returns_the_innermost_symbol() -> None:
    """A line inside a method belongs to the method, not to its class or module."""
    graph = _graph(PACKAGE)
    found = graph.at_line("src/pkg/base.py", 7)
    assert found is not None and graph.symbols[found].qualname == "Base.run"
    assert graph.at_line("src/pkg/base.py", 999) is None
