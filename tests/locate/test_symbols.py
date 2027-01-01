import textwrap

import pytest

from semble.locate.symbols import extract_symbols, module_names


def _extract(source: str, path: str = "pkg/mod.py", module: str = "pkg.mod"):
    result = extract_symbols(textwrap.dedent(source), path, module)
    assert result is not None
    return result


def test_functions_methods_and_leftover_code_become_symbols() -> None:
    """Every function and method is a symbol; class and module bodies keep only what is left over."""
    result = _extract(
        '''\
        """Doc."""
        LIMIT = 3

        @decorate
        def top(x):
            def inner():
                return x
            return inner

        class Query(Base):
            """A query."""
            cached = True

            async def run(self):
                return 1

            class Meta:
                def label(self):
                    return "m"
        '''
    )
    spans = {s.qualname: (s.kind, s.start_line, s.end_line) for s in result.symbols}
    assert spans["top"] == ("function", 4, 8)  # starts at the decorator; the closure isn't a symbol of its own
    assert spans["Query.run"] == ("method", 14, 15)
    assert spans["Query.Meta.label"][0] == "method"
    assert "inner" not in spans and "top.inner" not in spans
    texts = dict(zip((s.qualname for s in result.symbols), result.texts, strict=True))
    assert "cached = True" in texts["Query"] and "return 1" not in texts["Query"]
    assert "LIMIT = 3" in texts[""] and "def top" not in texts[""]


def test_guarded_definitions_are_found() -> None:
    """Definitions inside if/try blocks count, including both branches."""
    result = _extract(
        """\
        try:
            import fast
        except ImportError:
            def fallback():
                pass
        if True:
            def chosen():
                pass
        else:
            def chosen():
                return 2
        """
    )
    assert [s.qualname for s in result.symbols if s.is_callable] == ["fallback", "chosen", "chosen"]


def test_line_numbers_ignore_form_feeds() -> None:
    """A form feed isn't a line break for the parser, so it must not shift the extracted text."""
    result = _extract("x = 1\n\x0c\ndef f():\n    return 'body'\n")
    (function,) = [i for i, s in enumerate(result.symbols) if s.is_callable]
    assert result.texts[function] == "def f():\n    return 'body'"


@pytest.mark.parametrize(
    ("path", "module", "statement", "name", "target"),
    [
        ("pkg/sub/mod.py", "pkg.sub.mod", "from . import a", "a", "pkg.sub.a"),
        ("pkg/sub/mod.py", "pkg.sub.mod", "from ..b import c as d", "d", "pkg.b.c"),
        ("pkg/sub/__init__.py", "pkg.sub", "from .b import c", "c", "pkg.sub.b.c"),
        ("pkg/mod.py", "pkg.mod", "import x.y", "x", "x"),
        ("pkg/mod.py", "pkg.mod", "import x.y as z", "z", "x.y"),
    ],
)
def test_imports_become_absolute(path: str, module: str, statement: str, name: str, target: str) -> None:
    """Relative imports are resolved against the package, which differs between modules and __init__ files."""
    assert _extract(statement, path, module).imports == {name: target}


def test_module_names_start_at_the_import_root() -> None:
    """Directories without an __init__.py, such as src/ or lib/, aren't part of the module name."""
    paths = ["lib/mpl/__init__.py", "lib/mpl/axes/__init__.py", "lib/mpl/axes/_base.py", "setup.py", "scripts/run.py"]
    assert module_names(paths) == {
        "lib/mpl/__init__.py": "mpl",
        "lib/mpl/axes/__init__.py": "mpl.axes",
        "lib/mpl/axes/_base.py": "mpl.axes._base",
        "setup.py": "setup",
        "scripts/run.py": "run",
    }


@pytest.mark.parametrize("source", ["print 'python 2'", "def f(:\n", "x = '\0'"])
def test_unparsable_files_are_skipped(source: str) -> None:
    """Files that aren't valid Python 3 yield None instead of failing the whole index."""
    assert extract_symbols(source, "a.py", "a") is None
