import os
from pathlib import Path
from textwrap import dedent
from unittest.mock import MagicMock, patch

from semble.locate.repo import RepoSymbols, format_callers, format_locations
from semble.locate.symbols import extract_symbols

FILES = {
    "src/shop/__init__.py": "",
    "src/shop/cart/__init__.py": "",
    "src/shop/cart/total.py": """\
        def add_tax(price):
            return price * 1.2

        class Cart:
            def total(self): pass
        """,
    "src/shop/api.py": """\
        from shop.cart.total import Cart, add_tax

        def checkout():
            Cart()
            return add_tax(1)
        """,
    "tests/test_total.py": """\
        from shop.cart.total import add_tax

        def test_tax():
            assert add_tax(1)
        """,
    "legacy.py": "print 'python 2'",
}


def _repo(root: Path, model: MagicMock) -> RepoSymbols:
    for path, source in FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(dedent(source), encoding="utf-8")
    # semble doesn't index empty files, and a file can disappear after indexing.
    indexed = [path.replace("/", "\\") for path, source in FILES.items() if source] + ["gone.py"]
    return RepoSymbols(root, indexed, model)


def test_callers_cross_packages_with_empty_init_files(tmp_path: Path, mock_model: MagicMock) -> None:
    """Packages are recognized on disk, as their empty __init__.py files are missing from the index."""
    ((definition, callers),) = _repo(tmp_path, mock_model).callers("add_tax")
    assert definition.id == "src/shop/cart/total.py::add_tax"
    assert [caller.id for caller in callers] == ["src/shop/api.py::checkout", "tests/test_total.py::test_tax"]


def test_callers_when_the_root_is_a_package(tmp_path: Path, mock_model: MagicMock) -> None:
    """Absolute imports also resolve if only a package, not the whole repo, is indexed."""
    _repo(tmp_path, mock_model)
    repo = RepoSymbols(tmp_path / "src" / "shop", ["api.py", "cart/total.py"], mock_model)
    assert [caller.id for caller in repo.callers("shop.cart.total.add_tax")[0][1]] == ["api.py::checkout"]


def test_callers_accepts_qualified_names_and_classes(tmp_path: Path, mock_model: MagicMock) -> None:
    """A name may be qualified by class or module; a class without a constructor is looked up itself."""
    repo = _repo(tmp_path, mock_model)
    assert [d.qualname for d, _ in repo.callers("Cart.total")] == ["Cart.total"]
    assert [d.qualname for d, _ in repo.callers("shop.cart.total.add_tax")] == ["add_tax"]
    assert repo.callers("Basket.total") == []
    out = format_callers("Cart", repo.callers("Cart"))
    assert [caller["symbol"] for caller in out["definitions"][0]["callers"]] == ["checkout"]


def test_only_edited_files_are_parsed_again(tmp_path: Path, mock_model: MagicMock) -> None:
    """The server replaces the index after every edit, which must not mean parsing the whole repo again."""
    _ = _repo(tmp_path, mock_model).call_graph
    edited = tmp_path / "src" / "shop" / "api.py"
    edited.write_text("def checkout(): pass\n", encoding="utf-8")
    os.utime(edited, ns=(0, 0))  # Differs from the old time even on file systems with coarse timestamps.
    with patch("semble.locate.repo.extract_symbols", wraps=extract_symbols) as parse:
        repo = RepoSymbols(tmp_path, [path for path, source in FILES.items() if source], mock_model)
        ((_, callers),) = repo.callers("add_tax")
    assert [call.args[1] for call in parse.call_args_list] == ["src/shop/api.py"]
    assert [caller.id for caller in callers] == ["tests/test_total.py::test_tax"]


def test_locate_ranks_repo_code_only(tmp_path: Path, mock_model: MagicMock) -> None:
    """Tests aren't candidates, and the evidence says why a function was chosen."""
    issue = "add_tax rounds wrongly\n\nSee src/shop/cart/total.py:2"
    out = format_locations(_repo(tmp_path, mock_model).locate_index.locate(issue, top_k=3))
    assert out["functions"][0]["symbol"] == "add_tax"
    assert {"mention", "location"} <= set(out["functions"][0]["evidence"])
    assert out["files"][0]["file_path"] == "src/shop/cart/total.py"
    assert not any("test" in row["file_path"] for row in out["functions"] + out["files"])
