"""The command line and the MCP server on top of semble.locate."""

import io
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from semble.cli import main
from semble.index import SembleIndex
from semble.mcp import _IndexCache, create_server

ISSUE = "total() ignores the discount\n\nThe bug is in `Cart.total`, see shop.py:5.\n"
SOURCE = """\
class Cart:
    def __init__(self, prices):
        self.prices = prices

    def total(self):
        return sum(self.prices)


def checkout(cart: Cart):
    return cart.total()
"""


@pytest.fixture
def repo(tmp_path: Path, mock_model: MagicMock) -> Iterator[Path]:
    """A small repo that is indexed with a stub model."""
    (tmp_path / "shop.py").write_text(SOURCE, encoding="utf-8")
    with (
        patch("semble.index.index.load_model", return_value=(mock_model, "stub")),
        patch("semble.cli.save_index_to_cache"),
        patch("semble.mcp.save_index_to_cache"),
    ):
        yield tmp_path


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["semble", *argv])
    main()


@pytest.mark.parametrize("from_stdin", [True, False])
def test_cli_locate(
    repo: Path, from_stdin: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The issue comes from a file or from stdin; results are JSON."""
    (repo / "issue.txt").write_text(ISSUE, encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", io.StringIO(ISSUE))
    _run_cli(monkeypatch, "locate", "-" if from_stdin else str(repo / "issue.txt"), str(repo), "-k", "1")
    out = json.loads(capsys.readouterr().out)
    assert [(row["symbol"], row["start_line"]) for row in out["functions"]] == [("Cart.total", 5)]
    assert out["files"][0]["file_path"] == "shop.py"


def test_cli_text_output(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Text output has one path:line per function."""
    (repo / "issue.txt").write_text(ISSUE, encoding="utf-8")
    _run_cli(monkeypatch, "locate", str(repo / "issue.txt"), str(repo), "--format", "text")
    assert capsys.readouterr().out.startswith("shop.py:5-6  Cart.total  [location, ")
    _run_cli(monkeypatch, "callers", "Cart.total", str(repo), "--format", "text")
    assert capsys.readouterr().out == "shop.py:5-6  Cart.total\n  <- shop.py:9-10  checkout\n"
    _run_cli(monkeypatch, "callers", "missing", str(repo), "--format", "text")
    assert "No Python function" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["locate", "no-such-file.txt", "."], "Can't read the issue"),
        (["callers", "f", "https://github.com/o/r"], "needs a local checkout"),
    ],
)
def test_cli_errors(
    argv: list[str], message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Problems with the arguments are reported before anything is indexed or cloned."""
    with patch("semble.cli._build_index") as build, pytest.raises(SystemExit) as error:
        _run_cli(monkeypatch, *argv)
    assert error.value.code == 1 and message in capsys.readouterr().err
    build.assert_not_called()


@pytest.fixture
def cache() -> _IndexCache:
    """An index cache whose model is already loaded."""
    cache = _IndexCache()
    cache._model_path = "stub"
    cache._model_ready.set()
    return cache


async def _call(cache: _IndexCache, tool: str, **arguments: object) -> dict:
    result = await create_server(cache).call_tool(tool, arguments)
    return json.loads(result.content[0].text)  # type: ignore[union-attr]


@pytest.mark.anyio
async def test_mcp_tools(repo: Path, cache: _IndexCache) -> None:
    """Both tools answer with JSON."""
    located = await _call(cache, "locate_issue", issue=ISSUE, repo=str(repo), top_k=2)
    assert located["functions"][0]["symbol"] == "Cart.total"
    assert located["functions"][0]["evidence"][0] == "location"
    found = await _call(cache, "find_callers", name="Cart.total", repo=str(repo))
    assert [caller["symbol"] for caller in found["definitions"][0]["callers"]] == ["checkout"]
    assert "error" in await _call(cache, "find_callers", name="missing", repo=str(repo))


@pytest.mark.anyio
async def test_mcp_tools_see_file_changes(repo: Path, cache: _IndexCache) -> None:
    """An agent edits files while the server runs, so answers must not come from an old call graph."""
    assert (
        len((await _call(cache, "find_callers", name="Cart.total", repo=str(repo)))["definitions"][0]["callers"]) == 1
    )
    cache._revalidate_after.clear()  # Skip the cooldown between staleness checks.
    (repo / "refund.py").write_text("from shop import Cart\n\ndef refund(c: Cart):\n    return -c.total()\n")
    callers = (await _call(cache, "find_callers", name="Cart.total", repo=str(repo)))["definitions"][0]["callers"]
    assert {caller["symbol"] for caller in callers} == {"checkout", "refund"}


@pytest.mark.anyio
@pytest.mark.parametrize("tool", ["locate_issue", "find_callers"])
async def test_mcp_tools_reject_git_urls(cache: _IndexCache, tool: str) -> None:
    """A remote repo isn't cloned for nothing."""
    arguments = {"issue": ISSUE} if tool == "locate_issue" else {"name": "f"}
    with patch("semble.mcp.SembleIndex.from_git") as clone, pytest.raises(ToolError, match="local checkout"):
        await create_server(cache).call_tool(tool, {**arguments, "repo": "https://github.com/o/r"})
    clone.assert_not_called()


def test_symbols_need_source_files(repo: Path) -> None:
    """Merged indexes have no single root to read files from."""
    (repo / "other").mkdir()
    (repo / "other" / "x.py").write_text("def f(): pass\n")
    parts = [(str(path), SembleIndex.from_path(path)) for path in (repo, repo / "other")]
    with pytest.raises(ValueError, match="single local checkout"):
        _ = SembleIndex.merge(parts).symbols
