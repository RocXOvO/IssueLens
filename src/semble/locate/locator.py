"""Rank the functions and files an issue is most likely about."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt
from model2vec import StaticModel
from scipy.sparse import csr_matrix

from semble.index import sparse_index
from semble.locate.issue import Issue, parse_issue
from semble.locate.symbols import FileSymbols, Symbol, SymbolTable
from semble.ranking.penalties import _EXAMPLES_DIR_RE, _TEST_DIR_RE, _TEST_FILE_RE

Scores = npt.NDArray[np.float32]

_FILE_DECAY = 0.3  # Weight of a file's second-best symbol relative to its best, and so on.
_FILE_DEPTH = 5  # Number of symbols that count toward a file's score.
_MENTIONED_FILE_SHARE = 0.3  # Score of a mentioned file's symbols relative to one at a mentioned line.


@dataclass(frozen=True, slots=True)
class LocateConfig:
    """Weight of each retrieval channel; 0 switches it off.

    The defaults are the median of the best configurations on the SWE-bench dev split, whose repos don't occur in the
    test split. Cross-validation showed a flat optimum, so they are round numbers rather than the single best draw.
    """

    sparse_title: float = 1.0
    sparse_prose: float = 0.5
    sparse_code: float = 0.25
    dense_title: float = 0.25
    dense_prose: float = 0.5
    mention: float = 1.0  # symbols whose name occurs in the issue
    member: float = 0.5  # methods of a class whose name occurs in the issue
    location: float = 2.0  # file paths, line numbers and traceback frames
    rrf_k: int = 10
    repo_rarity: bool = True  # weight query tokens by how rare they are in this repo


@dataclass(frozen=True, slots=True)
class Location:
    """A ranked function or method and the channels that support it, strongest first."""

    symbol: Symbol
    score: float
    evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LocateResult:
    """Ranked functions and files, best first."""

    functions: list[Location]
    files: list[tuple[str, float]]


def is_test_or_example(file_path: str) -> bool:
    """Whether a file is a test or an example, which fixes rarely start from."""
    return any(pattern.search(file_path) for pattern in (_TEST_FILE_RE, _TEST_DIR_RE, _EXAMPLES_DIR_RE))


def _document(symbol: Symbol, text: str) -> str:
    """Prefix a symbol's source with its path and qualified name, which the source alone doesn't contain."""
    path = symbol.file_path.removesuffix(".py").replace("/", " ")
    return f"{path} {symbol.qualname}\n{text}"


class LocateIndex:
    """Function-level index of a repo: one dense and one sparse vector per symbol."""

    def __init__(self, files: Iterable[FileSymbols], model: StaticModel) -> None:
        """Index the symbols of the given files."""
        self.table = SymbolTable(files)
        self._model = model
        texts = [
            _document(symbol, text)
            for file in self.table.files
            for symbol, text in zip(file.symbols, file.texts, strict=True)
        ]
        self._dense = _normalize_rows(np.asarray(model.encode(texts, max_length=None), dtype=np.float32))
        self._sparse: csr_matrix = sparse_index.load_sparse_model().encode_document(texts, max_length=None)
        self._rarity = _inverse_document_frequency(self._sparse)
        self._is_callable = np.array([symbol.is_callable for symbol in self.table.symbols], dtype=bool)
        self._paths = {path.lower(): path for path in self.table.file_paths}

    def locate(self, issue: str | Issue, top_k: int = 10, config: LocateConfig | None = None) -> LocateResult:
        """Rank functions and files for an issue.

        :param issue: The issue, with its title on the first line, or its parsed signals.
        :param top_k: Number of functions and number of files to return.
        :param config: Channel weights.
        :return: The best matches. Files are also ranked by class bodies and module-level code, which aren't functions.
        """
        parsed = parse_issue(issue) if isinstance(issue, str) else issue
        if not self.table.symbols or not (parsed.title or parsed.prose or parsed.code):
            return LocateResult([], [])
        return self.rank(self.channel_scores(parsed, config or LocateConfig()), top_k)

    def channel_scores(self, issue: Issue, config: LocateConfig) -> dict[str, Scores]:
        """Return the weighted contribution of each active channel to every symbol's score.

        The text channels are fused by rank, as dense and sparse scores aren't comparable. The others score only the
        few symbols the issue points to, where the size of the score carries information that a rank would lose.
        """
        # Long issues dilute an embedding, so title, prose and code are separate queries. Prose alone often lacks the
        # subject, so it is searched together with the title.
        prose = f"{issue.title}\n{issue.prose}" if issue.prose else issue.title
        sparse = partial(self._sparse_scores, repo_rarity=config.repo_rarity)
        channels: dict[str, Scores] = {}
        for name, weight, search, text in (
            ("sparse_title", config.sparse_title, sparse, issue.title),
            ("sparse_prose", config.sparse_prose, sparse, prose),
            ("sparse_code", config.sparse_code, sparse, issue.code),
            ("dense_title", config.dense_title, self._dense_scores, issue.title),
            ("dense_prose", config.dense_prose, self._dense_scores, prose),
        ):
            if weight and text:
                channels[name] = weight * _reciprocal_rank(search(text), config.rrf_k)
        mentions, members = self._mention_scores(issue)
        channels["mention"] = config.mention * _scale(mentions)
        channels["member"] = config.member * _scale(members)
        channels["location"] = config.location * _scale(self._location_scores(issue))
        return channels

    def rank(self, channels: dict[str, Scores], top_k: int) -> LocateResult:
        """Rank functions and files by the sum of their channel scores."""
        total: Scores = np.sum(list(channels.values()), axis=0)
        return LocateResult(self._rank_functions(total, channels, top_k), self._rank_files(total, top_k))

    def _dense_scores(self, text: str) -> Scores:
        query = _normalize_rows(np.asarray(self._model.encode([text], max_length=None), dtype=np.float32))[0]
        scores: Scores = self._dense @ query
        return scores

    def _sparse_scores(self, text: str, repo_rarity: bool) -> Scores:
        query = sparse_index.load_sparse_model().encode_query(text, max_length=None)
        weights = np.zeros(self._sparse.shape[1], dtype=np.float32)
        weights[query.indices] = query.data
        if repo_rarity:
            # The model's weights are generic: it can't know that "dicom" occurs in every file of pydicom.
            weights *= self._rarity
        scores: Scores = (self._sparse @ weights).astype(np.float32)
        return scores

    def _mention_scores(self, issue: Issue) -> tuple[Scores, Scores]:
        """Score the symbols the issue names, and the methods of the classes it names.

        A name counts less the more definitions it has: ``get`` says little about where the fault is.
        """
        mentions = np.zeros(len(self.table.symbols), dtype=np.float32)
        members = np.zeros(len(self.table.symbols), dtype=np.float32)
        for name, weight in issue.mentions.items():
            targets = self.table.named(name.rpartition(".")[2])
            for target in targets:
                share = weight / len(targets) ** 0.5
                mentions[target] += share
                if self.table.symbols[target].kind == "class":
                    members[self.table.members_of(target)] += share
        return mentions, members

    def _resolve_path(self, path: str) -> str | None:
        """Match a path as written in an issue, often absolute or part of a URL, to an indexed file."""
        parts = path.lower().split("/")
        for start in range(len(parts)):
            if (found := self._paths.get("/".join(parts[start:]))) is not None:
                return found
        # A shortened path such as "models/query.py" counts if only one file ends with it.
        suffix = f"/{path.lower().lstrip('./')}"
        matches = [original for lowered, original in self._paths.items() if lowered.endswith(suffix)]
        return matches[0] if len(matches) == 1 else None

    def _location_scores(self, issue: Issue) -> Scores:
        """Score the symbols at the files, lines and traceback frames the issue points to."""
        scores = np.zeros(len(self.table.symbols), dtype=np.float32)
        frames = [(path, frame) for frame in issue.frames if (path := self._resolve_path(frame.path)) is not None]
        for depth, (path, frame) in enumerate(reversed(frames)):
            # Line numbers come from the reporter's version, so the function name takes precedence.
            targets = [i for i in self.table.in_file(path) if self.table.symbols[i].name == frame.function]
            if not targets and (at_line := self.table.at_line(path, frame.line)) is not None:
                targets = [at_line]
            # The innermost frame inside the repo is the closest to the fault.
            scores[targets] = np.maximum(scores[targets], 1.0 / (1 + depth))
        for written, lines in issue.paths.items():
            if (path := self._resolve_path(written)) is None:
                continue
            members = list(self.table.in_file(path))
            scores[members] = np.maximum(scores[members], _MENTIONED_FILE_SHARE)
            scores[[i for line in lines if (i := self.table.at_line(path, line)) is not None]] = 1.0
        return scores

    def _rank_functions(self, total: Scores, channels: dict[str, Scores], top_k: int) -> list[Location]:
        ranked: dict[str, Location] = {}
        candidates = np.flatnonzero(self._is_callable)
        for i in candidates[_top_indices(total[candidates], 2 * top_k)]:  # Spare ones, as redefinitions share an id.
            symbol = self.table.symbols[i]
            support = {name: float(scores[i]) for name, scores in channels.items() if scores[i] > 0}
            evidence = tuple(sorted(support, key=lambda name: -support[name]))
            ranked.setdefault(symbol.id, Location(symbol, float(total[i]), evidence))
        return list(ranked.values())[:top_k]

    def _rank_files(self, total: Scores, top_k: int) -> list[tuple[str, float]]:
        decay = _FILE_DECAY ** np.arange(_FILE_DEPTH)
        scores = {}
        for path in self.table.file_paths:
            best = np.sort(total[list(self.table.in_file(path))])[::-1][:_FILE_DEPTH]
            scores[path] = float(best @ decay[: len(best)])
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


def _inverse_document_frequency(documents: csr_matrix) -> npt.NDArray[np.float32]:
    """Return how rare each token is among the documents, as in BM25."""
    count, size = documents.shape
    frequency = np.bincount(documents.indices, minlength=size)
    rarity: npt.NDArray[np.float32] = np.log1p((count - frequency + 0.5) / (frequency + 0.5)).astype(np.float32)
    return rarity


def _normalize_rows(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Scale rows to unit length."""
    normalized: npt.NDArray[np.float32] = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    return normalized


def _top_indices(scores: Scores, count: int) -> npt.NDArray[np.int64]:
    """Return the indices of the highest scores in descending order, ties by position."""
    order: npt.NDArray[np.int64] = np.argsort(-scores, kind="stable")[:count]
    return order


def _reciprocal_rank(scores: Scores, k: int) -> Scores:
    """Convert raw scores to (k + 1) / (k + rank), so the best is 1, and keep symbols that don't match at 0."""
    ranks = np.empty(len(scores), dtype=np.float32)
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return np.where(scores > 0, (k + 1) / (k + ranks), 0.0).astype(np.float32)


def _scale(scores: Scores) -> Scores:
    """Scale scores so that the best is 1."""
    top = float(scores.max()) if len(scores) else 0.0
    return scores / top if top > 0 else scores
