"""A plain BM25 baseline over the same function documents, to compare our protocol with published numbers."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import numpy.typing as npt

from semble.tokens import split_identifier

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_K1, _B = 1.2, 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase words, adding the parts of camelCase and snake_case identifiers."""
    return [part for word in _WORD_RE.findall(text) for part in split_identifier(word)]


class BM25:
    """BM25 scores of a fixed list of documents."""

    def __init__(self, documents: list[str]) -> None:
        """Count the words of the documents."""
        self._counts = [Counter(tokenize(document)) for document in documents]
        lengths = np.array([count.total() for count in self._counts], dtype=np.float32)
        self._norm = _K1 * (1 - _B + _B * lengths / max(float(lengths.mean()), 1.0))

    def scores(self, query: str) -> npt.NDArray[np.float32]:
        """Score all documents against a query."""
        scores = np.zeros(len(self._counts), dtype=np.float32)
        for term, query_count in Counter(tokenize(query)).items():
            frequency = np.array([count.get(term, 0) for count in self._counts], dtype=np.float32)
            matching = int(np.count_nonzero(frequency))
            if matching:
                idf = np.log(1 + (len(scores) - matching + 0.5) / (matching + 0.5))
                scores += query_count * idf * frequency * (_K1 + 1) / (frequency + self._norm)
        return scores
