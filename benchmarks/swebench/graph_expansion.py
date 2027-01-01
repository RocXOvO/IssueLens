"""An experiment that didn't make it into semble.locate: passing scores on to callers and callees.

On the dev split it raised the mean of our metrics by 0.8 points, but only 3 of 6 repos improved, which missed the bar
set beforehand (a confidence interval above zero and a majority of repos).
"""

from __future__ import annotations

import numpy as np

from semble.locate.graph import CodeGraph, Edges
from semble.locate.issue import parse_issue
from semble.locate.locator import LocateConfig, LocateIndex, LocateResult, Scores, _scale, _top_indices

_WEIGHT = 0.2
_SEEDS = 30


def spread(scores: Scores, edges: Edges) -> Scores:
    """Pass the scores of the best candidates on to their callers and callees.

    Weights are normalized by the degree of both ends, so a helper that is called from everywhere gains little.
    """
    size = len(scores)
    seeds = np.zeros(size, dtype=np.float32)
    top = _top_indices(scores, _SEEDS)
    seeds[top] = scores[top]
    out_degree = np.maximum(np.bincount(edges.sources, minlength=size), 1)
    in_degree = np.maximum(np.bincount(edges.targets, minlength=size), 1)
    weights = edges.weights / np.sqrt(out_degree[edges.sources] * in_degree[edges.targets])
    to_callees = np.bincount(edges.targets, weights=seeds[edges.sources] * weights, minlength=size)
    to_callers = np.bincount(edges.sources, weights=seeds[edges.targets] * weights, minlength=size)
    result: Scores = (to_callees + to_callers).astype(np.float32)
    return result


def locate_with_graph(index: LocateIndex, graph: CodeGraph, issue: str, top_k: int) -> LocateResult:
    """Locate an issue with one more channel. The graph must hold the same symbols as the index."""
    channels = index.channel_scores(parse_issue(issue), LocateConfig())
    total: Scores = np.sum(list(channels.values()), axis=0)
    channels["graph"] = _WEIGHT * float(total.max()) * _scale(spread(total, graph.calls))
    return index.rank(channels, top_k)
