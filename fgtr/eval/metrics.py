"""Set-based retrieval metrics: Precision, Recall, F-beta (F2), Strict Recall.

All comparisons are case-insensitive. These power both schema-level and
cell/row-level evaluation.
"""
from __future__ import annotations

from typing import Iterable, Set, Tuple


def _norm(items: Iterable) -> Set[str]:
    return {str(x).strip().lower() for x in items if str(x).strip()}


def precision_recall_fbeta(pred: Iterable, gold: Iterable, beta: float = 2.0) -> Tuple[float, float, float]:
    """Return (precision, recall, F_beta). beta=2 weights recall (paper's F2)."""
    p_set, g_set = _norm(pred), _norm(gold)
    if not g_set:
        # no ground truth: perfect iff nothing predicted
        return (1.0, 1.0, 1.0) if not p_set else (0.0, 1.0, 0.0)
    tp = len(p_set & g_set)
    precision = tp / len(p_set) if p_set else 0.0
    recall = tp / len(g_set)
    b2 = beta * beta
    denom = b2 * precision + recall
    fbeta = (1 + b2) * precision * recall / denom if denom > 0 else 0.0
    return precision, recall, fbeta


def strict_recall(pred: Iterable, gold: Iterable) -> float:
    """1.0 iff every gold item is retrieved (complete recall), else 0.0."""
    p_set, g_set = _norm(pred), _norm(gold)
    if not g_set:
        return 1.0
    return 1.0 if g_set.issubset(p_set) else 0.0
