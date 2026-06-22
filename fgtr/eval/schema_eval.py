"""Schema-retrieval evaluation (paper Table 1): macro-averaged R / P / F2 / SR."""
from __future__ import annotations

from typing import Any, Dict, List

from .metrics import precision_recall_fbeta, strict_recall


def evaluate_schema(
    results: List[Dict[str, Any]],
    pred_field: str = "augmented_columns",
    gold_field: str = "gold_columns",
    beta: float = 2.0,
) -> Dict[str, float]:
    """Macro-average schema metrics over a list of per-item result dicts.

    Each item must have ``pred_field`` (predicted columns) and ``gold_field``
    (gold columns). Items missing gold are skipped.
    """
    n = 0
    sums = {"recall": 0.0, "precision": 0.0, "f2": 0.0, "sr": 0.0}
    for r in results:
        gold = r.get(gold_field)
        if gold is None:
            continue
        pred = r.get(pred_field, [])
        p, rec, f = precision_recall_fbeta(pred, gold, beta=beta)
        sums["precision"] += p
        sums["recall"] += rec
        sums["f2"] += f
        sums["sr"] += strict_recall(pred, gold)
        n += 1

    if n == 0:
        return {"n": 0, "recall": 0.0, "precision": 0.0, "f2": 0.0, "sr": 0.0}
    return {
        "n": n,
        "recall": 100 * sums["recall"] / n,
        "precision": 100 * sums["precision"] / n,
        "f2": 100 * sums["f2"] / n,
        "sr": 100 * sums["sr"] / n,
    }
