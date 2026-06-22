"""Cell-retrieval evaluation (paper Table 2): row-level R / P / F2 / SR.

A predicted/gold sub-table is ``{table: {"row_ids": [...]}}`` (or
``{table: [row_ids]}``). Rows are compared as ``"table:row_id"`` tuples,
macro-averaged over items.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .metrics import precision_recall_fbeta, strict_recall


def _flatten_rows(subtable: Dict[str, Any]) -> set:
    rows = set()
    for table, info in (subtable or {}).items():
        ids = info.get("row_ids", []) if isinstance(info, dict) else info
        for i in ids:
            rows.add(f"{table}:{i}")
    return rows


def evaluate_cells(
    results: List[Dict[str, Any]],
    pred_field: str = "subtable",
    gold_field: str = "gold_subtable",
    beta: float = 2.0,
) -> Dict[str, float]:
    """Macro-average row-level cell metrics. Items lacking gold rows are skipped."""
    n = 0
    sums = {"recall": 0.0, "precision": 0.0, "f2": 0.0, "sr": 0.0}
    for r in results:
        gold = r.get(gold_field)
        if gold is None:
            continue
        pred_rows = _flatten_rows(r.get(pred_field, {}))
        gold_rows = _flatten_rows(gold)
        p, rec, f = precision_recall_fbeta(pred_rows, gold_rows, beta=beta)
        sums["precision"] += p
        sums["recall"] += rec
        sums["f2"] += f
        sums["sr"] += strict_recall(pred_rows, gold_rows)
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
