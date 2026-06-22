"""Stage 2c - Cell Merge.

Build the evidence sub-table: for each referenced table, union the row ids
matched across all its constrained columns (union prioritizes recall), and keep
the augmented columns belonging to that table.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List


def _table_of(col_expr: str) -> str:
    parts = col_expr.split(".")
    return parts[-2] if len(parts) >= 2 else ""


def merge_subtable(
    augmented_columns: List[str],
    cell_map: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Return ``{table: {"columns": [...], "row_ids": [...]}}``.

    Columns come from the augmented schema; row ids are the union of all cells
    matched for that table's constrained columns.
    """
    table_cols: Dict[str, set] = defaultdict(set)
    for c in augmented_columns:
        t = _table_of(c)
        if t:
            table_cols[t].add(c)

    table_rows: Dict[str, set] = defaultdict(set)
    for col_expr, cells in cell_map.items():
        t = _table_of(col_expr)
        for cell in cells:
            table_rows[t].update(cell.get("row_ids", []))

    subtable: Dict[str, Dict[str, Any]] = {}
    for t, cols in table_cols.items():
        subtable[t] = {
            "columns": sorted(cols),
            "row_ids": sorted(table_rows.get(t, set())),
        }
    return subtable
