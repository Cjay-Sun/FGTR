"""Stage 2b - Cell Mapping.

For each constrained column, retrieve the cells whose values satisfy the
constraint: non-numeric -> approximate nearest-neighbor over the column index;
numeric -> exact match. Returns the matched cells (with their ``row_ids``).
"""
from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Tuple

from .indexer import CellIndexer, normalize_text


def _parse_table_col(col_expr: str) -> Tuple[str, str]:
    parts = col_expr.split(".")
    if len(parts) < 2:
        raise ValueError(f"not a table.column expression: {col_expr}")
    return parts[-2], parts[-1]


def _is_numeric(s: str) -> bool:
    try:
        float(str(s).replace(",", ""))
        return True
    except (ValueError, TypeError):
        return False


def _numeric_exact_match(db_path: str, table: str, column: str, value: str) -> List[Dict[str, Any]]:
    """Exact-match rows for a numeric constraint; row_ids are 0-based positions
    (consistent with the indexer's row-id convention)."""
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(f'SELECT "{column}" FROM "{table}"').fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()
    target = str(value).replace(",", "").strip()
    row_ids = []
    for idx, (val,) in enumerate(rows):
        if val is not None and str(val).strip() == target:
            row_ids.append(idx)
    if not row_ids:
        return []
    return [{"text_value": value, "row_ids": row_ids, "table_name": table,
             "column_name": column, "score": 1.0, "match": "numeric_exact"}]


def map_cells(
    indexer: CellIndexer,
    db_path: str,
    db_name: str,
    constraints: Dict[str, List[str]],
    top_k: int = 5,
    adaptive_k: bool = True,
) -> Dict[str, List[Dict[str, Any]]]:
    """``{column: [matched cells]}`` for each constrained column."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for col_expr, keywords in constraints.items():
        try:
            table, column = _parse_table_col(col_expr)
        except ValueError:
            continue

        # numeric constraint -> exact match
        if keywords and all(_is_numeric(k) for k in keywords):
            cells: List[Dict[str, Any]] = []
            for kw in keywords:
                cells.extend(_numeric_exact_match(db_path, table, column, kw))
            out[col_expr] = cells
            continue

        # non-numeric -> ANN over the column index (build on demand)
        indexer.index_column(db_path, db_name, table, column, skip_if_exists=True)
        cells = []
        seen = set()
        if adaptive_k:
            # adaptive: top-1 per keyword, merged & de-duped -> effectively top-n
            for kw in keywords:
                for h in indexer.query(db_name, table, column, kw, top_k=1):
                    v = normalize_text(h.get("text_value"))
                    if v not in seen:
                        cells.append(h)
                        seen.add(v)
        else:
            for kw in keywords:
                for h in indexer.query(db_name, table, column, kw, top_k=top_k):
                    v = normalize_text(h.get("text_value"))
                    if v not in seen:
                        cells.append(h)
                        seen.add(v)
        out[col_expr] = cells
    return out
