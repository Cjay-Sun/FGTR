"""Stage 1c - Schema Filling.

Augment the mapped columns with the join keys needed to connect the referenced
tables. Two modes:

* ``declared_fk`` - read primary/foreign keys directly from the SQLite schema
  (works when the database declares them, e.g. BIRD/Spider).
* ``omega``       - the paper's join-path discovery: estimate joinable column
  pairs from value overlap (Jaccard) x uniqueness, optionally + semantic
  similarity of column names. Use when foreign keys are absent (data lakes).
"""
from __future__ import annotations

import sqlite3
from itertools import combinations
from typing import Iterable, List, Optional, Set

from ..config import Config


# --------------------------------------------------------------------------- #
# declared_fk
# --------------------------------------------------------------------------- #
def declared_fk_join_keys(db_path: str, tables: Iterable[str]) -> Set[str]:
    """Primary keys of each table + foreign-key pairs among the given tables,
    returned as lowercase ``table.column`` strings."""
    tables = list(tables)
    keys: Set[str] = set()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        for table in tables:
            for row in cur.execute(f'PRAGMA foreign_key_list("{table}")').fetchall():
                fk_table, fk_column, pk_column = row[2], row[3], row[4]
                if fk_table in tables:
                    keys.add(f"{table}.{fk_column}".lower())
                    keys.add(f"{fk_table}.{pk_column}".lower())
            for row in cur.execute(f'PRAGMA table_info("{table}")').fetchall():
                if row[5]:  # pk flag
                    keys.add(f"{table}.{row[1]}".lower())
    except sqlite3.Error as e:
        print(f"[schema_filling] SQLite error on {db_path}: {e}")
    finally:
        if conn is not None:
            conn.close()
    return keys


# --------------------------------------------------------------------------- #
# omega (value-overlap discovery)
# --------------------------------------------------------------------------- #
def _column_values(conn: sqlite3.Connection, table: str, column: str, cap: int = 2000):
    """Return (distinct_value_set, uniqueness_ratio) for a column."""
    cur = conn.cursor()
    try:
        rows = cur.execute(f'SELECT "{column}" FROM "{table}" LIMIT {cap}').fetchall()
    except sqlite3.Error:
        return set(), 0.0
    vals = [str(r[0]).strip().lower() for r in rows if r[0] is not None]
    if not vals:
        return set(), 0.0
    distinct = set(vals)
    return distinct, len(distinct) / len(vals)


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def omega_join_keys(
    db_path: str,
    tables: Iterable[str],
    cfg: Config,
    embedder=None,
) -> Set[str]:
    """Estimate join keys via the connection weight
    ``omega = (semantic_sim + jaccard) * max(uniqueness)``; for each table pair,
    keep the highest-weight column pair (above 0) as the join."""
    tables = list(tables)
    weights_cfg = cfg.get("schema_retrieval", {}).get("join_keys", {}).get("omega", {})
    w_sem = float(weights_cfg.get("semantic_weight", 1.0))
    w_jac = float(weights_cfg.get("jaccard_weight", 1.0))

    keys: Set[str] = set()
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(db_path)
        # cache columns + their (values, uniqueness)
        col_cache = {}
        for t in tables:
            try:
                info = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
            except sqlite3.Error:
                continue
            for row in info:
                col = row[1]
                col_cache[(t, col)] = _column_values(conn, t, col)

        for t1, t2 in combinations(tables, 2):
            best, best_pair = 0.0, None
            for (ta, ca), (va, ua) in col_cache.items():
                if ta != t1:
                    continue
                for (tb, cb), (vb, ub) in col_cache.items():
                    if tb != t2:
                        continue
                    jac = _jaccard(va, vb)
                    sem = 0.0
                    if embedder is not None and w_sem:
                        try:
                            ea, eb = embedder.embed([ca, cb])
                            sem = _cosine(ea, eb)
                        except Exception:
                            sem = 0.0
                    omega = (w_sem * sem + w_jac * jac) * max(ua, ub)
                    if omega > best:
                        best, best_pair = omega, (f"{t1}.{ca}", f"{t2}.{cb}")
            if best_pair and best > 0:
                keys.add(best_pair[0].lower())
                keys.add(best_pair[1].lower())
    except sqlite3.Error as e:
        print(f"[schema_filling] omega error on {db_path}: {e}")
    finally:
        if conn is not None:
            conn.close()
    return keys


def _cosine(a, b) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# --------------------------------------------------------------------------- #
# Filler
# --------------------------------------------------------------------------- #
class SchemaFiller:
    def __init__(self, cfg: Config, embedder=None):
        self.cfg = cfg
        self.mode = cfg.get("schema_retrieval", {}).get("join_keys", {}).get("mode", "declared_fk")
        self.embedder = embedder

    def fill(self, db_path: str, tables: Iterable[str], columns: Iterable[str]) -> List[str]:
        """Return the augmented column set (mapped columns + join keys), lowercased."""
        cols = {c.lower() for c in columns}
        if self.mode == "omega":
            keys = omega_join_keys(db_path, tables, self.cfg, embedder=self.embedder)
        else:
            keys = declared_fk_join_keys(db_path, tables)
        return sorted(cols | keys)
