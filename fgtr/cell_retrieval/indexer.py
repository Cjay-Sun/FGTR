"""Stage 2 offline - per-column ANN index over unique cell values.

For each column we aggregate identical values (so a single match recovers all
rows containing that value), embed each unique value, and build a FAISS index.
Layout:  {index_dir}/{db}/{table}/{column}.index  (+ .meta.pkl)
"""
from __future__ import annotations

import os
import pickle
import re
import sqlite3
import unicodedata
from collections import defaultdict
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from ..config import Config
from ..llm import LLMClient


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", name)


def normalize_text(s: Any) -> str:
    if s is None:
        return ""
    return unicodedata.normalize("NFKC", str(s).strip())


def _collect_unique_values(db_path: str, table: str, column: str) -> Dict[str, List[int]]:
    """{cleaned_value: [row_ids]} for a column, skipping empty/NaN/None/null."""
    value_map: Dict[str, List[int]] = defaultdict(list)
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(f'SELECT "{column}" FROM "{table}"').fetchall()
    finally:
        conn.close()
    for idx, (val,) in enumerate(rows):
        s = normalize_text(val)
        if not s or s.lower() in {"nan", "none", "null"}:
            continue
        value_map[s].append(idx)
    return value_map


class CellIndexer:
    def __init__(self, cfg: Config, llm: LLMClient):
        self.cfg = cfg
        self.llm = llm
        idx = cfg.get("cell_retrieval", {}).get("index", {})
        self.index_type = idx.get("type", "hnsw")
        self.batch_size = int(idx.get("batch_size", 256))
        self.max_unique = int(idx.get("max_unique_values", 2000))
        self.index_dir = cfg.resolve(cfg.get("paths", {}).get("index_dir", "data/index"))

    def paths(self, db_name: str, table: str, column: str):
        col = sanitize_filename(column)
        d = os.path.join(self.index_dir, db_name, table)
        return os.path.join(d, f"{col}.index"), os.path.join(d, f"{col}.meta.pkl")

    def _new_index(self, dim: int) -> faiss.Index:
        if self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            return index
        return faiss.IndexFlatIP(dim)  # exact cosine (after L2 norm)

    def index_column(self, db_path: str, db_name: str, table: str, column: str,
                     skip_if_exists: bool = True) -> bool:
        index_path, meta_path = self.paths(db_name, table, column)
        if skip_if_exists and os.path.exists(index_path) and os.path.exists(meta_path):
            return True
        if not os.path.isfile(db_path):
            print(f"[indexer] db not found: {db_path}")
            return False

        try:
            value_map = _collect_unique_values(db_path, table, column)
        except sqlite3.Error as e:
            print(f"[indexer] read failed {db_name}.{table}.{column}: {e}")
            return False
        if not value_map:
            return True  # empty column is not a failure
        if len(value_map) > self.max_unique:
            print(f"[indexer] {db_name}.{table}.{column}: {len(value_map)} unique > "
                  f"{self.max_unique}, skipped")
            return False

        values = list(value_map.keys())
        vectors: List[np.ndarray] = []
        metadata: List[Dict[str, Any]] = []
        for i in range(0, len(values), self.batch_size):
            batch = values[i:i + self.batch_size]
            embs = self.llm.embed(batch)
            for val, emb in zip(batch, embs):
                vectors.append(np.asarray(emb, dtype="float32"))
                metadata.append({
                    "db_name": db_name, "table_name": table, "column_name": column,
                    "text_value": val, "row_ids": value_map[val],
                })

        mat = np.vstack(vectors).astype("float32")
        faiss.normalize_L2(mat)
        index = self._new_index(mat.shape[1])
        index.add(mat)

        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        faiss.write_index(index, index_path)
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)
        return True

    def query(self, db_name: str, table: str, column: str, keyword: str,
              top_k: int = 5) -> List[Dict[str, Any]]:
        index_path, meta_path = self.paths(db_name, table, column)
        if not (os.path.exists(index_path) and os.path.exists(meta_path)):
            return []
        index = faiss.read_index(index_path)
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)
        q = np.asarray(self.llm.embed_one(normalize_text(keyword)), dtype="float32").reshape(1, -1)
        faiss.normalize_L2(q)
        scores, ids = index.search(q, min(top_k, len(metadata)))
        out = []
        for rank, idx in enumerate(ids[0]):
            if 0 <= idx < len(metadata):
                out.append({"rank": rank + 1, "score": float(scores[0][rank]), **metadata[idx]})
        return out
