"""Stage 2 orchestrator: Cell Retrieval.

``range parsing (on predicted columns) -> cell mapping (ANN/exact)
 -> cell merge`` -> the evidence sub-table.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..config import Config, load_config
from ..llm import LLMClient
from .cell_mapping import map_cells
from .cell_merge import merge_subtable
from .indexer import CellIndexer
from .range_parsing import RangeParser


class CellRetriever:
    def __init__(self, cfg: Optional[Config] = None, llm: Optional[LLMClient] = None):
        self.cfg = cfg or load_config()
        self.llm = llm or LLMClient(self.cfg)
        cr = self.cfg.get("cell_retrieval", {})
        self.top_k_list: List[int] = cr.get("top_k", [1, 3, 5])
        self.default_top_k = max(self.top_k_list) if self.top_k_list else 5
        self.adaptive_k = bool(cr.get("adaptive_k", True))
        self.indexer = CellIndexer(self.cfg, self.llm)
        self.range_parser = RangeParser(self.llm)

    def retrieve(
        self,
        question: str,
        augmented_columns: List[str],
        db_path: str,
        db_name: str,
        evidence: str = "",
    ) -> Dict[str, Any]:
        """Run cell retrieval over the *predicted* augmented columns."""
        constraints = self.range_parser.parse(question, augmented_columns, evidence)
        cell_map = map_cells(
            self.indexer, db_path, db_name, constraints,
            top_k=self.default_top_k, adaptive_k=self.adaptive_k,
        )
        subtable = merge_subtable(augmented_columns, cell_map)
        return {
            "constraints": constraints,       # {column: [keywords]} from range parsing
            "retrieved_cells": cell_map,       # {column: [matched cells]}
            "subtable": subtable,              # {table: {columns, row_ids}}
        }
