"""End-to-end FGTR pipeline: Schema Retrieval -> Cell Retrieval.

This is where the two stages are connected: the ``augmented_columns`` predicted
by schema retrieval are fed directly into cell retrieval (via range parsing),
rather than using a gold schema.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .config import Config, load_config
from .llm import LLMClient
from .schema_retrieval import SchemaRetriever
from .cell_retrieval import CellRetriever


class FGTR:
    def __init__(self, cfg: Optional[Config] = None, llm: Optional[LLMClient] = None):
        self.cfg = cfg or load_config()
        self.llm = llm or LLMClient(self.cfg)
        self.schema = SchemaRetriever(self.cfg, self.llm)
        self.cell = CellRetriever(self.cfg, self.llm)

    def run(self, item: Dict[str, Any], db_path: str) -> Dict[str, Any]:
        """Run the full pipeline for one question item and return a combined
        result (schema prediction + cell sub-table)."""
        schema_out = self.schema.retrieve(item, db_path=db_path)
        augmented = schema_out["augmented_columns"]

        cell_out = self.cell.retrieve(
            question=item["question"],
            augmented_columns=augmented,        # <-- predicted schema feeds cell retrieval
            db_path=db_path,
            db_name=item["db_id"],
            evidence=item.get("evidence", "") or "",
        )

        return {
            "db_id": item.get("db_id"),
            "question": item["question"],
            # --- stage 1 ---
            "entities": schema_out["entities"],
            "retrieval_columns": schema_out["retrieval_columns"],
            "augmented_columns": augmented,
            "gold_columns": schema_out.get("gold_columns"),
            # --- stage 2 ---
            "constraints": cell_out["constraints"],
            "retrieved_cells": cell_out["retrieved_cells"],
            "subtable": cell_out["subtable"],
        }
