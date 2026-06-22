"""Stage 1 orchestrator: Schema Retrieval.

``question parsing -> schema mapping (K self-consistency passes + vote)
 -> schema filling (join keys)`` -> the augmented query-relevant schema.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from ..config import Config, load_config
from ..llm import LLMClient
from .question_parsing import QuestionParser
from .schema_mapping import SchemaMapper
from .schema_filling import SchemaFiller


class SchemaRetriever:
    def __init__(self, cfg: Optional[Config] = None, llm: Optional[LLMClient] = None):
        self.cfg = cfg or load_config()
        self.llm = llm or LLMClient(self.cfg)
        sr = self.cfg.get("schema_retrieval", {})
        self.K = int(sr.get("vote_passes", 5))
        self.theta = float(sr.get("appear_ratio", 0.6))
        self.shuffle = bool(sr.get("shuffle_columns", True))
        self.parser = QuestionParser(self.llm)
        self.mapper = SchemaMapper(self.llm)
        self.filler = SchemaFiller(self.cfg, embedder=self.llm)

    def retrieve(self, item: Dict[str, Any], db_path: Optional[str] = None) -> Dict[str, Any]:
        """Run schema retrieval for one question item.

        ``item`` must provide: ``question``, ``tablesstructure`` (semantized
        schema), ``tables``; optional ``evidence`` and gold columns
        (``real_columns``/``gold_columns``).  If ``db_path`` is given, join keys
        are filled in; otherwise ``augmented_columns`` == voted columns.
        """
        question = item["question"]
        evidence = item.get("evidence", "") or ""
        schema = item.get("tablesstructure")
        tables = item.get("tables", []) or []

        parsed = self.parser.parse(question, evidence)
        entities = parsed["entities"]

        counts: Counter = Counter()
        passes = 0
        for k in range(self.K):
            try:
                res = self.mapper.map(question, schema, entities, evidence, shuffle=self.shuffle)
            except Exception as e:  # noqa: BLE001 - skip a failed pass, keep voting
                print(f"[schema_retrieval] pass {k + 1}/{self.K} failed: {e}")
                continue
            counts.update({c.lower() for c in res["columns"]})
            passes += 1

        if passes == 0:
            voted: List[str] = []
        else:
            threshold = self.theta * passes
            voted = sorted([c for c, n in counts.items() if n >= threshold])

        if db_path:
            augmented = self.filler.fill(db_path, tables, voted)
        else:
            augmented = sorted(set(voted))

        return {
            "db_id": item.get("db_id"),
            "question": question,
            "evidence": evidence,
            "tables": tables,
            "entities": entities,
            "retrieval_columns": voted,          # mapped + voted (before filling)
            "augmented_columns": augmented,      # S_aug: + join keys (feeds cell retrieval)
            "gold_columns": item.get("real_columns") or item.get("gold_columns"),
            "vote_counts": dict(counts),
        }
