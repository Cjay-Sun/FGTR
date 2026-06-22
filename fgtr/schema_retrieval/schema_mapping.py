"""Stage 1b - Schema Mapping.

Given the parsed entities and the (semantized) database schema, map each entity
to one or more relevant ``table.column`` names.  A single mapping pass; the
self-consistency voting over K passes is handled by the pipeline.
"""
from __future__ import annotations

import json
import random
from typing import Any, List

from ..json_utils import extract_list_field, extract_str_field
from ..llm import LLMClient

_PROMPT = """\
# You are an expert on data analysis. Your task is to examine the provided database schema, understand the posed question, and use column examples to pinpoint the specific columns within tables that are essential to solve the problem.

## JSON format database schema, represented as column name: column description:
{schema}
## Question: {question}, {evidence}
## column examples: {entities}
## The column examples include entities that may be necessary to solve the problem, serving as a key hint for retrieving the required columns. Please note:
-1. Please identify appropriate columns to cover all entities mentioned in the hints. Please ensure the selected columns strictly adhere to the given column names.
-2. The entities in the hint may not contain all the required columns.
-3. A single entity in the set may actually require multiple columns to be fully satisfied.

#You need to not only select the required columns, but also explain in detail why each column is needed.
#Your answer should strictly follow the following json format.
{{
"reasoning": "",
"columns": ["table_name_i.column_name_j", ...]
}}
# Your Answer should just be a json:
"""


def _serialize_schema(schema: Any, shuffle: bool = False) -> str:
    """Serialize the table structure to text, optionally shuffling order to
    counteract positional bias (paper: randomize column order per pass)."""
    if shuffle:
        if isinstance(schema, dict):
            items = list(schema.items())
            random.shuffle(items)
            schema = dict(items)
        elif isinstance(schema, list):
            schema = list(schema)
            random.shuffle(schema)
    if isinstance(schema, str):
        return schema
    return json.dumps(schema, indent=4, ensure_ascii=False)


class SchemaMapper:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def map(
        self,
        question: str,
        schema: Any,
        entities: List[str],
        evidence: str = "",
        shuffle: bool = False,
        temperature: float | None = None,
    ) -> dict:
        """Return ``{"columns": [...], "reasoning": "..."}`` for one pass."""
        prompt = _PROMPT.format(
            schema=_serialize_schema(schema, shuffle=shuffle),
            question=question,
            evidence=evidence or "",
            entities=entities,
        )
        response = self.llm.chat(prompt, system="You are a helpful table assistant.",
                                 temperature=temperature)
        return {
            "columns": extract_list_field(response, "columns"),
            "reasoning": extract_str_field(response, "reasoning"),
        }
