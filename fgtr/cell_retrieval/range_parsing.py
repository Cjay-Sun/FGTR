"""Stage 2a - Range Parsing  *(the link that connects the two stages)*.

Given the question and the **predicted** relevant columns (the augmented schema
from Stage 1), identify which columns are *constrained* by the question and
extract the constraint value(s) / search keyword(s) for each.

This replaces the previous setup where cell retrieval consumed gold
``extracted_conditions``; here the conditions are derived from the predicted
schema, so the two stages are genuinely chained.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List

from ..json_utils import _strip_code_fence
from ..llm import LLMClient

_PROMPT = """\
# You are a database reasoning expert. Your task is to analyze the given user question and identify all constrained columns among the retrieved relevant columns.
A constrained column is any column that has an explicit value, condition, or restriction described in the question.
Each constrained column should include the exact constraint or value used when retrieving data.

## Instructions
1. Detect explicit filtering constraints in the question (equalities, ranges, comparisons, keywords, entity mentions).
2. Identify which retrieved columns are constrained by these conditions.
3. For each constrained column, extract the value/keyword mentioned in the question.
4. Only output constrained columns and their constraints. Column names must match the retrieved list.

##Example1:
> Question: What is the average and minimum age of all artists from United States.
> Relevant columns: ["artist.age","artist.country"]
> Output: {{"reasoning":"...","artist.country": "United States"}}

##Example2:
> Question: List the id of students who registered course statistics.
> Relevant columns: ["courses.course_name","courses.course_id","registrations.student_id"]
> Output: {{"reasoning":"...","courses.course_name": "Statistics"}}

# Input
- Question: {question}, {evidence}
- Relevant columns: {columns}

#Your answer should strictly follow this json format (one key per constrained column, value is the constraint):
{{
"reasoning": "...",
"table_name.column_name": "constraint_value"
}}
# Your answer should just be a json:
"""


def _split_keywords(scope) -> List[str]:
    if isinstance(scope, list):
        items = [str(s) for s in scope]
    else:
        items = re.split(r"[，,]+", str(scope))
    return [s.strip() for s in items if str(s).strip()]


class RangeParser:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def parse(self, question: str, columns: List[str], evidence: str = "") -> Dict[str, List[str]]:
        """Return ``{constrained_column: [keywords]}`` for the predicted columns."""
        if not columns:
            return {}
        prompt = _PROMPT.format(question=question, evidence=evidence or "", columns=columns)
        response = self.llm.chat(prompt, system="You are a database reasoning expert.")
        try:
            data = json.loads(_strip_code_fence(response))
        except (json.JSONDecodeError, TypeError):
            return self._regex_fallback(response, columns)

        constraints: Dict[str, List[str]] = {}
        for key, val in data.items():
            if key == "reasoning":
                continue
            kws = _split_keywords(val)
            if kws:
                constraints[key.lower()] = kws
        return constraints

    def _regex_fallback(self, response: str, columns: List[str]) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for col in columns:
            m = re.search(rf'"{re.escape(col)}"\s*:\s*"([^"]*)"', response, re.IGNORECASE)
            if m:
                kws = _split_keywords(m.group(1))
                if kws:
                    out[col.lower()] = kws
        return out
