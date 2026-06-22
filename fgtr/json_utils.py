"""Robust extraction of fields from (possibly malformed) LLM JSON output.

LLMs often return JSON wrapped in prose or with minor syntax errors. These
helpers try a strict parse first, then fall back to regex.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def extract_str_field(response: str, key: str) -> str:
    """Return the string value of ``"key": "..."`` (empty string if absent)."""
    try:
        data = json.loads(_strip_code_fence(response))
        val = data.get(key, "")
        return str(val) if val is not None else ""
    except (json.JSONDecodeError, AttributeError):
        m = re.search(rf'"{re.escape(key)}"\s*:\s*"([^"]*)"', response)
        return m.group(1) if m else ""


def extract_list_field(response: str, key: str) -> List[str]:
    """Return the list value of ``"key": [...]`` as a list of clean strings."""
    # strict parse first
    try:
        data = json.loads(_strip_code_fence(response))
        val = data.get(key, [])
        if isinstance(val, list):
            return [str(v).strip() for v in val if str(v).strip()]
    except (json.JSONDecodeError, AttributeError):
        pass
    # regex fallback: grab the bracketed body and split
    m = re.search(rf'"{re.escape(key)}"\s*:\s*\[([^\]]*)]', response, re.DOTALL)
    if not m:
        return []
    body = m.group(1)
    items = [s.strip().strip('"').strip("'") for s in body.split(",")]
    return [s for s in items if s]
