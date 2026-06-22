"""Stage 1a - Question Parsing.

Decompose the natural-language question (and optional hint/evidence) into a set
of key elements (keywords, key-phrases, named entities) that anchor the
subsequent schema-mapping stage.  This is ``E = Parse(Q)`` in the paper.
"""
from __future__ import annotations

from typing import List

from ..json_utils import extract_list_field, extract_str_field
from ..llm import LLMClient

_PROMPT = """\
#Analyze the given question and hint to identify and extract keywords, keyphrases, and named entities. These elements are crucial for understanding the core components of the inquiry and the guidance provided.
Instructions:
1. Read the Question Carefully: Understand the primary focus and specific details of the question. Look for any named entities (such as organizations, locations, etc.), technical terms, and other phrases that encapsulate important aspects of the inquiry.
2. Analyze the Hint: The hint is designed to direct attention toward certain elements relevant to answering the question. Extract any keywords, phrases, or named entities that could provide further clarity.
3. List Keyphrases and Entities: Combine your findings from both the question and the hint into a single list.
##Example1:
>Input: What are the names of customers who have not taken a Mortage loan?
>Output: {{"extraction":["names of customers","Mortage loan"]}}
##Example2:
>Input: Give me the claim date, settlement date for all the claims whose claimed amount is larger than the average.
>Output: {{"extraction":["claim date", "settlement date", "claims","claimed amount"]}}
##Example3:
>Input: What is the average score of Stephen Turner's posts?
>Output: {{"extraction":["average score", "Stephen Turner's posts"]}}
##Question: {question}
##Hint: {evidence}
#Your answer should strictly follow the following json format.
{{
"reasoning":"....",
"extraction":["entity_name",....]
}}
# Your answer should just be a json:
"""


class QuestionParser:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def parse(self, question: str, evidence: str = "") -> dict:
        """Return ``{"entities": [...], "reasoning": "..."}``."""
        prompt = _PROMPT.format(question=question, evidence=evidence or "")
        response = self.llm.chat(prompt, system="You are a helpful assistant.")
        return {
            "entities": extract_list_field(response, "extraction"),
            "reasoning": extract_str_field(response, "reasoning"),
        }
