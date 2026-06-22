"""Thin OpenAI client wrapper used across all FGTR stages.

Centralizes (a) reading the API key from the environment, (b) chat completion,
and (c) embeddings, with simple retry. No API key is ever hardcoded.
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence

from openai import OpenAI

from .config import Config, load_config


class LLMClient:
    def __init__(self, config: Optional[Config] = None):
        self.cfg = config or load_config()
        llm = self.cfg.get("llm", {})
        self.chat_model: str = llm.get("chat_model", "gpt-4o-mini")
        self.embedding_model: str = llm.get("embedding_model", "text-embedding-3-small")
        self.temperature: float = float(llm.get("temperature", 0.2))
        self.max_retries: int = int(llm.get("max_retries", 3))
        self.timeout: int = int(llm.get("request_timeout", 60))
        self.__client: Optional[OpenAI] = None  # created lazily on first use

    @property
    def _client(self) -> OpenAI:
        """Instantiate the OpenAI client on first use (keeps imports cheap and
        avoids requiring a live key/SDK just to construct the pipeline)."""
        if self.__client is None:
            self.__client = OpenAI(
                api_key=self.cfg.openai_api_key,
                base_url=self.cfg.openai_base_url,
                timeout=self.timeout,
            )
        return self.__client

    # ---- chat ----
    def chat(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        system: str = "You are a helpful assistant.",
    ) -> str:
        """Single-turn chat completion, returns the stripped text."""
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=model or self.chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature if temperature is None else temperature,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:  # noqa: BLE001 - retry on any transient API error
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"chat() failed after {self.max_retries} retries: {last_err}")

    # ---- embeddings ----
    def embed(self, texts: Sequence[str], *, model: Optional[str] = None) -> List[List[float]]:
        """Embed a batch of texts; returns one vector per input."""
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.embeddings.create(
                    model=model or self.embedding_model,
                    input=list(texts),
                )
                return [d.embedding for d in resp.data]
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"embed() failed after {self.max_retries} retries: {last_err}")

    def embed_one(self, text: str, *, model: Optional[str] = None) -> List[float]:
        return self.embed([text], model=model)[0]
