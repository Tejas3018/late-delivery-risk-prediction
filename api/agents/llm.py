"""Thin OpenAI wrapper: one call site, JSON parsing, retries, and a hard fallback path.

Agents never depend on the LLM for numbers — only for wording. If the key is missing, the call
times out, or the response is not valid JSON, `ask_json` returns None and the agent uses its
deterministic fallback.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from config import get_settings

log = logging.getLogger(__name__)


class LLMClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._client = None
        if self.settings.llm_available:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=self.settings.openai_api_key,
                    timeout=self.settings.llm_timeout_s,
                    max_retries=1,
                )
            except Exception as exc:  # pragma: no cover - import/construct failure
                log.warning("OpenAI client unavailable: %s", exc)
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    @property
    def model(self) -> str | None:
        return self.settings.openai_model if self.available else None

    def ask_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        retries: int = 1,
    ) -> dict[str, Any] | None:
        """Return a JSON object matching `schema` (a JSON-schema fragment), or None."""
        if not self.available:
            return None
        payload = {
            "type": "json_schema",
            "json_schema": {"name": "response", "strict": True, "schema": schema},
        }
        for attempt in range(retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.settings.openai_model,
                    temperature=self.settings.llm_temperature,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format=payload,
                )
                content = response.choices[0].message.content or ""
                return _parse_json(content)
            except Exception as exc:
                log.warning("LLM call failed (attempt %d/%d): %s", attempt + 1, retries + 1, exc)
                if attempt < retries:
                    time.sleep(0.5)
        return None


def _parse_json(content: str) -> dict[str, Any] | None:
    try:
        data = json.loads(content)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(content[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
