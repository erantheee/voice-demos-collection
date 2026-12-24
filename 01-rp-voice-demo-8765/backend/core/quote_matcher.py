from __future__ import annotations
import json
import pathlib
from typing import Any

QUOTES_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "quotes" / "wow_quotes.json"


class QuoteMatcher:
    """Fast-path WoW classic quote matcher (<5ms, zero LLM latency)."""

    def __init__(self, quotes_path: pathlib.Path = QUOTES_PATH):
        self._quotes: dict[str, list[dict[str, Any]]] = {}
        if quotes_path.exists():
            self._quotes = json.loads(quotes_path.read_text(encoding="utf-8"))

    def match(self, text: str, race_key: str) -> dict[str, Any] | None:
        if not text:
            return None
        normalized = text.strip().lower()
        candidates = self._quotes.get(race_key, [])
        for q in candidates:
            for trig in q.get("triggers", []):
                if trig.lower() in normalized:
                    return q
        return None

    def list_quotes(self, race_key: str) -> list[dict[str, Any]]:
        return self._quotes.get(race_key, [])
