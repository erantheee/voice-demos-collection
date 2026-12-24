from __future__ import annotations

import json
import pathlib
from typing import Any

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
QUOTES_PATH = DATA_DIR / "quotes.json"


def _has_zh(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


class QuoteMatcher:
    """Fast-path matcher for classic character battlecries & catchphrases."""

    def __init__(self) -> None:
        self._quotes: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> None:
        if QUOTES_PATH.exists():
            self._quotes = json.loads(QUOTES_PATH.read_text(encoding="utf-8"))
        else:
            self._quotes = []

    def match(self, text: str, card_id: str) -> dict[str, Any] | None:
        cleaned = (text or "").strip().lower()
        if not cleaned or len(cleaned) > 24:
            return None
        use_zh = _has_zh(cleaned)
        for q in self._quotes:
            card_ids = q.get("card_ids") or []
            if card_ids and card_id not in card_ids:
                continue
            for trig in q.get("triggers") or []:
                t = trig.strip().lower()
                if t and (cleaned == t or t in cleaned):
                    line = q["line_zh"] if use_zh else q["line_en"]
                    return {
                        "quote_id": q["id"],
                        "rp_line": line,
                        "audio_tag": q.get("audio_tag", ""),
                        "detected_emotion": q.get("emotion", "calm"),
                        "emote": q.get("emote", ""),
                        "acting_direction": "经典台词快路径，情绪饱满直出",
                        "inner_meaning": "",
                        "sfx_prompt": None,
                        "fast_path": True,
                    }
        return None
