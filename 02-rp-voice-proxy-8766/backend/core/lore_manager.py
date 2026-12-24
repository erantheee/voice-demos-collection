from __future__ import annotations

import pathlib
import re
from typing import Any

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
BUILTIN_LORE_DIR = DATA_DIR / "lore"
USER_LORE_DIR = DATA_DIR / "user_lore"
USER_LORE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_id(name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", name).strip("_")
    return (stem or "custom_lore")[:48]


class LoreManager:
    """Manages built-in and community-imported Lore Packs (.md / .txt)."""

    def list_packs(self) -> list[dict[str, Any]]:
        packs: list[dict[str, Any]] = []
        for folder, builtin in ((BUILTIN_LORE_DIR, True), (USER_LORE_DIR, False)):
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() not in (".md", ".txt") or not p.is_file():
                    continue
                text = p.read_text(encoding="utf-8", errors="ignore")
                first_line = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), p.stem)
                packs.append({
                    "lore_id": f"{'builtin' if builtin else 'user'}:{p.stem}",
                    "title": first_line[:60],
                    "builtin": builtin,
                    "chars": len(text),
                })
        return packs

    def get_content(self, lore_id: str | None) -> str:
        if not lore_id or lore_id == "none":
            return ""
        if ":" in lore_id:
            scope, stem = lore_id.split(":", 1)
            folder = BUILTIN_LORE_DIR if scope == "builtin" else USER_LORE_DIR
        else:
            folder, stem = BUILTIN_LORE_DIR, lore_id
        for ext in (".md", ".txt"):
            cand = folder / f"{stem}{ext}"
            if cand.exists() and cand.is_file():
                return cand.read_text(encoding="utf-8", errors="ignore")[:6000]
        return ""

    def save_user_pack(self, filename: str, content: str) -> dict[str, Any]:
        stem = _safe_id(pathlib.Path(filename).stem)
        target = USER_LORE_DIR / f"{stem}.md"
        target.write_text(content[:12000], encoding="utf-8")
        first_line = next((ln.lstrip("# ").strip() for ln in content.splitlines() if ln.strip()), stem)
        return {
            "lore_id": f"user:{stem}",
            "title": first_line[:60],
            "builtin": False,
            "chars": len(content),
        }

    def delete_user_pack(self, lore_id: str) -> bool:
        if not lore_id.startswith("user:"):
            return False
        stem = lore_id.split(":", 1)[1]
        for ext in (".md", ".txt"):
            cand = USER_LORE_DIR / f"{stem}{ext}"
            if cand.exists():
                cand.unlink()
                return True
        return False
