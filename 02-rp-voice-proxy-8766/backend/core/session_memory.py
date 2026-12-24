from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import certifi
import httpx

# Pure RAM ephemeral session store (NEVER written to disk, cleared on reset or process exit)
_SESSIONS: dict[str, dict[str, Any]] = {}
_TTL_SECONDS = 4 * 3600  # auto-evict idle sessions after 4 hours

_VALID_EMOTIONS = {"angry", "happy", "sad", "fearful", "disgusted", "surprised", "calm"}


def _prune_expired() -> None:
    now = time.time()
    expired = [sid for sid, st in _SESSIONS.items() if (now - st.get("updated_at", 0)) > _TTL_SECONDS]
    for sid in expired:
        _SESSIONS.pop(sid, None)


def _parse_initial_vitals(card: dict[str, Any] | None) -> tuple[int, int]:
    """Extract initial (hp_max, san_max) from card.meta.sheet_stats if present."""
    stats = str(((card or {}).get("meta") or {}).get("sheet_stats") or "")
    hp_m = re.search(r"(?:HP|生命值?)\s*[:：]?\s*(\d{1,3})", stats, re.IGNORECASE)
    san_m = re.search(r"(?:SAN|理智值?)\s*[:：]?\s*(\d{1,3})", stats, re.IGNORECASE)
    hp_max = max(1, min(99, int(hp_m.group(1)))) if hp_m else 10
    san_max = max(10, min(99, int(san_m.group(1)))) if san_m else 70
    return hp_max, san_max


def get_or_create_session(session_id: str = "default", card: dict[str, Any] | None = None) -> dict[str, Any]:
    _prune_expired()
    sid = (session_id or "default").strip() or "default"
    st = _SESSIONS.get(sid)
    card_id = (card or {}).get("card_id", "")
    if st is None or (card_id and st.get("card_id") and st.get("card_id") != card_id):
        hp_max, san_max = _parse_initial_vitals(card)
        st = {
            "session_id": sid,
            "card_id": card_id,
            "hp": {"current": hp_max, "max": hp_max},
            "san": {"current": san_max, "max": san_max},
            "conditions": [],
            "baseline_emotion": "calm",
            "summary": "",
            "recent_turns": [],
            "updated_at": time.time(),
        }
        _SESSIONS[sid] = st
    elif card and not st.get("card_id"):
        st["card_id"] = card_id
    return st


def reset_session(session_id: str = "default", card: dict[str, Any] | None = None) -> dict[str, Any]:
    """Completely wipe ephemeral memory for a session (privacy guarantee between TRPG sessions)."""
    sid = (session_id or "default").strip() or "default"
    _SESSIONS.pop(sid, None)
    return get_or_create_session(sid, card)


def get_session_snapshot(session_id: str = "default", card: dict[str, Any] | None = None) -> dict[str, Any]:
    st = get_or_create_session(session_id, card)
    return {
        "session_id": st["session_id"],
        "card_id": st["card_id"],
        "hp": dict(st["hp"]),
        "san": dict(st["san"]),
        "conditions": list(st["conditions"]),
        "baseline_emotion": st["baseline_emotion"],
        "summary": st["summary"],
        "turn_count": len(st["recent_turns"]),
        "recent_turns": list(st["recent_turns"][-6:]),
        "updated_at": int(st["updated_at"]),
    }


def apply_manual_event(
    session_id: str,
    hp_delta: int = 0,
    san_delta: int = 0,
    add_condition: str = "",
    remove_condition: str = "",
    kp_note: str = "",
    card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Immediate user/KP event update (e.g. -SAN button, 受伤 button, or pasted KP description)."""
    st = get_or_create_session(session_id, card)
    if hp_delta:
        st["hp"]["current"] = max(0, min(st["hp"]["max"], st["hp"]["current"] + int(hp_delta)))
    if san_delta:
        st["san"]["current"] = max(0, min(st["san"]["max"], st["san"]["current"] + int(san_delta)))
    if add_condition.strip():
        cond = add_condition.strip()[:24]
        if cond not in st["conditions"]:
            st["conditions"] = (st["conditions"] + [cond])[-5:]
    if remove_condition.strip():
        st["conditions"] = [c for c in st["conditions"] if c != remove_condition.strip()]
    if kp_note.strip():
        st["recent_turns"].append({"role": "kp", "text": kp_note.strip()[:220]})
        st["recent_turns"] = st["recent_turns"][-8:]
        _apply_fast_state_rules(st, kp_note.strip(), role="kp")
    _recompute_baseline(st)
    st["updated_at"] = time.time()
    return get_session_snapshot(session_id, card)


def _is_ooc_banter(text: str) -> bool:
    """Detect pure OOC chat/jokes that should NOT erase active horror/injury state."""
    t = (text or "").strip()
    if not t:
        return True
    ooc_markers = ("找一下我人物卡", "人物卡在哪", "喜剧片", "庆祝餐", "哈哈哈哈", "笑死", "稍等一下", "外卖", "喝口水")
    return any(m in t for m in ooc_markers)


def _apply_fast_state_rules(st: dict[str, Any], text: str, role: str = "pc") -> bool:
    """0ms deterministic extraction of CoC HP/SAN/injury events from speech or KP notes. Returns True if changed."""
    t = (text or "").strip()
    if not t or _is_ooc_banter(t):
        return False

    changed = False
    # Explicit SAN loss: "掉5点SAN" / "扣了3点理智" / "SC失败"
    m_san_loss = re.search(r"(?:掉|扣|损失|减)了?\s*(\d{1,2})\s*点?\s*(?:SAN|san|理智)", t)
    if m_san_loss:
        delta = int(m_san_loss.group(1))
        st["san"]["current"] = max(0, st["san"]["current"] - delta)
        changed = True
    elif any(k in t.upper() for k in ("SC失败", "SC 失败", "理智检定失败", "掉SAN", "掉 SAN", "疯狂发作")):
        st["san"]["current"] = max(0, st["san"]["current"] - 4)
        if "理智动摇" not in st["conditions"]:
            st["conditions"] = (st["conditions"] + ["理智动摇"])[-5:]
        changed = True

    # Explicit HP loss / remaining HP
    m_hp_loss = re.search(r"(?:掉|扣|受了|减)了?\s*(\d{1,2})\s*点?\s*(?:HP|hp|血|生命)", t)
    m_hp_left = re.search(r"(?:只剩|还剩|剩)\s*(\d{1,2})\s*(?:点|滴)?\s*(?:HP|hp|血|生命)", t)
    if m_hp_loss:
        delta = int(m_hp_loss.group(1))
        st["hp"]["current"] = max(0, st["hp"]["current"] - delta)
        changed = True
    elif m_hp_left:
        st["hp"]["current"] = max(0, min(st["hp"]["max"], int(m_hp_left.group(1))))
        changed = True

    # Healing / First Aid success
    m_heal = re.search(r"(?:急救成功|医学成功|包扎|回复|恢复)\s*(?:了)?\s*(\d{1,2})?\s*(?:点|滴)?\s*(?:HP|hp|血)?", t)
    if m_heal and any(k in t for k in ("急救成功", "医学成功", "恢复", "回复", "稳住伤情")):
        heal = int(m_heal.group(1)) if m_heal.group(1) else 2
        st["hp"]["current"] = min(st["hp"]["max"], st["hp"]["current"] + heal)
        st["conditions"] = [c for c in st["conditions"] if c not in ("重伤失血", "受伤")]
        changed = True

    # Injury / horror conditions
    if any(k in t for k in ("重伤", "流血", "失血", "骨折", "断了", "被砍", "被抓伤", "打中")):
        if "受伤" not in st["conditions"]:
            st["conditions"] = (st["conditions"] + ["受伤"])[-5:]
        if not m_hp_loss and not m_hp_left:
            st["hp"]["current"] = max(1, st["hp"]["current"] - 2)
        changed = True

    if any(k in t for k in ("尸体", "触手", "怪物", "镜中人", "非人", "诡异", "血迹")):
        if st["baseline_emotion"] == "calm":
            st["baseline_emotion"] = "fearful"
            changed = True

    if changed:
        _recompute_baseline(st)
    return changed


def _recompute_baseline(st: dict[str, Any]) -> None:
    hp_ratio = st["hp"]["current"] / max(1, st["hp"]["max"])
    san_lost = st["san"]["max"] - st["san"]["current"]
    cond_txt = " ".join(st["conditions"])
    if hp_ratio <= 0.45 or any(k in cond_txt for k in ("重伤", "受伤", "失血", "骨折")):
        st["baseline_emotion"] = "sad" if hp_ratio <= 0.35 else "fearful"
    elif san_lost >= 10 or "疯狂" in cond_txt or "理智动摇" in cond_txt:
        st["baseline_emotion"] = "fearful"


def record_turn_fast(session_id: str, role: str, text: str, card: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool]:
    """0ms synchronous memory update on the hot path. Returns (state, vitals_already_applied)."""
    st = get_or_create_session(session_id, card)
    t = (text or "").strip()
    changed = False
    if t and not _is_ooc_banter(t):
        st["recent_turns"].append({"role": role, "text": t[:220]})
        st["recent_turns"] = st["recent_turns"][-8:]
        changed = _apply_fast_state_rules(st, t, role=role)
        st["updated_at"] = time.time()
    return st, changed


def get_memory_acting_overlay(session_id: str, card: dict[str, Any] | None = None) -> dict[str, Any]:
    """0ms read on hot path: convert live session HP/SAN/conditions into acting cues for TTS."""
    st = get_or_create_session(session_id, card)
    hp_ratio = st["hp"]["current"] / max(1, st["hp"]["max"])
    san_lost = st["san"]["max"] - st["san"]["current"]
    cond_txt = " ".join(st["conditions"])

    extra_tag = ""
    speed_delta = 0.0
    level_floor = 0
    emo_hint = st.get("baseline_emotion", "calm")

    if hp_ratio <= 0.45 or any(k in cond_txt for k in ("重伤", "受伤", "失血", "骨折")):
        extra_tag = "[pants]" if hp_ratio <= 0.35 else "[groans]"
        speed_delta = -0.07
        level_floor = max(level_floor, 55 if hp_ratio <= 0.35 else 40)
        if emo_hint == "calm":
            emo_hint = "sad"
    if san_lost >= 15 or "疯狂" in cond_txt:
        extra_tag = extra_tag or "[gasps]"
        level_floor = max(level_floor, 75)
        emo_hint = "fearful"
    elif san_lost >= 5 or "理智动摇" in cond_txt:
        extra_tag = extra_tag or "[gasps]"
        level_floor = max(level_floor, 45)
        if emo_hint == "calm":
            emo_hint = "fearful"

    return {
        "emotion_hint": emo_hint,
        "extra_tag": extra_tag,
        "speed_delta": speed_delta,
        "level_floor": level_floor,
        "hp_pct": int(round(hp_ratio * 100)),
        "san_current": st["san"]["current"],
        "san_max": st["san"]["max"],
        "conditions": list(st["conditions"]),
    }


def update_session_memory_bg(
    session_id: str,
    latest_text: str,
    card: dict[str, Any] | None = None,
    allow_vital_deltas: bool = False,
) -> None:
    """Background async LLM rollup: updates summary (<=150 chars), conditions & baseline_emotion without double-counting HP/SAN."""
    t = (latest_text or "").strip()
    if not t or len(t) < 4 or _is_ooc_banter(t):
        return
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        return
    st = get_or_create_session(session_id, card)
    meta = (card or {}).get("meta") or {}
    recent_str = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in st["recent_turns"][-6:])
    prompt = (
        "你是跑团(CoC/TRPG)后台状态追踪器。根据角色卡底稿、当前状态和最新对话，更新本局临时记忆。\n"
        "规则：\n"
        "1) 区分 IC 剧情与 OOC 闲聊/笑场：纯 OOC 吐槽绝不能把已有的恐怖/受伤基调清零；\n"
        "2) 若出现明确的掉SAN/扣血/受伤/治愈事件，输出对应 hp_delta/san_delta（无变化填 0）；\n"
        "3) summary 压缩在 120 字以内，只留影响角色当前情绪的剧情要点；\n"
        "4) baseline_emotion 只能选: angry, happy, sad, fearful, disgusted, surprised, calm。\n"
        '返回严格 JSON: {"hp_delta":0,"san_delta":0,"add_conditions":[],"remove_conditions":[],"baseline_emotion":"calm","summary":"..."}'
    )
    user_msg = (
        f"角色：{meta.get('name_zh') or meta.get('name', 'PC')}（{meta.get('title', '')}）\n"
        f"当前状态：HP {st['hp']['current']}/{st['hp']['max']} | SAN {st['san']['current']}/{st['san']['max']} | 标签：{st['conditions']}\n"
        f"旧摘要：{st['summary'] or '（刚开局）'}\n"
        f"近期对话：\n{recent_str}"
    )
    try:
        with httpx.Client(base_url="https://api.deepseek.com", timeout=8.0, verify=certifi.where()) as c:
            r = c.post(
                "/chat/completions",
                headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                json={
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "max_tokens": 220,
                },
            )
            if r.status_code != 200:
                return
            data = json.loads(r.json()["choices"][0]["message"]["content"])
    except Exception:
        return

    # Guard against session having been reset while LLM was in flight
    if _SESSIONS.get(session_id) is not st:
        return

    if allow_vital_deltas:
        hp_d = int(data.get("hp_delta") or 0)
        san_d = int(data.get("san_delta") or 0)
        if -15 <= hp_d <= 15 and hp_d != 0:
            st["hp"]["current"] = max(0, min(st["hp"]["max"], st["hp"]["current"] + hp_d))
        if -30 <= san_d <= 20 and san_d != 0:
            st["san"]["current"] = max(0, min(st["san"]["max"], st["san"]["current"] + san_d))
    for cond in (data.get("add_conditions") or [])[:2]:
        c_str = str(cond).strip()[:24]
        if c_str and c_str not in st["conditions"]:
            st["conditions"] = (st["conditions"] + [c_str])[-5:]
    rem = {str(x).strip() for x in (data.get("remove_conditions") or [])}
    if rem:
        st["conditions"] = [c for c in st["conditions"] if c not in rem]
    emo = str(data.get("baseline_emotion") or "").strip().lower()
    if emo in _VALID_EMOTIONS:
        st["baseline_emotion"] = emo
    summ = str(data.get("summary") or "").strip()
    if summ:
        st["summary"] = summ[:150]
    st["updated_at"] = time.time()
