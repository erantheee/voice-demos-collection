from __future__ import annotations
import asyncio
import base64
import json
import os
import pathlib
from typing import Any

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
load_dotenv(ENV_PATH)

from backend.core.avatar_foundry import (
    CORES3_AVATAR_H,
    CORES3_AVATAR_W,
    generate_avatar_for_card,
    load_avatar_rgb565,
)
from backend.core.cores3_bridge import (
    STATE_AVATAR_SPEAKING,
    STATE_IDLE,
    STATE_THINKING,
    STATE_USER_SPEAKING,
    CoreS3Bridge,
)
from backend.core.quote_matcher import QuoteMatcher
from backend.core.rp_engine import complete_partial_card, generate_trp3_card, roll_trp3_card, run_rp_transform
from backend.core.voice_foundry import VoiceFoundry

app = FastAPI(title="Azeroth RP Voice Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PRESETS_PATH = ROOT_DIR / "backend" / "data" / "presets" / "wow_presets.json"
USER_CARDS_PATH = ROOT_DIR / "backend" / "data" / "user_cards.json"
USER_VOICES_DIR = ROOT_DIR / "backend" / "data" / "user_samples"
USER_VOICES_DIR.mkdir(parents=True, exist_ok=True)


def _load_user_cards() -> list[dict[str, Any]]:
    if not USER_CARDS_PATH.exists():
        return []
    try:
        return json.loads(USER_CARDS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_user_cards(cards: list[dict[str, Any]]) -> None:
    USER_CARDS_PATH.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")

quote_matcher = QuoteMatcher()
foundry = VoiceFoundry()
cores3 = CoreS3Bridge()

# In-memory session store for Demo simplicity
_session_ref_audio: dict[str, bytes] = {}
_ws_clients: set[WebSocket] = set()
_hw_context: dict[str, Any] = {
    "card": None,
    "player_tier": "experience",
    "speed": 1.15,
    "drama": 0.70,
    "acting_style": "auto",
    "voice_engine": "minimax_cn",
    "director_mode": False,
    "avatar_key": None,
    "style": "cartoon_chibi",
    "live_enabled": False,
}


def _pick_chinese_fallback_voice(voices: list[dict[str, Any]], card: dict[str, Any], is_creature: bool = False) -> str | None:
    """Pick a native Chinese cloned/custom voice matching gender/race instead of English premade voices (Roger/Sarah)."""
    if not voices:
        return None
    meta = card.get("meta") or {}
    race_key = str(meta.get("race_key", "")).lower()
    gender = str(meta.get("gender", ""))
    is_female = any(k in gender for k in ("女", "female", "girl", "woman"))

    def _find_by(keywords: tuple[str, ...]) -> str | None:
        for v in voices:
            name = (v.get("name") or "").lower()
            if any(k in name for k in keywords):
                return v["voice_id"]
        return None

    if is_creature or race_key == "murloc":
        vid = _find_by(("摩戈尔", "murloc"))
        if vid:
            return vid
    if race_key == "goblin":
        vid = _find_by(("地精", "goblin", "嘎吱"))
        if vid:
            return vid
    if race_key == "undead":
        vid = _find_by(("古尔丹", "亡灵"))
        if vid:
            return vid
    if is_female:
        vid = _find_by(("泰兰德", "罗莎", "女"))
        if vid:
            return vid
    # Male / generic Chinese fallback: prefer native Chinese cloned voices over English premade
    vid = _find_by(("拉斯塔哈", "古尔丹", "赞吉尔", "泰兰德"))
    if vid:
        return vid
    custom = next((v for v in voices if v.get("category") in ("cloned", "generated")), None)
    return custom["voice_id"] if custom else voices[0]["voice_id"]
_hw_busy_lock = asyncio.Lock()


async def _broadcast_hw(payload: dict[str, Any]) -> None:
    if not _ws_clients:
        return
    dead: list[WebSocket] = []
    msg = json.dumps(payload, ensure_ascii=False)
    for ws in list(_ws_clients):
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.discard(ws)


def _ascii_label(card: dict[str, Any]) -> tuple[str, str]:
    meta = card.get("meta") or {}
    race_key = (meta.get("race_key") or "hero").upper().replace("_", " ")
    forms = card.get("forms") or []
    active = next((f for f in forms if f.get("form_id") == card.get("active_form_id")), forms[0] if forms else {})
    form_id = (active.get("form_id") or "default").upper().replace("_", " ")
    return race_key[:18], form_id[:16]


async def _push_avatar_to_cores3(cache_key: str, card: dict[str, Any] | None = None) -> bool:
    if not cores3.connected:
        return False
    pair = load_avatar_rgb565(cache_key)
    if not pair:
        return False
    idle_rgb, talk_rgb = pair
    if card:
        n_lbl, f_lbl = _ascii_label(card)
        await asyncio.to_thread(cores3.set_meta, n_lbl, f_lbl, "READY")
    ok = await asyncio.to_thread(
        cores3.push_avatar_rgb565,
        cache_key,
        idle_rgb,
        talk_rgb,
        CORES3_AVATAR_W,
        CORES3_AVATAR_H,
    )
    if ok:
        await _broadcast_hw({"type": "cores3_avatar_synced", "cache_key": cache_key})
    return ok


async def _on_cores3_event(evt: dict[str, Any]) -> None:
    await _broadcast_hw(evt)
    if evt.get("type") == "cores3_status" and evt.get("connected"):
        # Re-sync active avatar whenever CoreS3 connects or reboots
        card = _hw_context.get("card")
        avatar_key = _hw_context.get("avatar_key")
        if not card:
            presets = _load_presets()
            if presets:
                card = presets[0]
                _hw_context["card"] = card
        if card and not avatar_key:
            try:
                av = await asyncio.to_thread(generate_avatar_for_card, card, _hw_context["style"], False)
                avatar_key = av["cache_key"]
                _hw_context["avatar_key"] = avatar_key
            except Exception:
                avatar_key = None
        if avatar_key:
            await _push_avatar_to_cores3(avatar_key, card)


async def _on_cores3_utterance(wav_bytes: bytes, force: bool = False) -> None:
    """Low-latency CoreS3 hardware voice pipeline: runs when Live Interpreter is enabled OR when PTT triggers force=True."""
    if not force and not _hw_context.get("live_enabled", False):
        return
    if _hw_busy_lock.locked():
        return
    async with _hw_busy_lock:
        import time as _time
        t0 = _time.perf_counter()
        card = _hw_context.get("card")
        if not card:
            presets = _load_presets()
            card = presets[0] if presets else None
            _hw_context["card"] = card
        if not card:
            return

        await asyncio.to_thread(cores3.set_state, STATE_THINKING, 0)
        await _broadcast_hw({"type": "cores3_thinking"})

        try:
            player_tier = _hw_context.get("player_tier", "experience")
            speed = float(_hw_context.get("speed", 1.18))
            drama = float(_hw_context.get("drama", 0.88))

            race_key = (card.get("meta") or {}).get("race_key", "other")
            forms = card.get("forms") or []
            active_form = next((f for f in forms if f["form_id"] == card.get("active_form_id")), forms[0] if forms else {})
            lang_mode = active_form.get("language_mode", "human_speech")
            voice_id = (card.get("voice_profile") or {}).get("voice_id")

            # Ultra-fast path for Veteran mode: 0 LLM hops, direct ElevenLabs STS!
            if player_tier == "veteran" and lang_mode == "human_speech" and foundry.has_key():
                if not voice_id:
                    voices = await foundry.list_voices()
                    voice_id = voices[0]["voice_id"] if voices else None
                if voice_id:
                    t_tts = _time.perf_counter()
                    out_audio = await foundry.voice_changer_sts(
                        voice_id, wav_bytes, filename="cores3.wav", mime_type="audio/wav"
                    )
                    tts_ms = int((_time.perf_counter() - t_tts) * 1000)
                    total_ms = int((_time.perf_counter() - t0) * 1000)
                    rp_res = {
                        "heard_text": "（CoreS3 极速直转）",
                        "detected_emotion": "live",
                        "rp_line": "（原词原语气极速变声输出）",
                        "emote": f"/e {card['meta']['name']} 开口说道。",
                        "inner_meaning": "",
                        "language_mode": lang_mode,
                        "active_form_name": active_form.get("name", ""),
                        "veteran_passthrough": True,
                        "audio_base64": base64.b64encode(out_audio).decode("ascii"),
                        "audio_mime": "audio/mpeg",
                        "audio_status": "ok",
                        "source": "cores3_mic",
                        "latency_ms": {"llm_ms": 0, "tts_ms": tts_ms, "total_ms": total_ms},
                    }
                    await _broadcast_hw({"type": "cores3_rp_result", "result": rp_res})
                    if not _ws_clients:
                        await asyncio.to_thread(cores3.set_state, STATE_IDLE, 0)
                    return

            # Fast live LLM transform (compact schema -> ~65% fewer output tokens)
            t_llm = _time.perf_counter()
            rp_res = await asyncio.to_thread(
                run_rp_transform,
                card=card,
                player_tier=player_tier,
                text_input=None,
                audio_bytes=wav_bytes,
                audio_mime="audio/wav",
                matched_quote=None,
                fast_live=True,
            )
            llm_ms = int((_time.perf_counter() - t_llm) * 1000)

            heard = (rp_res.get("heard_text") or "").strip()
            if not heard or heard in ("...", "。", "嗯", "啊", ""):
                await asyncio.to_thread(cores3.set_state, STATE_IDLE, 0)
                await _broadcast_hw({"type": "cores3_skipped"})
                return

            quote_lookup_key = "klingon" if lang_mode == "klingon_speech" else race_key
            q = quote_matcher.match(heard, quote_lookup_key)
            if q and lang_mode != "non_human_strict":
                rp_res["rp_line"] = q["line"]
                rp_res["fast_path"] = True

            # Single-hop ultra-low-latency TTS
            t_tts = _time.perf_counter()
            audio_b64 = None
            audio_mime_out = "audio/mpeg"
            audio_status = "ok"
            voice_engine = _hw_context.get("voice_engine", "minimax_cn")
            acting_style = _hw_context.get("acting_style", "auto")
            is_creature = lang_mode == "creature_tts"
            try:
                if lang_mode == "non_human_strict":
                    if foundry.has_key():
                        sfx_prompt = rp_res.get("sfx_prompt") or active_form.get("sfx_hint") or f"short {race_key} creature sound"
                        mp3_bytes = await foundry.generate_sfx(sfx_prompt, duration_seconds=1.5)
                        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                    else:
                        audio_status = "missing_elevenlabs_key"
                elif voice_engine == "minimax_cn" and lang_mode != "klingon_speech" and not is_creature and foundry.has_minimax_key():
                    mp3_bytes, mm_info = await foundry.synthesize_minimax_tts(
                        text=rp_res["rp_line"],
                        card=card,
                        voice_id=voice_id,
                        acting_style=acting_style,
                        detected_emotion=rp_res.get("detected_emotion", ""),
                        audio_tag=rp_res.get("audio_tag", ""),
                        heard_text=rp_res.get("heard_text", ""),
                        speed=speed,
                        drama=drama,
                        fast_output=False,
                    )
                    rp_res["voice_debug"] = mm_info
                    audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                elif lang_mode == "klingon_speech" or (voice_engine == "gemini_direct" and not is_creature):
                    meta = card.get("meta") or {}
                    persona_hint = rp_res.get("acting_direction") or "、".join(meta.get("personality") or [])
                    w = await asyncio.to_thread(
                        foundry.direct_act_gemini_tts,
                        text=rp_res["rp_line"],
                        acting_style="klingon" if lang_mode == "klingon_speech" else acting_style,
                        gender=meta.get("gender", "男"),
                        emotion_hint=rp_res.get("detected_emotion", ""),
                        persona_direction=f"{meta.get('race', '')}·{meta.get('name', '')}：{persona_hint}",
                        fast=True,
                    )
                    audio_b64 = base64.b64encode(w).decode("ascii")
                    audio_mime_out = "audio/wav"
                elif foundry.has_key():
                    if not voice_id:
                        voices = await foundry.list_voices()
                        voice_id = _pick_chinese_fallback_voice(voices, card, is_creature=is_creature)
                    if voice_id:
                        if voice_engine == "dual_sts" and not is_creature:
                            meta = card.get("meta") or {}
                            persona_hint = rp_res.get("acting_direction") or "、".join(meta.get("personality") or [])
                            raw_wav = await asyncio.to_thread(
                                foundry.direct_act_gemini_tts,
                                text=rp_res["rp_line"],
                                acting_style=acting_style,
                                gender=meta.get("gender", "女"),
                                emotion_hint=rp_res.get("detected_emotion", ""),
                                persona_direction=f"{meta.get('race', '')}·{meta.get('name', '')}：{persona_hint}",
                                fast=True,
                            )
                            mp3_bytes = await foundry.voice_changer_sts(
                                voice_id=voice_id,
                                audio_bytes=raw_wav,
                                filename="directed.wav",
                                mime_type="audio/wav",
                                fast_output=True,
                            )
                        else:
                            el_model = "eleven_multilingual_v2" if is_creature else (
                                "eleven_turbo_v2_5" if voice_engine == "elevenlabs_fast" else "eleven_v3"
                            )
                            mp3_bytes = await foundry.synthesize_tts(
                                voice_id=voice_id,
                                text=rp_res["rp_line"],
                                audio_tag=rp_res.get("audio_tag", ""),
                                environment_id=None,
                                model_id=el_model,
                                speed=1.2 if is_creature else speed,
                                creature_mode=is_creature,
                                drama=drama,
                                fast_output=True,
                            )
                        audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                else:
                    audio_status = "missing_elevenlabs_key"
            except Exception as e:
                audio_status = f"audio_error: {e}"

            tts_ms = int((_time.perf_counter() - t_tts) * 1000)
            total_ms = int((_time.perf_counter() - t0) * 1000)

            rp_res["audio_base64"] = audio_b64
            rp_res["audio_mime"] = audio_mime_out
            rp_res["audio_status"] = audio_status
            rp_res["source"] = "cores3_mic"
            rp_res["latency_ms"] = {"llm_ms": llm_ms, "tts_ms": tts_ms, "total_ms": total_ms}

            await _broadcast_hw({"type": "cores3_rp_result", "result": rp_res})
            if not _ws_clients or not audio_b64:
                await asyncio.to_thread(cores3.set_state, STATE_IDLE, 0)
        except Exception as e:
            await asyncio.to_thread(cores3.set_state, STATE_IDLE, 0)
            await _broadcast_hw({"type": "cores3_error", "error": str(e)})


@app.on_event("startup")
async def _startup_hardware():
    cores3.on_event = _on_cores3_event
    cores3.on_utterance = _on_cores3_utterance
    cores3.start(asyncio.get_running_loop())


@app.on_event("shutdown")
async def _shutdown_hardware():
    cores3.stop()


def _load_presets() -> list[dict[str, Any]]:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))


@app.get("/")
async def index():
    return FileResponse(ROOT_DIR / "frontend" / "index.html")


@app.get("/api/status")
async def get_status():
    el_ok = False
    el_info = None
    el_error = None
    if foundry.has_key():
        try:
            el_info = await foundry.check_subscription()
            el_ok = True
        except Exception as e:
            el_error = str(e)
    return {
        "gemini_ready": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "elevenlabs_ready": el_ok,
        "elevenlabs_has_key": foundry.has_key(),
        "elevenlabs_info": el_info,
        "elevenlabs_error": el_error,
    }


class KeyUpdateReq(BaseModel):
    elevenlabs_api_key: str


@app.post("/api/config/elevenlabs-key")
async def update_elevenlabs_key(req: KeyUpdateReq):
    key = req.elevenlabs_api_key.strip()
    if not key:
        raise HTTPException(400, "Key cannot be empty")
    os.environ["ELEVENLABS_API_KEY"] = key
    set_key(str(ENV_PATH), "ELEVENLABS_API_KEY", key)
    try:
        info = await foundry.check_subscription()
        return {"ok": True, "subscription": info}
    except Exception as e:
        raise HTTPException(400, f"Key saved, but ElevenLabs check failed: {e}")


@app.get("/api/presets")
async def get_presets():
    return {"presets": _load_presets(), "user_cards": _load_user_cards()}


class SaveCardReq(BaseModel):
    card: dict[str, Any]


@app.post("/api/cards/save")
async def api_save_card(req: SaveCardReq):
    card = dict(req.card)
    cid = card.get("card_id") or f"saved_{abs(hash(json.dumps(card, sort_keys=True))) % 1000000}"
    if cid.startswith("preset_"):
        cid = f"saved_{cid}_{abs(hash(json.dumps(card, sort_keys=True))) % 10000}"
    card["card_id"] = cid
    card["is_saved"] = True
    cards = _load_user_cards()
    cards = [c for c in cards if c.get("card_id") != cid]
    cards.insert(0, card)
    _save_user_cards(cards)
    return {"ok": True, "card": card, "user_cards": cards}


@app.delete("/api/cards/{card_id}")
async def api_delete_card(card_id: str):
    cards = [c for c in _load_user_cards() if c.get("card_id") != card_id]
    _save_user_cards(cards)
    return {"ok": True, "user_cards": cards}


@app.get("/api/voices")
async def get_voices():
    mm_voices = foundry.list_minimax_voices()
    el_voices: list[dict[str, Any]] = []
    el_error = None
    if foundry.has_key():
        try:
            el_voices = await foundry.list_voices()
            for v in el_voices:
                v["provider"] = "elevenlabs"
        except Exception as e:
            el_error = str(e)
    return {
        "voices": mm_voices + el_voices,
        "needs_key": (not foundry.has_key()) and (not foundry.has_minimax_key()),
        "error": el_error,
    }


@app.get("/api/voice/minimax-preview")
async def api_minimax_preview(voice_id: str = "mm:junlang_nanyou"):
    if not foundry.has_minimax_key():
        raise HTTPException(400, "MINIMAX_API_KEY missing")
    try:
        mp3 = await foundry.get_minimax_preview(voice_id)
        return Response(content=mp3, media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(500, str(e))


class CardGenReq(BaseModel):
    idea: str = ""
    player_tier: str = "newbie"
    ideal_voice: str = ""


async def _infer_and_bind_voice_for_card(card: dict[str, Any], force_reselect: bool = True) -> dict[str, Any]:
    """Infer voice description + pick best matching default voice_id from character card text (timbre, accent, catchphrases)."""
    meta = card.get("meta") or {}
    st = meta.get("speech_traits") or {}
    vp = card.setdefault("voice_profile", {"mode": "inferred", "voice_id": None, "voice_name": "", "prompt_strength": 0.55})

    gender_str = str(meta.get("gender") or "")
    is_female = any(k in gender_str.lower() for k in ("女", "female", "woman", "girl"))
    race = str(meta.get("race") or "")
    race_key = str(meta.get("race_key") or "").lower()
    class_name = str(meta.get("class_name") or "")
    pers = "、".join(meta.get("personality") or [])
    markers = "、".join(st.get("accent_markers") or [])
    accent_cn = str(st.get("sentence_ending") or "").strip()
    ideal_cn = str(vp.get("ideal_voice_cn") or "").strip()

    combined_text = f"{race} {race_key} {class_name} {pers} {accent_cn} {markers} {ideal_cn}".lower()

    # Build clean English voice_description reflecting latest text edits
    gender_en = "female" if is_female else "male"
    timbre_bits: list[str] = []
    if any(k in combined_text for k in ("癫狂", "神经质", "葛瑞克", "歇斯底里", "godrick")):
        timbre_bits.append("unhinged, raspy, hysterical, sharp theatrical mad energy")
    if any(k in combined_text for k in ("王者", "霸气", "葛孚雷", "荷莱露", "洪亮", "战吼", "godfrey")):
        timbre_bits.append("booming, regal, deep commanding warrior king chest resonance")
    if any(k in combined_text for k in ("阴险", "地精", "奸笑", "尖细", "嘴贫", "goblin")):
        timbre_bits.append("high-pitched, pinched-throat, sly fast-talking mischievous tone")
    if any(k in combined_text for k in ("巨魔", "巫毒", "慵懒", "troll")):
        timbre_bits.append("gravelly, playful, raspy tribal cadence with dark humor")
    if any(k in combined_text for k in ("亡灵", "幽深", "冷幽默", "沙哑", "沧桑", "undead")):
        timbre_bits.append("weathered, dry, husky, brooding low-pitched dramatic timbre")
    if any(k in combined_text for k in ("空灵", "精灵", "清冷", "优雅", "御姐", "night_elf", "blood_elf")):
        timbre_bits.append("clear, ethereal, poised, silvery resonant fantasy timbre")
    if any(k in combined_text for k in ("少女", "活泼", "俏皮", "元气", "可爱", "猫")):
        timbre_bits.append("bright, lively, expressive youthful spirited cadence")
    if any(k in combined_text for k in ("低沉", "厚重", "压抑")):
        timbre_bits.append("deep, heavy, restrained resonant vocal texture")
    if not timbre_bits:
        timbre_bits.append("expressive theatrical fantasy RPG voice with clear articulation")

    inferred_desc = (
        f"Clear {gender_en} fantasy character voice for {meta.get('name', 'Hero')} ({race} {class_name}). "
        f"Style: {'; '.join(timbre_bits)}."
    )
    if accent_cn:
        inferred_desc += f" Cadence/Accent hint: {accent_cn}."
    if ideal_cn:
        inferred_desc += f" User voice direction: {ideal_cn}."

    # Update active form's voice_description so ElevenLabs Design / TTS reflects edits immediately
    forms = card.get("forms") or []
    active_form = next((f for f in forms if f.get("form_id") == card.get("active_form_id")), forms[0] if forms else None)
    if active_form:
        active_form["voice_description"] = inferred_desc

    # Pick best matching available voice from ElevenLabs library (unless user explicitly locked a custom cloned voice and didn't force)
    matched_voice_name = vp.get("voice_name") or ""
    if (force_reselect or not vp.get("voice_id")) and foundry.has_key():
        try:
            voices = await foundry.list_voices()
            best = None
            best_score = -999
            for v in voices:
                vname = (v.get("name") or "").lower()
                labels = v.get("labels") or {}
                vgender = str(labels.get("gender") or "").lower()
                vdesc = f"{vname} {labels.get('description', '')} {labels.get('accent', '')}".lower()
                score = 0
                # Gender alignment (strongest weight)
                if is_female:
                    if vgender == "female" or any(k in vname for k in ("泰兰德", "女", "aria", "sarah", "laura", "charlotte", "alice", "matilda", "jessica", "lily")):
                        score += 20
                    elif vgender == "male" or any(k in vname for k in ("巨魔", "古尔丹", "葛孚雷", "葛瑞克", "地精")):
                        score -= 25
                else:
                    if vgender == "male" or any(k in vname for k in ("巨魔", "古尔丹", "葛孚雷", "葛瑞克", "地精", "adam", "george", "callum", "charlie", "daniel", "brian")):
                        score += 15
                    elif vgender == "female" or "泰兰德" in vname:
                        score -= 20

                # Character/Timbre keyword alignment
                if any(k in combined_text for k in ("癫狂", "神经质", "葛瑞克", "歇斯底里", "godrick")) and "葛瑞克" in vname:
                    score += 40
                if any(k in combined_text for k in ("王者", "霸气", "葛孚雷", "荷莱露", "godfrey", "厚重", "战吼")) and "葛孚雷" in vname:
                    score += 40
                if any(k in combined_text for k in ("阴险", "地精", "奸笑", "尖细", "嘴贫", "goblin")) and "地精" in vname:
                    score += 40
                if any(k in combined_text for k in ("巨魔", "巫毒", "troll")) and "巨魔" in vname:
                    score += 40
                if any(k in combined_text for k in ("亡灵", "幽深", "冷幽默", "古尔丹", "沧桑", "沙哑", "undead")) and "古尔丹" in vname:
                    score += 35
                if any(k in combined_text for k in ("鱼人", "murloc")) and "摩戈尔" in vname:
                    score += 45
                if any(k in combined_text for k in ("精灵", "空灵", "优雅", "清冷", "御姐", "泰兰德", "night_elf", "blood_elf")) and "泰兰德" in vname:
                    score += 40
                if any(k in combined_text for k in ("低沉", "厚重", "国王", "战士")) and any(k in vdesc for k in ("deep", "gruff", "raspy", "baritone", "葛孚雷", "古尔丹")):
                    score += 12
                if any(k in combined_text for k in ("少女", "活泼", "俏皮", "甜美")) and any(k in vdesc for k in ("young", "bright", "expressive", "jessica", "alice", "lily")):
                    score += 15
                if score > best_score:
                    best_score = score
                    best = v
            if best:
                vp["voice_id"] = best["voice_id"]
                vp["voice_name"] = (best["name"] or "").split(" - ")[0].strip()
                vp["mode"] = "inferred"
                matched_voice_name = vp["voice_name"]
        except Exception:
            pass

    summary_parts = [p for p in [ideal_cn, accent_cn, f"口癖:{markers}" if markers else ""] if p]
    summary_text = " · ".join(summary_parts) if summary_parts else f"{race}·{pers or gender_str}"
    card["voice_suggestion_cn"] = f"已根据「{summary_text}」自动推测声线：{matched_voice_name or '默认角色声线'}"
    return {
        "card": card,
        "inferred_voice_name": matched_voice_name,
        "inferred_voice_id": vp.get("voice_id"),
        "voice_description": inferred_desc,
        "summary": card["voice_suggestion_cn"],
    }


@app.post("/api/card/generate")
async def api_generate_card(req: CardGenReq):
    try:
        card = roll_trp3_card(req.idea, req.player_tier, ideal_voice=req.ideal_voice)
        await _infer_and_bind_voice_for_card(card, force_reselect=True)
        return {"card": card}
    except Exception as e:
        raise HTTPException(500, f"角色卡生成失败: {e}")


class CardCompleteReq(BaseModel):
    partial: dict[str, Any]
    player_tier: str = "newbie"


@app.post("/api/card/complete")
async def api_complete_card(req: CardCompleteReq):
    try:
        card = complete_partial_card(req.partial, req.player_tier)
        await _infer_and_bind_voice_for_card(card, force_reselect=True)
        return {"card": card}
    except Exception as e:
        raise HTTPException(500, f"角色卡补全失败: {e}")


class VoiceInferReq(BaseModel):
    card: dict[str, Any]
    force_reselect: bool = True


@app.post("/api/voice/infer-from-card")
async def api_infer_voice_from_card(req: VoiceInferReq):
    res = await _infer_and_bind_voice_for_card(req.card, force_reselect=req.force_reselect)
    _hw_context["card"] = res["card"]
    return res


@app.post("/api/voice/upload-sample")
async def upload_voice_sample(
    session_id: str = Form("default"),
    audio: UploadFile = File(...),
):
    raw = await audio.read()
    if len(raw) < 1000:
        raise HTTPException(400, "录音太短，请至少录制 5~15 秒声音")
    _session_ref_audio[session_id] = raw
    out_file = USER_VOICES_DIR / f"{session_id}_sample.webm"
    out_file.write_bytes(raw)
    return {"ok": True, "bytes": len(raw), "session_id": session_id}


class VoiceDesignReq(BaseModel):
    voice_description: str
    use_user_sample: bool = False
    session_id: str = "default"
    prompt_strength: float = 0.55
    preview_text: str | None = None


@app.post("/api/voice/design")
async def api_design_voice(req: VoiceDesignReq):
    if not foundry.has_key():
        raise HTTPException(400, "尚未配置 ElevenLabs API Key，请在右上角设置中填入。")
    ref_bytes = _session_ref_audio.get(req.session_id) if req.use_user_sample else None
    try:
        data = await foundry.design_voice_previews(
            voice_description=req.voice_description,
            reference_audio_bytes=ref_bytes,
            prompt_strength=req.prompt_strength,
            preview_text=req.preview_text,
        )
        return data
    except Exception as e:
        raise HTTPException(500, str(e))


class VoiceSaveReq(BaseModel):
    voice_name: str
    voice_description: str
    generated_voice_id: str


@app.post("/api/voice/save")
async def api_save_voice(req: VoiceSaveReq):
    try:
        return await foundry.save_designed_voice(
            voice_name=req.voice_name,
            voice_description=req.voice_description,
            generated_voice_id=req.generated_voice_id,
        )
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/voice/clone-upload")
async def api_clone_upload(
    voice_name: str = Form(...),
    description: str = Form(""),
    files: list[UploadFile] = File(...),
):
    if not foundry.has_key():
        raise HTTPException(400, "尚未配置 ElevenLabs API Key")
    files_list = []
    for f in files:
        raw = await f.read()
        if len(raw) > 500:
            files_list.append((f.filename or "sample.mp3", raw, f.content_type or "audio/mpeg"))
    if not files_list:
        raise HTTPException(400, "请至少上传一个有效的音频文件（MP3/WAV/OGG/WebM）")
    try:
        return await foundry.clone_voice_ivc(name=voice_name, files_list=files_list, description=description)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/rp/perform")
async def api_rp_perform(
    card_json: str = Form(...),
    player_tier: str = Form("experience"),
    text_input: str = Form(""),
    speed: float = Form(1.15),
    drama: float = Form(0.70),
    acting_style: str = Form("auto"),
    voice_engine: str = Form("minimax_cn"),
    reverb: bool = Form(False),
    audio: UploadFile | None = File(None),
):
    import time as _time
    t0 = _time.perf_counter()
    card = json.loads(card_json)
    audio_bytes = await audio.read() if audio else None
    audio_mime = (audio.content_type or "audio/webm") if audio else "audio/webm"
    if audio_mime == "application/octet-stream":
        audio_mime = "audio/webm"

    race_key = card.get("meta", {}).get("race_key", "other")
    forms = card.get("forms", [])
    active_form = next((f for f in forms if f["form_id"] == card.get("active_form_id")), forms[0] if forms else {})
    lang_mode = active_form.get("language_mode", "human_speech")

    voice_id = (card.get("voice_profile") or {}).get("voice_id")

    # ── 资深 RP 玩家模式：不改词、不改语气，只换音色！ ──
    if player_tier == "veteran" and lang_mode != "non_human_strict":
        t_tts = _time.perf_counter()
        audio_b64 = None
        audio_status = "ok"
        if not foundry.has_key():
            audio_status = "missing_elevenlabs_key"
        else:
            try:
                if not voice_id:
                    voices = await foundry.list_voices()
                    if voices:
                        voice_id = voices[0]["voice_id"]
                if not voice_id:
                    audio_status = "no_voice_selected"
                elif audio_bytes:
                    # 语音输入：直接走 ElevenLabs STS，100% 保留玩家的原词、停顿与演技，只改音色
                    out_audio = await foundry.voice_changer_sts(voice_id, audio_bytes, mime_type=audio_mime, fast_output=True)
                    audio_b64 = base64.b64encode(out_audio).decode("ascii")
                else:
                    # 文本输入：一字不改直接 TTS
                    el_model = "eleven_turbo_v2_5" if voice_engine == "elevenlabs_fast" else "eleven_v3"
                    out_audio = await foundry.synthesize_tts(
                        voice_id=voice_id,
                        text=text_input,
                        audio_tag="",
                        environment_id=active_form.get("audio_effect_env") if reverb else None,
                        model_id=el_model,
                        speed=speed,
                        fast_output=True,
                    )
                    audio_b64 = base64.b64encode(out_audio).decode("ascii")
            except Exception as e:
                audio_status = f"audio_error: {e}"

        tts_ms = int((_time.perf_counter() - t_tts) * 1000)
        return {
            "heard_text": text_input if text_input else "（资深模式 · 原声语音输入）",
            "detected_emotion": "保留原声语气",
            "audio_tag": "",
            "rp_line": text_input if text_input else "（原词原语气直转角色音色）",
            "emote": f"/e 以 {card['meta']['name']} 的声线开口说道（AI 未改词）。",
            "inner_meaning": "",
            "sfx_prompt": None,
            "lore_tip": None,
            "language_mode": lang_mode,
            "active_form_name": active_form.get("name", ""),
            "fast_path": True,
            "veteran_passthrough": True,
            "audio_base64": audio_b64,
            "audio_mime": "audio/mpeg",
            "audio_status": audio_status,
            "latency_ms": {"llm_ms": 0, "tts_ms": tts_ms, "total_ms": int((_time.perf_counter() - t0) * 1000)},
        }

    # ── 体验派模式（或非人/克林贡严格形态）：AI 介入转换台词 + 语气 + /e 动作 ──
    quote_lookup_key = "klingon" if lang_mode == "klingon_speech" else race_key
    matched_quote = quote_matcher.match(text_input, quote_lookup_key) if text_input else None

    t_llm = _time.perf_counter()
    # 0-LLM ultra-fast path: text input directly matched a classic quote!
    if matched_quote and not audio_bytes and lang_mode != "non_human_strict":
        rp_res = {
            "heard_text": text_input,
            "detected_emotion": "classic_quote",
            "acting_direction": f"{card.get('meta', {}).get('race', '')}经典台词，极具气势与代入感地脱口而出",
            "audio_tag": matched_quote.get("default_tag", "[dramatically]"),
            "rp_line": matched_quote["line"],
            "emote": f"/e {card.get('meta', {}).get('name', '角色')} 沉声喝出经典台词。",
            "inner_meaning": matched_quote.get("meaning_cn", ""),
            "sfx_prompt": None,
            "lore_tip": matched_quote.get("original_en") or None,
            "language_mode": lang_mode,
            "active_form_name": active_form.get("name", ""),
            "audio_effect_env": active_form.get("audio_effect_env"),
            "fast_path": True,
        }
        llm_ms = 0
    else:
        try:
            rp_res = await asyncio.to_thread(
                run_rp_transform,
                card=card,
                player_tier=player_tier,
                text_input=text_input or None,
                audio_bytes=audio_bytes,
                audio_mime=audio_mime,
                matched_quote=matched_quote,
                fast_live=(voice_engine == "elevenlabs_fast"),
            )
        except Exception as e:
            raise HTTPException(500, f"RP 台词引擎错误: {e}")
        llm_ms = int((_time.perf_counter() - t_llm) * 1000)

    # Double-check quote match on transcribed audio if text_input was empty
    if not matched_quote and rp_res.get("heard_text"):
        q = quote_matcher.match(rp_res["heard_text"], quote_lookup_key)
        if q and lang_mode != "non_human_strict":
            rp_res["rp_line"] = q["line"]
            rp_res["fast_path"] = True
            if not rp_res.get("audio_tag"):
                rp_res["audio_tag"] = q.get("default_tag", "")

    # Audio generation (clean single-hop by default; zero AI-on-AI degradation unless user picks dual_sts)
    t_tts = _time.perf_counter()
    audio_b64 = None
    audio_mime_out = "audio/mpeg"
    audio_status = "ok"
    is_klingon = rp_res["language_mode"] == "klingon_speech"
    is_creature = rp_res["language_mode"] == "creature_tts"

    if rp_res["language_mode"] == "non_human_strict":
        if not foundry.has_key():
            audio_status = "missing_elevenlabs_key"
        else:
            try:
                sfx_prompt = rp_res.get("sfx_prompt") or active_form.get("sfx_hint") or f"fantasy {race_key} creature vocalization"
                mp3_bytes = await foundry.generate_sfx(sfx_prompt, duration_seconds=2.2)
                audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
            except Exception as e:
                audio_status = f"audio_error: {e}"
    elif voice_engine == "minimax_cn" and not is_klingon and not is_creature and foundry.has_minimax_key():
        try:
            mp3_bytes, mm_info = await foundry.synthesize_minimax_tts(
                text=rp_res["rp_line"],
                card=card,
                voice_id=voice_id,
                acting_style=acting_style,
                detected_emotion=rp_res.get("detected_emotion", ""),
                audio_tag=rp_res.get("audio_tag", ""),
                heard_text=rp_res.get("heard_text", ""),
                speed=speed,
                drama=drama,
                fast_output=True,
            )
            if reverb:
                mp3_bytes = foundry.apply_hall_reverb(mp3_bytes)
            audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
            rp_res["voice_debug"] = mm_info
        except Exception as e:
            audio_status = f"audio_error: {e}"
    elif (voice_engine == "gemini_direct" or is_klingon) and not is_creature:
        # Pure high-fidelity Gemini 3.8 Flash-Lite TTS direct output (best Chinese acting & Klingon phonology, fast!)
        try:
            effective_style = acting_style
            if is_klingon:
                effective_style = "klingon"
            elif acting_style == "auto" and race_key == "godrick":
                effective_style = "hysterical"
            elif acting_style == "auto" and race_key == "godfrey":
                effective_style = "godfrey_king"
            wav_bytes = await asyncio.to_thread(
                foundry.direct_act_gemini_tts,
                text=rp_res["rp_line"],
                acting_style=effective_style,
                gender=card.get("meta", {}).get("gender", "男"),
                emotion_hint=rp_res.get("detected_emotion", ""),
                fast=True,
                persona_direction=rp_res.get("acting_direction", ""),
            )
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            audio_mime_out = "audio/wav"
        except Exception as e:
            audio_status = f"audio_error: {e}"
    else:
        if not foundry.has_key():
            audio_status = "missing_elevenlabs_key"
        else:
            try:
                if not voice_id:
                    voices = await foundry.list_voices()
                    voice_id = _pick_chinese_fallback_voice(voices, card, is_creature=is_creature)
                if voice_id:
                    tts_speed = 1.2 if is_creature else speed
                    el_model = "eleven_multilingual_v2" if is_creature else (
                        "eleven_turbo_v2_5" if voice_engine == "elevenlabs_fast" else "eleven_v3"
                    )

                    async def _render_audio(target_vid: str) -> bytes:
                        if voice_engine == "dual_sts" and not is_creature:
                            effective_style = acting_style
                            if acting_style == "auto" and race_key == "godrick":
                                effective_style = "hysterical"
                            elif acting_style == "auto" and race_key == "godfrey":
                                effective_style = "godfrey_king"
                            try:
                                raw_wav = await asyncio.wait_for(
                                    asyncio.to_thread(
                                        foundry.direct_act_gemini_tts,
                                        text=rp_res["rp_line"],
                                        acting_style=effective_style,
                                        gender=card.get("meta", {}).get("gender", "男"),
                                        emotion_hint=rp_res.get("detected_emotion", ""),
                                        fast=True,
                                        persona_direction=rp_res.get("acting_direction", ""),
                                    ),
                                    timeout=10.0,
                                )
                                out_mp3 = await foundry.voice_changer_sts(
                                    voice_id=target_vid,
                                    audio_bytes=raw_wav,
                                    filename="directed.wav",
                                    mime_type="audio/wav",
                                    fast_output=True,
                                )
                                if reverb or effective_style in ("hysterical", "godfrey_king") or rp_res.get("audio_effect_env") == "hall":
                                    out_mp3 = foundry.apply_hall_reverb(
                                        out_mp3,
                                        intense_roar=(effective_style in ("hysterical", "godfrey_king")),
                                    )
                                return out_mp3
                            except Exception:
                                # Fallback to direct eleven_v3 if Gemini TTS hits rate limit / timeout
                                pass
                        out_mp3 = await foundry.synthesize_tts(
                            voice_id=target_vid,
                            text=rp_res["rp_line"],
                            audio_tag=rp_res.get("audio_tag", ""),
                            environment_id=rp_res.get("audio_effect_env") if reverb else None,
                            model_id=el_model,
                            speed=tts_speed,
                            creature_mode=is_creature,
                            drama=max(0.98, drama) if race_key in ("godrick", "godfrey") else drama,
                            fast_output=True,
                        )
                        if reverb or race_key in ("godrick", "godfrey"):
                            out_mp3 = foundry.apply_hall_reverb(
                                out_mp3,
                                intense_roar=(race_key in ("godrick", "godfrey")),
                            )
                        return out_mp3

                    try:
                        mp3_bytes = await _render_audio(voice_id)
                    except RuntimeError as e:
                        if "voice_not_found" in str(e):
                            latest = next((p for p in _load_presets() if p["card_id"] == card.get("card_id")), None)
                            fallback_vid = (latest or {}).get("voice_profile", {}).get("voice_id")
                            if not fallback_vid:
                                voices = await foundry.list_voices()
                                fallback_vid = voices[0]["voice_id"] if voices else None
                            if not fallback_vid:
                                raise
                            mp3_bytes = await _render_audio(fallback_vid)
                        else:
                            raise
                    audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
                else:
                    audio_status = "no_voice_selected"
            except Exception as e:
                audio_status = f"audio_error: {e}"

    tts_ms = int((_time.perf_counter() - t_tts) * 1000)
    rp_res["audio_base64"] = audio_b64
    rp_res["audio_mime"] = audio_mime_out
    rp_res["audio_status"] = audio_status
    rp_res["latency_ms"] = {"llm_ms": llm_ms, "tts_ms": tts_ms, "total_ms": int((_time.perf_counter() - t0) * 1000)}
    return rp_res


@app.post("/api/rp/live-chunk")
async def api_rp_live_chunk(
    card_json: str = Form(...),
    player_tier: str = Form("experience"),
    speed: float = Form(1.18),
    drama: float = Form(0.70),
    acting_style: str = Form("auto"),
    voice_engine: str = Form("minimax_cn"),
    reverb: bool = Form(False),
    audio: UploadFile = File(...),
):
    """Low-latency simultaneous interpreter endpoint for Mac browser mic VAD-chunked live speech."""
    import time as _time
    t0 = _time.perf_counter()
    card = json.loads(card_json)
    audio_bytes = await audio.read()
    if len(audio_bytes) < 1200:
        return {"skipped": True}
    audio_mime = audio.content_type or "audio/webm"
    if audio_mime == "application/octet-stream":
        audio_mime = "audio/webm"

    race_key = card.get("meta", {}).get("race_key", "other")
    forms = card.get("forms", [])
    active_form = next((f for f in forms if f["form_id"] == card.get("active_form_id")), forms[0] if forms else {})
    lang_mode = active_form.get("language_mode", "human_speech")
    voice_id = (card.get("voice_profile") or {}).get("voice_id")

    # Veteran passthrough in live mode -> direct STS
    if player_tier == "veteran" and lang_mode == "human_speech" and foundry.has_key():
        if not voice_id:
            voices = await foundry.list_voices()
            voice_id = voices[0]["voice_id"] if voices else None
        if voice_id:
            t_tts = _time.perf_counter()
            out_audio = await foundry.voice_changer_sts(
                voice_id, audio_bytes, mime_type=audio_mime, fast_output=True
            )
            tts_ms = int((_time.perf_counter() - t_tts) * 1000)
            return {
                "skipped": False, "live_chunk": True, "veteran_passthrough": True,
                "heard_text": "（Mac 实时同传 · 原声直转）", "detected_emotion": "live",
                "rp_line": "（原词原语气实时变声输出）", "emote": "", "inner_meaning": "",
                "language_mode": lang_mode, "active_form_name": active_form.get("name", ""),
                "audio_base64": base64.b64encode(out_audio).decode("ascii"),
                "audio_mime": "audio/mpeg", "audio_status": "ok",
                "latency_ms": {"llm_ms": 0, "tts_ms": tts_ms, "total_ms": int((_time.perf_counter() - t0) * 1000)},
            }

    t_llm = _time.perf_counter()
    rp_res = await asyncio.to_thread(
        run_rp_transform,
        card=card,
        player_tier=player_tier,
        audio_bytes=audio_bytes,
        audio_mime=audio_mime,
        fast_live=True,
    )
    llm_ms = int((_time.perf_counter() - t_llm) * 1000)
    heard = (rp_res.get("heard_text") or "").strip()
    if not heard or heard in ("...", "。", "嗯", "啊", ""):
        return {"skipped": True}

    # Fast-path quote override
    quote_lookup_key = "klingon" if lang_mode == "klingon_speech" else race_key
    q = quote_matcher.match(heard, quote_lookup_key)
    if q and lang_mode != "non_human_strict":
        rp_res["rp_line"] = q["line"]
        rp_res["fast_path"] = True

    t_tts = _time.perf_counter()
    audio_b64 = None
    audio_mime_out = "audio/mpeg"
    audio_status = "ok"
    is_creature = lang_mode == "creature_tts"
    try:
        if lang_mode == "non_human_strict":
            if foundry.has_key():
                sfx_prompt = rp_res.get("sfx_prompt") or active_form.get("sfx_hint") or f"short {race_key} creature sound"
                mp3_bytes = await foundry.generate_sfx(sfx_prompt, duration_seconds=1.6)
                audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
            else:
                audio_status = "missing_elevenlabs_key"
        elif voice_engine == "minimax_cn" and lang_mode != "klingon_speech" and not is_creature and foundry.has_minimax_key():
            mp3_bytes, mm_info = await foundry.synthesize_minimax_tts(
                text=rp_res["rp_line"],
                card=card,
                voice_id=voice_id,
                acting_style=acting_style,
                detected_emotion=rp_res.get("detected_emotion", ""),
                audio_tag=rp_res.get("audio_tag", ""),
                heard_text=rp_res.get("heard_text", ""),
                speed=speed,
                drama=drama,
                fast_output=True,
            )
            if reverb:
                mp3_bytes = foundry.apply_hall_reverb(mp3_bytes)
            audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
            rp_res["voice_debug"] = mm_info
        elif lang_mode == "klingon_speech" or (voice_engine == "gemini_direct" and not is_creature):
            meta = card.get("meta") or {}
            persona_hint = rp_res.get("acting_direction") or "、".join(meta.get("personality") or [])
            wav_bytes = await asyncio.to_thread(
                foundry.direct_act_gemini_tts,
                text=rp_res["rp_line"],
                acting_style="klingon" if lang_mode == "klingon_speech" else acting_style,
                gender=meta.get("gender", "男"),
                emotion_hint=rp_res.get("detected_emotion", ""),
                persona_direction=f"{meta.get('race', '')}·{meta.get('name', '')}：{persona_hint}",
                fast=True,
            )
            audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
            audio_mime_out = "audio/wav"
        else:
            if not foundry.has_key():
                audio_status = "missing_elevenlabs_key"
            else:
                if not voice_id:
                    voices = await foundry.list_voices()
                    voice_id = _pick_chinese_fallback_voice(voices, card, is_creature=is_creature)
                if voice_id:
                    if voice_engine == "dual_sts" and not is_creature:
                        meta = card.get("meta") or {}
                        persona_hint = rp_res.get("acting_direction") or "、".join(meta.get("personality") or [])
                        effective_style = acting_style
                        if acting_style == "auto" and race_key == "godrick":
                            effective_style = "hysterical"
                        elif acting_style == "auto" and race_key == "godfrey":
                            effective_style = "godfrey_king"
                        raw_wav = await asyncio.to_thread(
                            foundry.direct_act_gemini_tts,
                            text=rp_res["rp_line"],
                            acting_style=effective_style,
                            gender=meta.get("gender", "女"),
                            emotion_hint=rp_res.get("detected_emotion", ""),
                            persona_direction=f"{meta.get('race', '')}·{meta.get('name', '')}：{persona_hint}",
                            fast=True,
                        )
                        mp3_bytes = await foundry.voice_changer_sts(
                            voice_id=voice_id,
                            audio_bytes=raw_wav,
                            filename="directed.wav",
                            mime_type="audio/wav",
                            fast_output=True,
                        )
                        if effective_style in ("hysterical", "godfrey_king") or rp_res.get("audio_effect_env") == "hall":
                            mp3_bytes = foundry.apply_hall_reverb(mp3_bytes)
                    else:
                        el_model = "eleven_multilingual_v2" if is_creature else (
                            "eleven_turbo_v2_5" if voice_engine == "elevenlabs_fast" else "eleven_v3"
                        )
                        mp3_bytes = await foundry.synthesize_tts(
                            voice_id=voice_id,
                            text=rp_res["rp_line"],
                            audio_tag=rp_res.get("audio_tag", ""),
                            environment_id=rp_res.get("audio_effect_env") if reverb else None,
                            model_id=el_model,
                            speed=1.2 if is_creature else speed,
                            creature_mode=is_creature,
                            drama=drama,
                            fast_output=True,
                        )
                    if reverb:
                        mp3_bytes = foundry.apply_hall_reverb(mp3_bytes)
                    audio_b64 = base64.b64encode(mp3_bytes).decode("ascii")
    except Exception as e:
        audio_status = f"audio_error: {e}"

    tts_ms = int((_time.perf_counter() - t_tts) * 1000)
    rp_res["skipped"] = False
    rp_res["live_chunk"] = True
    rp_res["audio_base64"] = audio_b64
    rp_res["audio_mime"] = audio_mime_out
    rp_res["audio_status"] = audio_status
    rp_res["latency_ms"] = {"llm_ms": llm_ms, "tts_ms": tts_ms, "total_ms": int((_time.perf_counter() - t0) * 1000)}
    return rp_res


# ══════════════════════════════════════════════════════════════════════
# Avatar Generation & M5Stack CoreS3 Hardware Bridge Endpoints
# ══════════════════════════════════════════════════════════════════════

class AvatarGenReq(BaseModel):
    card: dict[str, Any]
    style: str = "cartoon_chibi"
    force_refresh: bool = False
    push_to_cores3: bool = True


@app.post("/api/avatar/generate")
async def api_avatar_generate(req: AvatarGenReq):
    try:
        res = await asyncio.to_thread(
            generate_avatar_for_card,
            req.card,
            req.style,
            req.force_refresh,
        )
    except Exception as e:
        raise HTTPException(500, f"角色形象生成失败: {e}")

    _hw_context["card"] = req.card
    _hw_context["avatar_key"] = res["cache_key"]
    _hw_context["style"] = req.style

    pushed = False
    if req.push_to_cores3 and cores3.connected:
        pushed = await _push_avatar_to_cores3(res["cache_key"], req.card)

    return {
        "cache_key": res["cache_key"],
        "cached": res["cached"],
        "style": res["style"],
        "palette_accent": res.get("palette_accent", "#60A5FA"),
        "idle_base64": res["idle_base64"],
        "talk_base64": res["talk_base64"],
        "pushed_to_cores3": pushed,
    }


class HardwareSyncReq(BaseModel):
    card: dict[str, Any]
    player_tier: str = "experience"
    speed: float = 1.05
    drama: float = 0.72
    acting_style: str = "auto"
    voice_engine: str = "minimax_cn"
    director_mode: bool = False
    avatar_key: str | None = None
    style: str = "cartoon_chibi"
    live_enabled: bool | None = None


@app.post("/api/hardware/sync-card")
async def api_hardware_sync_card(req: HardwareSyncReq):
    _hw_context["card"] = req.card
    _hw_context["player_tier"] = req.player_tier
    _hw_context["speed"] = req.speed
    _hw_context["drama"] = req.drama
    _hw_context["acting_style"] = req.acting_style
    _hw_context["voice_engine"] = req.voice_engine
    _hw_context["director_mode"] = req.director_mode
    _hw_context["style"] = req.style
    if req.live_enabled is not None:
        _hw_context["live_enabled"] = bool(req.live_enabled)
    if req.avatar_key:
        _hw_context["avatar_key"] = req.avatar_key

    pushed = False
    if cores3.connected:
        n_lbl, f_lbl = _ascii_label(req.card)
        await asyncio.to_thread(cores3.set_meta, n_lbl, f_lbl, "READY")
        if req.avatar_key and req.avatar_key != cores3._last_pushed_avatar_key:
            pushed = await _push_avatar_to_cores3(req.avatar_key, req.card)
    return {"ok": True, "connected": cores3.connected, "pushed": pushed}


class HardwareStateReq(BaseModel):
    state: str = "idle"  # idle | user_speaking | thinking | avatar_speaking
    mouth_level: int = 0


@app.post("/api/hardware/state")
async def api_hardware_state(req: HardwareStateReq):
    state_map = {
        "idle": STATE_IDLE,
        "user_speaking": STATE_USER_SPEAKING,
        "thinking": STATE_THINKING,
        "avatar_speaking": STATE_AVATAR_SPEAKING,
    }
    code = state_map.get(req.state, STATE_IDLE)
    ok = await asyncio.to_thread(cores3.set_state, code, req.mouth_level)
    return {"ok": ok, "connected": cores3.connected}


class HardwareVadReq(BaseModel):
    mode: int = 0  # 0=strict anti-noise, 1=balanced, 2=sensitive


@app.post("/api/hardware/vad")
async def api_hardware_vad(req: HardwareVadReq):
    ok = await asyncio.to_thread(cores3.set_vad_mode, req.mode)
    return {"ok": ok, "mode": req.mode, "connected": cores3.connected}


class HardwareLiveReq(BaseModel):
    enabled: bool = False


@app.post("/api/hardware/live")
async def api_hardware_live(req: HardwareLiveReq):
    _hw_context["live_enabled"] = bool(req.enabled)
    if not req.enabled and cores3.connected:
        await asyncio.to_thread(cores3.set_state, STATE_IDLE, 0)
    return {"ok": True, "live_enabled": _hw_context["live_enabled"], "connected": cores3.connected}


@app.post("/api/hardware/ptt/start")
async def api_hardware_ptt_start():
    if not cores3.connected:
        raise HTTPException(400, "CoreS3 未连接")
    ok = await asyncio.to_thread(cores3.start_ptt)
    return {"ok": ok, "connected": cores3.connected}


@app.post("/api/hardware/ptt/stop")
async def api_hardware_ptt_stop():
    if not cores3.connected:
        raise HTTPException(400, "CoreS3 未连接")
    wav_bytes = await asyncio.to_thread(cores3.stop_ptt)
    if not wav_bytes:
        return {"ok": False, "empty": True, "message": "未收到 CoreS3 声音（请靠近板子麦克风说话）"}
    asyncio.create_task(_on_cores3_utterance(wav_bytes, force=True))
    return {"ok": True, "empty": False, "wav_bytes": len(wav_bytes)}


@app.get("/api/hardware/status")
async def api_hardware_status():
    return cores3.status_dict()


@app.websocket("/ws/hardware")
async def ws_hardware(ws: WebSocket):
    await ws.accept()
    _ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "cores3_status", **cores3.status_dict()}, ensure_ascii=False))
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
                if msg.get("type") == "set_state":
                    state_map = {
                        "idle": STATE_IDLE,
                        "user_speaking": STATE_USER_SPEAKING,
                        "thinking": STATE_THINKING,
                        "avatar_speaking": STATE_AVATAR_SPEAKING,
                    }
                    code = state_map.get(msg.get("state", "idle"), STATE_IDLE)
                    lvl = int(msg.get("mouth_level", 0))
                    await asyncio.to_thread(cores3.set_state, code, lvl)
            except Exception:
                pass
    except WebSocketDisconnect:
        _ws_clients.discard(ws)
    except Exception:
        _ws_clients.discard(ws)
