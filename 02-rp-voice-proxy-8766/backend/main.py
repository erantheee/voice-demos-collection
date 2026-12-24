from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import platform
import time
from typing import Any

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from backend.core.cores3_bridge import (
    STATE_AVATAR_SPEAKING,
    STATE_IDLE,
    STATE_THINKING,
    CoreS3Bridge,
)
from backend.core.lore_manager import LoreManager
from backend.core.pixel_avatar import (
    CORES3_H,
    CORES3_W,
    cached_jpeg_path,
    card_avatar_key,
    generate_q_pixel_avatar,
    load_cached_rgb565,
)
from backend.core.quote_matcher import QuoteMatcher
from backend.core.rp_engine import (
    _to_wav_16k,
    compute_wav_intensity,
    infer_semantic_emotion,
    map_state_to_acting,
    parse_character_sheet,
    parse_character_sheet_file,
    rewrite_in_character,
    roll_character_card,
    transcribe_audio_only,
)
from backend.core.session_memory import (
    apply_manual_event,
    get_memory_acting_overlay,
    get_session_snapshot,
    record_turn_fast,
    reset_session,
    update_session_memory_bg,
)
from backend.core.vad_gate import analyze_human_speech
from backend.core.voice_engine import VoiceEngine, has_ffmpeg

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
DATA_DIR = ROOT_DIR / "backend" / "data"
PRESETS_PATH = DATA_DIR / "presets.json"
PROFILES_PATH = DATA_DIR / "profiles.json"
USER_CARDS_PATH = DATA_DIR / "user_cards.json"
TELEMETRY_PATH = DATA_DIR / "telemetry.jsonl"
FRONTEND_PATH = ROOT_DIR / "frontend" / "index.html"

load_dotenv(ENV_PATH)

EXPOSE_HARDWARE_UI = os.getenv("EXPOSE_HARDWARE_UI", "true").lower() == "true"

app = FastAPI(title="RP Voice Proxy", version="0.1.0-preview")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-RP-Provider", "X-RP-Voice", "X-RP-Cache-Hit", "X-RP-TTFA-Ms"],
)

voice_engine = VoiceEngine()
quote_matcher = QuoteMatcher()
lore_manager = LoreManager()
cores3 = CoreS3Bridge()
_HW_CLIENTS: list[WebSocket] = []


async def _broadcast_hw(payload: dict[str, Any], single_active_only: bool = False) -> None:
    dead: list[WebSocket] = []
    targets = list(reversed(_HW_CLIENTS)) if single_active_only else list(_HW_CLIENTS)
    for ws in targets:
        try:
            await ws.send_json(payload)
            if single_active_only:
                break
        except Exception:
            dead.append(ws)
    for ws in dead:
        while ws in _HW_CLIENTS:
            _HW_CLIENTS.remove(ws)


async def _on_cores3_event(evt: dict[str, Any]) -> None:
    await _broadcast_hw(evt)


async def _on_cores3_utterance(wav_bytes: bytes, force: bool = False) -> None:
    """Forward CoreS3 recorded WAV utterance ONLY to the latest active web tab (prevents multi-tab double billing & echo)."""
    if not wav_bytes or len(wav_bytes) < 1000:
        return
    await _broadcast_hw(
        {
            "type": "cores3_utterance",
            "force": force,
            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        },
        single_active_only=True,
    )


@app.on_event("startup")
async def _startup_hardware() -> None:
    cores3.on_event = _on_cores3_event
    cores3.on_utterance = _on_cores3_utterance
    cores3.start(asyncio.get_running_loop())


@app.on_event("shutdown")
async def _shutdown_hardware() -> None:
    cores3.stop()


@app.websocket("/ws/hardware")
async def ws_hardware(ws: WebSocket) -> None:
    await ws.accept()
    _HW_CLIENTS.append(ws)
    try:
        await ws.send_json({
            "type": "cores3_status",
            "connected": cores3.connected,
            "port": cores3._port or "",
            "fw": cores3.fw_info,
        })
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        while ws in _HW_CLIENTS:
            _HW_CLIENTS.remove(ws)


class HwSyncReq(BaseModel):
    name: str = ""
    form: str = ""
    status: str = "READY"
    avatar_key: str = ""


@app.post("/api/hardware/sync")
async def hw_sync(req: HwSyncReq) -> dict[str, Any]:
    pushed = False
    if cores3.connected:
        await asyncio.to_thread(cores3.set_meta, req.name[:24], req.form[:24], req.status[:16])
        if req.avatar_key and req.avatar_key != cores3._last_pushed_avatar_key:
            pair = load_cached_rgb565(req.avatar_key)
            if pair:
                pushed = await asyncio.to_thread(
                    cores3.push_avatar_rgb565, req.avatar_key, pair[0], pair[1], CORES3_W, CORES3_H
                )
    return {"ok": True, "connected": cores3.connected, "port": cores3._port or "", "pushed_avatar": pushed}


@app.post("/api/hardware/vad/{mode}")
async def hw_set_vad(mode: int) -> dict[str, Any]:
    ok = cores3.set_vad_mode(mode)
    return {"ok": ok, "vad_mode": cores3.telemetry.get("vad_mode", 0), "connected": cores3.connected}


@app.post("/api/hardware/ptt/start")
async def hw_ptt_start() -> dict[str, Any]:
    ok = cores3.start_ptt()
    return {"ok": ok, "connected": cores3.connected}


@app.post("/api/hardware/ptt/stop")
async def hw_ptt_stop() -> dict[str, Any]:
    wav = await asyncio.to_thread(cores3.stop_ptt)
    if wav:
        await _on_cores3_utterance(wav, force=True)
    return {"ok": True, "bytes": len(wav or b"")}


class AvatarGenReq(BaseModel):
    card: dict[str, Any]
    force: bool = False
    push_to_cores3: bool = True


@app.post("/api/avatar/generate")
async def api_avatar_generate(req: AvatarGenReq) -> dict[str, Any]:
    try:
        res = await asyncio.to_thread(generate_q_pixel_avatar, req.card, req.force)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    pushed = False
    if req.push_to_cores3 and cores3.connected:
        pair = load_cached_rgb565(res["cache_key"])
        if pair:
            m = req.card.get("meta") or {}
            await asyncio.to_thread(cores3.set_meta, (m.get("name") or "RP")[:20], "PIXEL", "READY")
            pushed = await asyncio.to_thread(
                cores3.push_avatar_rgb565, res["cache_key"], pair[0], pair[1], CORES3_W, CORES3_H
            )
    return {"ok": True, **res, "pushed_to_cores3": pushed}


@app.get("/api/avatar/{cache_key}/{frame}")
async def api_avatar_image(cache_key: str, frame: str) -> FileResponse:
    p = cached_jpeg_path(cache_key, frame)
    if not p:
        raise HTTPException(status_code=404, detail="Avatar not found")
    return FileResponse(p, media_type="image/jpeg")


class HwStateReq(BaseModel):
    state: str = "idle"  # idle | thinking | speaking


@app.post("/api/hardware/state")
async def hw_state(req: HwStateReq) -> dict[str, Any]:
    if cores3.connected:
        smap = {"idle": STATE_IDLE, "thinking": STATE_THINKING, "speaking": STATE_AVATAR_SPEAKING}
        await asyncio.to_thread(cores3.set_state, smap.get(req.state, STATE_IDLE), 0)
    return {"ok": True, "connected": cores3.connected}

# In-memory session usage tracker for unit-economics measurement
_SESSION_USAGE: dict[str, Any] = {
    "started_at": int(time.time()),
    "asr_calls": 0,
    "asr_audio_kb": 0.0,
    "llm_calls": 0,
    "llm_bypassed": 0,
    "guard_fallbacks": 0,
    "tts_calls": 0,
    "tts_chars": 0,
    "cache_hits": 0,
    "sts_calls": 0,
}


def _usage_snapshot() -> dict[str, Any]:
    u = _SESSION_USAGE
    # Rough public-tier unit cost estimates (USD):
    # LLM light call ~$0.00025, ASR clip ~$0.0004, TTS ~$0.00004/char (MiniMax/Gemini blended), STS ~$0.006/clip
    est_usd = (
        u["llm_calls"] * 0.00025
        + u["asr_calls"] * 0.0004
        + u["tts_chars"] * 0.00004
        + u["sts_calls"] * 0.006
    )
    return {**u, "est_usd": round(est_usd, 4)}


@app.get("/api/usage")
async def get_usage() -> dict[str, Any]:
    return _usage_snapshot()


@app.post("/api/usage/reset")
async def reset_usage() -> dict[str, Any]:
    _SESSION_USAGE.update({
        "started_at": int(time.time()),
        "asr_calls": 0,
        "asr_audio_kb": 0.0,
        "llm_calls": 0,
        "llm_bypassed": 0,
        "guard_fallbacks": 0,
        "tts_calls": 0,
        "tts_chars": 0,
        "cache_hits": 0,
        "sts_calls": 0,
    })
    return _usage_snapshot()


def _load_presets() -> list[dict[str, Any]]:
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8")) if PRESETS_PATH.exists() else []


def _load_user_cards() -> list[dict[str, Any]]:
    if not USER_CARDS_PATH.exists():
        return []
    try:
        return json.loads(USER_CARDS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_user_cards(cards: list[dict[str, Any]]) -> None:
    USER_CARDS_PATH.write_text(json.dumps(cards, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        FRONTEND_PATH,
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


def _log_telemetry(event_type: str, payload: dict[str, Any]) -> None:
    """Append structured, privacy-safe validation telemetry to telemetry.jsonl (no raw audio/PII)."""
    try:
        TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": int(time.time()), "event": event_type, **payload}
        with TELEMETRY_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


class TelemetryReq(BaseModel):
    event: str
    payload: dict[str, Any] = {}


@app.post("/api/telemetry/event")
async def post_telemetry(req: TelemetryReq) -> dict[str, Any]:
    _log_telemetry(req.event, req.payload)
    return {"ok": True}


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    avail = voice_engine.available_providers()
    any_llm = avail["gemini"] or avail["deepseek"]
    any_tts = avail["minimax"] or avail["gemini"] or avail["elevenlabs"]
    return {
        "version": "0.1.0-preview",
        "platform": platform.system().lower(),
        "ffmpeg": has_ffmpeg(),
        "providers": avail,
        "ready": any_llm and any_tts,
        "single_key_ready": avail["gemini"],
        "expose_hardware_ui": EXPOSE_HARDWARE_UI,
    }


class KeysReq(BaseModel):
    gemini_api_key: str | None = None
    minimax_api_key: str | None = None
    deepseek_api_key: str | None = None
    elevenlabs_api_key: str | None = None


@app.post("/api/config/keys")
async def save_keys(req: KeysReq) -> dict[str, Any]:
    if not ENV_PATH.exists():
        ENV_PATH.write_text("", encoding="utf-8")
    mapping = {
        "GEMINI_API_KEY": req.gemini_api_key,
        "MINIMAX_API_KEY": req.minimax_api_key,
        "DEEPSEEK_API_KEY": req.deepseek_api_key,
        "ELEVENLABS_API_KEY": req.elevenlabs_api_key,
    }
    for env_name, val in mapping.items():
        if val is None:
            continue
        clean = val.strip()
        if clean:
            os.environ[env_name] = clean
            set_key(str(ENV_PATH), env_name, clean)
        else:
            os.environ.pop(env_name, None)
            set_key(str(ENV_PATH), env_name, "")
    return await api_status()


@app.get("/api/presets")
async def get_presets() -> dict[str, Any]:
    return {"presets": _load_presets(), "user_cards": _load_user_cards()}


@app.get("/api/profiles")
async def get_profiles() -> dict[str, Any]:
    profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8")) if PROFILES_PATH.exists() else []
    return {"profiles": profiles}


@app.post("/api/cards/save")
async def save_card(card: dict[str, Any]) -> dict[str, Any]:
    cid = card.get("card_id") or f"custom_{int(time.time())}"
    card["card_id"] = cid
    cards = [c for c in _load_user_cards() if c.get("card_id") != cid]
    cards.insert(0, card)
    _save_user_cards(cards)
    return {"ok": True, "card": card, "user_cards": cards}


@app.delete("/api/cards/{card_id}")
async def delete_card(card_id: str) -> dict[str, Any]:
    cards = [c for c in _load_user_cards() if c.get("card_id") != card_id]
    _save_user_cards(cards)
    return {"ok": True, "user_cards": cards}


class RollReq(BaseModel):
    idea: str = ""
    ideal_voice: str = ""
    ui_lang: str = "zh"


@app.post("/api/cards/roll")
async def roll_card(req: RollReq) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        card = await asyncio.to_thread(roll_character_card, req.idea, req.ideal_voice, req.ui_lang)
        _log_telemetry("card_created", {"source": "roll", "parse_ms": int((time.perf_counter() - t0) * 1000)})
        return {"ok": True, "card": card}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class ParseSheetReq(BaseModel):
    raw_text: str
    ui_lang: str = "zh"


@app.post("/api/cards/parse_sheet")
async def parse_sheet(req: ParseSheetReq) -> dict[str, Any]:
    if not req.raw_text.strip():
        raise HTTPException(status_code=400, detail="Empty character sheet text")
    t0 = time.perf_counter()
    try:
        card = await asyncio.to_thread(parse_character_sheet, req.raw_text, req.ui_lang)
        _log_telemetry("card_created", {"source": "bio_text", "parse_ms": int((time.perf_counter() - t0) * 1000)})
        return {"ok": True, "card": card}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cards/parse_sheet_file")
async def parse_sheet_file(
    file: UploadFile = File(...),
    ui_lang: str = Form("zh"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty uploaded file")
    t0 = time.perf_counter()
    try:
        card = await asyncio.to_thread(
            parse_character_sheet_file,
            raw_bytes,
            file.filename or "sheet.txt",
            file.content_type or "",
            ui_lang,
        )
        _log_telemetry("card_created", {
            "source": "sheet_file",
            "ext": os.path.splitext((file.filename or "").lower())[1],
            "parse_ms": int((time.perf_counter() - t0) * 1000),
        })
        return {"ok": True, "card": card}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/lore")
async def list_lore() -> dict[str, Any]:
    return {"packs": lore_manager.list_packs()}


@app.post("/api/lore/upload")
async def upload_lore(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    text = raw.decode("utf-8", errors="ignore").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty lore file")
    pack = lore_manager.save_user_pack(file.filename or "custom_lore.md", text)
    return {"ok": True, "pack": pack, "packs": lore_manager.list_packs()}


@app.delete("/api/lore/{lore_id:path}")
async def delete_lore(lore_id: str) -> dict[str, Any]:
    ok = lore_manager.delete_user_pack(lore_id)
    return {"ok": ok, "packs": lore_manager.list_packs()}


@app.get("/api/voices")
async def list_voices() -> dict[str, Any]:
    return {"voices": await voice_engine.list_voices_with_custom(), "providers": voice_engine.available_providers()}


_USER_VOICE_SAMPLES: dict[str, bytes] = {}
_SAMPLE_CACHE_DIR = DATA_DIR / "voice_samples"
_SAMPLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


class VoiceDesignReq(BaseModel):
    voice_description: str
    sample_text: str = ""
    gender: str = "female"
    use_user_sample: bool = False
    prompt_strength: float = 0.55
    pitch_semitones: float = 0.0
    session_id: str = "default"


class VoiceSaveDesignedReq(BaseModel):
    voice_name: str
    voice_description: str = ""
    generated_voice_id: str
    gender: str = "female"


@app.post("/api/voices/upload_sample")
async def upload_voice_sample(
    session_id: str = Form("default"),
    audio: UploadFile = File(...),
) -> dict[str, Any]:
    raw = await audio.read()
    if len(raw) < 1000:
        raise HTTPException(status_code=400, detail="音频太短，请至少录制或上传 5 秒以上清晰人声")
    _USER_VOICE_SAMPLES[session_id] = raw
    try:
        (_SAMPLE_CACHE_DIR / f"{session_id}.bin").write_bytes(raw)
    except Exception:
        pass
    return {"ok": True, "bytes": len(raw), "session_id": session_id}


@app.post("/api/voices/design")
async def design_voice(req: VoiceDesignReq) -> dict[str, Any]:
    if not req.voice_description.strip():
        raise HTTPException(status_code=400, detail="请先填写音色描述")
    ref_bytes = None
    if req.use_user_sample:
        ref_bytes = _USER_VOICE_SAMPLES.get(req.session_id)
        if not ref_bytes:
            disk_p = _SAMPLE_CACHE_DIR / f"{req.session_id}.bin"
            if disk_p.exists():
                ref_bytes = disk_p.read_bytes()
                _USER_VOICE_SAMPLES[req.session_id] = ref_bytes
    if req.use_user_sample and not ref_bytes:
        raise HTTPException(status_code=400, detail="请先录制或上传你的声音样本，再使用本人声纹变形")
    try:
        previews = await voice_engine.design_voice_previews(
            req.voice_description,
            req.sample_text,
            gender=req.gender,
            reference_audio_bytes=ref_bytes,
            prompt_strength=req.prompt_strength,
            pitch_semitones=req.pitch_semitones,
        )
        return {"ok": True, "previews": previews}
    except Exception as exc:
        msg = str(exc).strip() or f"生成声音样本超时或网络波动 ({type(exc).__name__})，请再试一次"
        raise HTTPException(status_code=400, detail=msg)


@app.post("/api/voices/save_designed")
async def save_designed_voice(req: VoiceSaveDesignedReq) -> dict[str, Any]:
    try:
        res = await voice_engine.create_voice_from_preview(
            req.voice_name, req.voice_description, req.generated_voice_id, gender=req.gender
        )
        return {"ok": True, "voice_id": res.get("voice_id", ""), "voice": res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/voices/clone_upload")
async def clone_upload_voice(
    voice_name: str = Form(...),
    description: str = Form(""),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    raw = await file.read()
    if len(raw) < 1000:
        raise HTTPException(status_code=400, detail="请上传有效的音频文件（MP3/WAV/M4A/WebM）")
    try:
        res = await voice_engine.clone_voice_ivc(
            name=voice_name,
            filename=file.filename or "sample.mp3",
            audio_bytes=raw,
            mime_type=file.content_type or "audio/mpeg",
            description=description,
        )
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _compute_sts_params(state_level: int, state_tag: str, emotion_intensity: float) -> tuple[float, float]:
    """Map (state_level, state_tag, vocal emotion_intensity) -> (stability, style) for ElevenLabs STS."""
    amp = max(0.0, min(1.0, float(emotion_intensity or 0.0)))
    lvl_factor = max(0.0, min(1.0, int(state_level) / 100.0))
    tag = (state_tag or "none").lower()
    boost = 0.25 if tag == "burst" else (0.15 if tag in ("whisper", "weak") else 0.0)
    combined = max(0.0, min(1.0, 0.55 * amp + 0.35 * lvl_factor + boost))
    stability = max(0.18, 0.58 - 0.36 * combined)
    style = min(0.95, 0.20 + 0.72 * combined)
    return stability, style


@app.post("/api/rp/sts_stream")
async def rp_sts_stream(
    card_json: str = Form(...),
    state_regime: str = Form("coc_horror"),
    state_level: int = Form(0),
    state_tag: str = Form("none"),
    emotion_intensity: float = Form(0.0),
    voice_id: str = Form(""),
    audio: UploadFile = File(...),
):
    """True streaming Speech-to-Speech endpoint with acoustic emotion amplification."""
    t0 = time.perf_counter()
    try:
        card = json.loads(card_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid card_json: {exc}")

    audio_bytes = await audio.read()
    audio_mime = audio.content_type or "audio/webm"
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    # Neural VAD human-speech gate: block keyboard/fan/desk noise before hitting STS
    wav_check = await asyncio.to_thread(_to_wav_16k, audio_bytes, audio_mime, 0)
    has_speech, vad_prob, _ = await asyncio.to_thread(analyze_human_speech, wav_check)
    if not has_speech:
        return StreamingResponse(
            iter([b""]),
            status_code=204,
            headers={"X-RP-VAD-Rejected": "true", "X-RP-VAD-Prob": str(vad_prob)},
        )

    vp = card.get("voice_profile") or {}
    req_vid = (voice_id or "").strip()
    el_vid = req_vid if (req_vid and not req_vid.startswith(("mm:", "gem:"))) else vp.get("elevenlabs_voice_id", "")
    stability, style = _compute_sts_params(state_level, state_tag, emotion_intensity)

    _SESSION_USAGE["llm_bypassed"] += 1
    _SESSION_USAGE["sts_calls"] += 1

    gen = voice_engine.stream_voice_mask_sts(
        voice_id=el_vid,
        audio_bytes=audio_bytes,
        mime_type=audio_mime,
        stability=stability,
        style=style,
    )
    try:
        first_chunk = await gen.__anext__()
    except StopAsyncIteration:
        raise HTTPException(status_code=500, detail="ElevenLabs STS returned empty stream")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ttfa = int((time.perf_counter() - t0) * 1000)
    _log_telemetry("utterance", {
        "mode": "verbatim_stream",
        "provider": "elevenlabs_sts",
        "state_regime": state_regime,
        "state_level": state_level,
        "state_tag": state_tag,
        "emotion_intensity": round(float(emotion_intensity or 0.0), 3),
        "sts_stability": round(stability, 2),
        "sts_style": round(style, 2),
        "ttfa_ms": ttfa,
        "audio_kb": round(len(audio_bytes) / 1024.0, 1),
        "guard_fallback": False,
    })

    async def _streamer():
        yield first_chunk
        async for chunk in gen:
            yield chunk

    return StreamingResponse(
        _streamer(),
        media_type="audio/mpeg",
        headers={
            "X-RP-Provider": "elevenlabs_sts_stream",
            "X-RP-Voice": el_vid or "default",
            "X-RP-Cache-Hit": "false",
            "X-RP-TTFA-Ms": str(ttfa),
        },
    )


class SessionEventReq(BaseModel):
    session_id: str = "default"
    hp_delta: int = 0
    san_delta: int = 0
    add_condition: str = ""
    remove_condition: str = ""
    kp_note: str = ""
    card: dict[str, Any] | None = None


class SessionResetReq(BaseModel):
    session_id: str = "default"
    card: dict[str, Any] | None = None


@app.get("/api/session/memory")
async def api_session_memory(session_id: str = "default") -> dict[str, Any]:
    return {"ok": True, "memory": get_session_snapshot(session_id)}


@app.post("/api/session/event")
async def api_session_event(req: SessionEventReq) -> dict[str, Any]:
    snap = apply_manual_event(
        session_id=req.session_id,
        hp_delta=req.hp_delta,
        san_delta=req.san_delta,
        add_condition=req.add_condition,
        remove_condition=req.remove_condition,
        kp_note=req.kp_note,
        card=req.card,
    )
    if req.kp_note.strip():
        asyncio.create_task(asyncio.to_thread(update_session_memory_bg, req.session_id, req.kp_note.strip(), req.card))
    if cores3.connected:
        status_txt = f"HP{snap['hp']['current']} SAN{snap['san']['current']}"
        asyncio.create_task(asyncio.to_thread(cores3.set_meta, (req.card or {}).get("meta", {}).get("name", "PC")[:20], snap["baseline_emotion"][:12], status_txt[:16]))
    return {"ok": True, "memory": snap}


@app.post("/api/session/reset")
async def api_session_reset(req: SessionResetReq) -> dict[str, Any]:
    snap = reset_session(req.session_id, req.card)
    if cores3.connected:
        asyncio.create_task(asyncio.to_thread(cores3.set_meta, (req.card or {}).get("meta", {}).get("name", "PC")[:20], "FRESH", "READY"))
    return {"ok": True, "memory": snap}


@app.post("/api/rp/rewrite")
async def rp_rewrite(
    card_json: str = Form(...),
    mode: str = Form("verbatim"),  # "verbatim" | "acted_verbatim" | "dialect"
    text_input: str = Form(""),
    lore_id: str = Form("builtin:common_fantasy"),
    fast_live: bool = Form(False),
    state_regime: str = Form("coc_horror"),
    state_level: int = Form(0),
    state_tag: str = Form("none"),
    emotion_intensity: float = Form(0.0),
    scenario_context: str = Form(""),
    conversation_history: str = Form(""),
    session_id: str = Form("default"),
    ooc_passthrough: bool = Form(False),
    denoise_level: int = Form(35),
    audio: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Step 1: Transcribe + rewrite plain speech into in-character line (fast JSON)."""
    t0 = time.perf_counter()
    try:
        card = json.loads(card_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid card_json: {exc}")

    audio_bytes = await audio.read() if audio else None
    audio_mime = (audio.content_type if audio and audio.content_type else "audio/webm")

    # Verbatim Voice Mask Mode (no LLM rewrite)
    if mode == "verbatim":
        _SESSION_USAGE["llm_bypassed"] += 1
        if audio_bytes:
            vp = card.get("voice_profile") or {}
            el_vid = vp.get("elevenlabs_voice_id", "")
            try:
                sts_mp3 = await voice_engine.voice_mask_sts(el_vid, audio_bytes, audio_mime)
                _SESSION_USAGE["sts_calls"] += 1
                return {
                    "ok": True,
                    "mode": "verbatim",
                    "heard_text": "(Verbatim Voice Mask)",
                    "rp_line": "(Direct Speech-to-Speech)",
                    "emote": "",
                    "inner_meaning": "",
                    "detected_emotion": "live",
                    "acting_direction": "Verbatim STS",
                    "audio_tag": "",
                    "language_mode": "human_speech",
                    "fast_path": True,
                    "llm_bypassed": True,
                    "rewrite_ms": int((time.perf_counter() - t0) * 1000),
                    "direct_audio_b64": base64.b64encode(sts_mp3).decode("ascii"),
                    "direct_provider": "elevenlabs_sts",
                }
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        return {
            "ok": True,
            "mode": "verbatim",
            "heard_text": text_input,
            "rp_line": text_input,
            "emote": "",
            "inner_meaning": "",
            "detected_emotion": "calm",
            "acting_direction": "Verbatim text",
            "audio_tag": "",
            "language_mode": "human_speech",
            "fast_path": True,
            "llm_bypassed": True,
            "rewrite_ms": int((time.perf_counter() - t0) * 1000),
        }

    forms = card.get("forms") or []
    active_form = next((f for f in forms if f.get("form_id") == card.get("active_form_id")), forms[0] if forms else {})
    lang_mode = active_form.get("language_mode", "human_speech")

    # Acted Verbatim Mode (BYPASS LLM rewrite -> Qwen3-ASR + voice emotion + rule mapping!)
    if mode == "acted_verbatim" and lang_mode == "human_speech":
        _SESSION_USAGE["llm_bypassed"] += 1
        heard = text_input.strip()
        asr_emotion = "neutral"
        wav_for_asr = audio_bytes
        if audio_bytes:
            try:
                wav_for_asr = await asyncio.to_thread(_to_wav_16k, audio_bytes, audio_mime, denoise_level)
                has_speech, vad_prob, _ = await asyncio.to_thread(analyze_human_speech, wav_for_asr)
                if not has_speech:
                    return {
                        "ok": True,
                        "mode": "acted_verbatim",
                        "heard_text": "",
                        "rp_line": "",
                        "emote": "",
                        "inner_meaning": "",
                        "detected_emotion": "calm",
                        "acting_direction": f"非人声杂音已拦截 (VAD {vad_prob:.2f})",
                        "audio_tag": "",
                        "speed_mult": 1.0,
                        "language_mode": "human_speech",
                        "active_form_name": active_form.get("name", "Default"),
                        "fast_path": True,
                        "llm_bypassed": True,
                        "guard_fallback": False,
                        "guard_reason": "vad_non_speech",
                        "rewrite_ms": int((time.perf_counter() - t0) * 1000),
                    }
                _SESSION_USAGE["asr_calls"] += 1
                _SESSION_USAGE["asr_audio_kb"] = round(_SESSION_USAGE["asr_audio_kb"] + len(audio_bytes) / 1024.0, 1)
                heard, asr_emotion = await asyncio.to_thread(transcribe_audio_only, wav_for_asr, "audio/wav")
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"ASR failed: {exc}")
        eff_intensity = max(
            float(emotion_intensity or 0.0),
            compute_wav_intensity(wav_for_asr) if wav_for_asr else 0.0,
        )
        # 0ms in-memory session state tracking (never written to disk)
        if heard:
            _, vitals_applied = record_turn_fast(session_id, "pc", heard, card=card)
            asyncio.create_task(
                asyncio.to_thread(update_session_memory_bg, session_id, heard, card, not vitals_applied)
            )

        if ooc_passthrough:
            final_emo = "calm"
            acting_dir = "OOC 场外透传（平直清晰，不影响剧情状态）"
            final_tag = ""
            final_speed = 1.0
        else:
            mem = get_memory_acting_overlay(session_id, card=card)
            contextual_emo = infer_semantic_emotion(heard, asr_emotion=asr_emotion, intensity=eff_intensity)
            eff_emo_in = contextual_emo if contextual_emo != "calm" else mem["emotion_hint"]
            eff_level = max(int(state_level), int(mem["level_floor"]))
            mapped = map_state_to_acting(
                state_regime,
                eff_level,
                state_tag,
                asr_emotion=eff_emo_in,
                intensity=eff_intensity,
            )
            final_emo = mapped["detected_emotion"]
            acting_dir = mapped["acting_direction"]
            final_tag = mapped["audio_tag"] or mem["extra_tag"]
            final_speed = round(max(0.82, min(1.25, float(mapped["speed_mult"]) + float(mem["speed_delta"]))), 2)

        mem_snap = get_session_snapshot(session_id, card)
        rewrite_ms = int((time.perf_counter() - t0) * 1000)
        _log_telemetry("utterance", {
            "mode": "acted_verbatim",
            "state_regime": state_regime,
            "state_level": state_level,
            "state_tag": state_tag,
            "asr_emotion": asr_emotion,
            "detected_emotion": final_emo,
            "emotion_intensity": round(eff_intensity, 3),
            "ooc_passthrough": bool(ooc_passthrough),
            "rewrite_ms": rewrite_ms,
            "audio_kb": round(len(audio_bytes) / 1024.0, 1) if audio_bytes else 0.0,
            "guard_fallback": False,
        })
        return {
            "ok": True,
            "mode": "acted_verbatim",
            "heard_text": heard,
            "rp_line": heard,
            "emote": "",
            "inner_meaning": "",
            "detected_emotion": final_emo,
            "acting_direction": acting_dir,
            "audio_tag": final_tag,
            "speed_mult": final_speed,
            "language_mode": "human_speech",
            "active_form_name": active_form.get("name", "Default"),
            "fast_path": True,
            "llm_bypassed": True,
            "guard_fallback": False,
            "guard_reason": "",
            "rewrite_ms": rewrite_ms,
            "session_memory": mem_snap,
        }

    # Fast-path classic quote check (text input)
    if text_input and not audio_bytes and lang_mode in ("human_speech", "creature_tongue"):
        hit = quote_matcher.match(text_input, card.get("card_id", ""))
        if hit:
            _SESSION_USAGE["llm_bypassed"] += 1
            hit["heard_text"] = text_input
            hit["language_mode"] = lang_mode
            hit["active_form_name"] = active_form.get("name", "Default")
            hit["llm_bypassed"] = True
            hit["rewrite_ms"] = int((time.perf_counter() - t0) * 1000)
            hit["ok"] = True
            return hit

    lore_text = lore_manager.get_content(lore_id) if (card.get("meta") or {}).get("genre", "fantasy") == "fantasy" else ""
    _SESSION_USAGE["llm_calls"] += 1
    if audio_bytes:
        _SESSION_USAGE["asr_calls"] += 1
        _SESSION_USAGE["asr_audio_kb"] = round(_SESSION_USAGE["asr_audio_kb"] + len(audio_bytes) / 1024.0, 1)
    try:
        res = await asyncio.to_thread(
            rewrite_in_character,
            card,
            text_input or None,
            audio_bytes,
            audio_mime,
            lore_text,
            fast_live,
            False,
            state_regime,
            state_level,
            state_tag,
            scenario_context,
            conversation_history,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if res.get("guard_fallback"):
        _SESSION_USAGE["guard_fallbacks"] += 1

    # Also check quote fast-path on transcribed text so audio can hit local cache!
    if audio_bytes and mode != "acted_verbatim" and lang_mode in ("human_speech", "creature_tongue"):
        hit = quote_matcher.match(res.get("heard_text", ""), card.get("card_id", ""))
        if hit:
            res.update(hit)

    res["rewrite_ms"] = int((time.perf_counter() - t0) * 1000)
    res["ok"] = True
    _log_telemetry("utterance", {
        "mode": mode,
        "state_regime": state_regime,
        "state_level": state_level,
        "state_tag": state_tag,
        "detected_emotion": res.get("detected_emotion", ""),
        "emotion_intensity": round(float(emotion_intensity or 0.0), 3),
        "rewrite_ms": res["rewrite_ms"],
        "audio_kb": round(len(audio_bytes) / 1024.0, 1) if audio_bytes else 0.0,
        "guard_fallback": bool(res.get("guard_fallback")),
    })
    return res


class TTSStreamReq(BaseModel):
    text: str
    engine: str = "auto"  # auto | minimax_stream | gemini_tts | elevenlabs
    voice_id: str = ""
    emotion: str = "calm"
    acting_direction: str = ""
    audio_tag: str = ""
    language_mode: str = "human_speech"
    sfx_prompt: str = ""
    speed: float = 1.08
    drama: float = 0.85
    reverb: bool = False
    use_cache: bool = False
    card_gender: str = "male"
    ui_lang: str = "zh"


@app.post("/api/tts/stream")
async def tts_stream(req: TTSStreamReq):
    """Step 2: Stream audio chunks with transparent provider & TTFA headers + local quote cache."""
    t0 = time.perf_counter()
    try:
        resolved = voice_engine.resolve_engine(req.engine, req.text, req.language_mode, req.voice_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Pick appropriate voice_id for resolved engine
    vid = req.voice_id
    if resolved == "gemini_tts" and not vid.startswith("gem:"):
        vid = "gem:Kore" if "female" in (req.card_gender or "").lower() else "gem:Fenrir"
    elif resolved == "minimax_stream" and not vid.startswith("mm:"):
        vid = "mm:female-yujie" if "female" in (req.card_gender or "").lower() else "mm:male-qn-badao"

    cache_file = (
        voice_engine.cache_path([resolved, vid, req.emotion, f"{req.speed:.2f}", str(req.reverb), req.text])
        if req.use_cache
        else None
    )

    # 1. Instant local cache hit (<10ms!)
    if cache_file and cache_file.exists():
        _SESSION_USAGE["cache_hits"] += 1
        data = cache_file.read_bytes()
        ttfa = int((time.perf_counter() - t0) * 1000)
        return StreamingResponse(
            iter([data]),
            media_type="audio/mpeg",
            headers={
                "X-RP-Provider": f"{resolved} (cached)",
                "X-RP-Voice": vid,
                "X-RP-Cache-Hit": "true",
                "X-RP-TTFA-Ms": str(ttfa),
            },
        )

    # 2. Real streaming paths: MiniMax speech-2.6-hd OR ElevenLabs flash_v2_5 -> chunked MP3
    if resolved in ("minimax_stream", "elevenlabs") and not req.reverb:
        _SESSION_USAGE["tts_calls"] += 1
        _SESSION_USAGE["tts_chars"] += len(req.text or "")
        gen = (
            voice_engine.stream_minimax_tts(
                text=req.text,
                voice_id=vid,
                emotion=req.emotion,
                speed=req.speed,
                cache_file=cache_file,
                audio_tag=req.audio_tag,
            )
            if resolved == "minimax_stream"
            else voice_engine.stream_elevenlabs_tts(
                text=req.text,
                voice_id=vid,
                speed=req.speed,
                drama=req.drama,
                ui_lang=req.ui_lang,
                cache_file=cache_file,
            )
        )
        # Wait for first chunk so we can report accurate TTFA header & catch HTTP errors cleanly
        try:
            first_chunk = await gen.__anext__()
        except StopAsyncIteration:
            raise HTTPException(status_code=500, detail="TTS returned empty audio stream")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        ttfa = int((time.perf_counter() - t0) * 1000)

        async def _streamer():
            yield first_chunk
            async for chunk in gen:
                yield chunk

        return StreamingResponse(
            _streamer(),
            media_type="audio/mpeg",
            headers={
                "X-RP-Provider": "minimax_turbo_stream" if resolved == "minimax_stream" else "elevenlabs_stream",
                "X-RP-Voice": vid,
                "X-RP-Cache-Hit": "false",
                "X-RP-TTFA-Ms": str(ttfa),
            },
        )

    # 3. Single-shot engines (Gemini TTS, ElevenLabs TTS/SFX, or MiniMax with ffmpeg reverb)
    _SESSION_USAGE["tts_calls"] += 1
    _SESSION_USAGE["tts_chars"] += len(req.text or "")
    try:
        if resolved == "minimax_stream":
            buf = bytearray()
            async for ch in voice_engine.stream_minimax_tts(
                req.text, vid, req.emotion, req.speed, None, audio_tag=req.audio_tag
            ):
                buf.extend(ch)
            audio_bytes = bytes(buf)
            media_type = "audio/mpeg"
        elif resolved == "gemini_tts":
            audio_bytes = await asyncio.to_thread(
                voice_engine.synthesize_gemini_tts,
                req.text,
                vid,
                req.acting_direction,
                req.emotion,
                req.language_mode,
                True,
            )
            media_type = "audio/wav" if audio_bytes[:4] == b"RIFF" else "audio/mpeg"
        elif resolved == "elevenlabs_sfx":
            audio_bytes = await voice_engine.synthesize_sfx(req.sfx_prompt or req.text)
            media_type = "audio/mpeg"
        elif resolved == "elevenlabs":
            audio_bytes = await voice_engine.synthesize_elevenlabs_tts(
                req.text, vid, req.speed, req.drama, req.audio_tag, req.ui_lang
            )
            media_type = "audio/mpeg"
        else:
            raise HTTPException(status_code=400, detail=f"Unknown engine: {resolved}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if req.reverb:
        audio_bytes = await asyncio.to_thread(voice_engine.apply_reverb, audio_bytes)
        media_type = "audio/mpeg"

    if cache_file and audio_bytes:
        try:
            cache_file.write_bytes(audio_bytes)
        except Exception:
            pass

    ttfa = int((time.perf_counter() - t0) * 1000)
    return StreamingResponse(
        iter([audio_bytes]),
        media_type=media_type,
        headers={
            "X-RP-Provider": resolved,
            "X-RP-Voice": vid,
            "X-RP-Cache-Hit": "false",
            "X-RP-TTFA-Ms": str(ttfa),
        },
    )
