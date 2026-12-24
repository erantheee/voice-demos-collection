from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time
import wave
from typing import Any, AsyncIterator

import certifi
import httpx
from google import genai

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
AUDIO_CACHE_DIR = DATA_DIR / "audio_cache"
AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
CUSTOM_VOICES_PATH = DATA_DIR / "custom_voices.json"

MINIMAX_PUBLIC_VOICES: list[dict[str, Any]] = [
    {"voice_id": "mm:male-qn-badao", "raw_id": "male-qn-badao", "name": "CN · Bold Warrior / 霸道粗犷男", "provider": "minimax", "gender": "male"},
    {"voice_id": "mm:audiobook_male_2", "raw_id": "audiobook_male_2", "name": "CN · Deep Baritone / 低沉厚重男", "provider": "minimax", "gender": "male"},
    {"voice_id": "mm:Chinese (Mandarin)_Unrestrained_Young_Man", "raw_id": "Chinese (Mandarin)_Unrestrained_Young_Man", "name": "CN · Witty Tinker / 不羁嘴贫男", "provider": "minimax", "gender": "male"},
    {"voice_id": "mm:lengdan_xiongzhang", "raw_id": "lengdan_xiongzhang", "name": "CN · Stoic Noble / 冷峻隐忍男", "provider": "minimax", "gender": "male"},
    {"voice_id": "mm:male-qn-jingying", "raw_id": "male-qn-jingying", "name": "CN · Crisp Knight / 清朗干练男", "provider": "minimax", "gender": "male"},
    {"voice_id": "mm:female-yujie", "raw_id": "female-yujie", "name": "CN · Cool Commander / 清冷御姐女", "provider": "minimax", "gender": "female"},
    {"voice_id": "mm:female-shaonv", "raw_id": "female-shaonv", "name": "CN · Sharp Youth / 灵动少女女", "provider": "minimax", "gender": "female"},
]

GEMINI_PUBLIC_VOICES: list[dict[str, Any]] = [
    {"voice_id": "gem:Fenrir", "raw_id": "Fenrir", "name": "Gemini · Fenrir (Deep Male)", "provider": "gemini", "gender": "male"},
    {"voice_id": "gem:Puck", "raw_id": "Puck", "name": "Gemini · Puck (Playful Male)", "provider": "gemini", "gender": "male"},
    {"voice_id": "gem:Charon", "raw_id": "Charon", "name": "Gemini · Charon (Gravelly Male)", "provider": "gemini", "gender": "male"},
    {"voice_id": "gem:Kore", "raw_id": "Kore", "name": "Gemini · Kore (Poised Female)", "provider": "gemini", "gender": "female"},
    {"voice_id": "gem:Aoede", "raw_id": "Aoede", "name": "Gemini · Aoede (Crisp Female)", "provider": "gemini", "gender": "female"},
]

ELEVENLABS_PUBLIC_VOICES: list[dict[str, Any]] = [
    {"voice_id": "N2lVS1w4EtoT3dr4eOWO", "raw_id": "N2lVS1w4EtoT3dr4eOWO", "name": "ElevenLabs · Callum (Gravelly)", "provider": "elevenlabs", "gender": "male"},
    {"voice_id": "IKne3meq5aSn9XLyUdCD", "raw_id": "IKne3meq5aSn9XLyUdCD", "name": "ElevenLabs · Charlie (Energetic)", "provider": "elevenlabs", "gender": "male"},
    {"voice_id": "VR6AewLTigWG4xSOukaG", "raw_id": "VR6AewLTigWG4xSOukaG", "name": "ElevenLabs · Arnold (Booming)", "provider": "elevenlabs", "gender": "male"},
    {"voice_id": "TX3LPaxmHKxFdv7VOQHJ", "raw_id": "TX3LPaxmHKxFdv7VOQHJ", "name": "ElevenLabs · Liam (Young)", "provider": "elevenlabs", "gender": "male"},
    {"voice_id": "EXAVITQu4vr4xnSDxMaL", "raw_id": "EXAVITQu4vr4xnSDxMaL", "name": "ElevenLabs · Sarah (Poised Female)", "provider": "elevenlabs", "gender": "female"},
    {"voice_id": "21m00Tcm4TlvDq8ikWAM", "raw_id": "21m00Tcm4TlvDq8ikWAM", "name": "ElevenLabs · Rachel (Crisp Female)", "provider": "elevenlabs", "gender": "female"},
]

VALID_MM_EMOTIONS = {"happy", "sad", "angry", "fearful", "disgusted", "surprised", "calm"}


def has_zh(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


class VoiceEngine:
    """Clean multi-provider TTS / STS / SFX engine with streaming & local quote caching."""

    def __init__(self) -> None:
        self._mm_client: httpx.AsyncClient | None = None
        self._el_client: httpx.AsyncClient | None = None
        self._gem_client: genai.Client | None = None
        self._gem_key: str = ""

    def _mm_pool(self) -> httpx.AsyncClient:
        if self._mm_client is None or self._mm_client.is_closed:
            self._mm_client = httpx.AsyncClient(
                base_url="https://api.minimaxi.com",
                timeout=httpx.Timeout(30.0, connect=6.0),
                verify=certifi.where(),
            )
        return self._mm_client

    def _el_pool(self) -> httpx.AsyncClient:
        if self._el_client is None or self._el_client.is_closed:
            self._el_client = httpx.AsyncClient(
                base_url="https://api.elevenlabs.io",
                timeout=httpx.Timeout(30.0, connect=6.0),
                verify=certifi.where(),
            )
        return self._el_client

    def _gem_tts(self) -> genai.Client:
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        if self._gem_client is None or self._gem_key != key:
            self._gem_client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
            self._gem_key = key
        return self._gem_client

    def available_providers(self) -> dict[str, bool]:
        return {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "minimax": bool(os.getenv("MINIMAX_API_KEY", "").strip()),
            "deepseek": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
            "elevenlabs": bool(os.getenv("ELEVENLABS_API_KEY", "").strip()),
        }

    def resolve_engine(self, requested: str, text: str, language_mode: str = "human_speech", voice_id: str = "") -> str:
        avail = self.available_providers()
        if language_mode == "non_human_strict" and avail["elevenlabs"]:
            return "elevenlabs_sfx"
        if requested and requested != "auto":
            return requested
        # Respect explicitly selected voice_id prefix/provider first
        vid = (voice_id or "").strip()
        public_el_ids = {v["voice_id"] for v in ELEVENLABS_PUBLIC_VOICES}
        if vid.startswith("mm:") and avail["minimax"]:
            return "minimax_stream"
        if vid.startswith("gem:") and avail["gemini"]:
            return "gemini_tts"
        # Default Western public ElevenLabs voices should NOT speak Chinese in 'auto' mode when MiniMax is ready
        if has_zh(text) and avail["minimax"] and language_mode == "human_speech" and (not vid or vid in public_el_ids):
            return "minimax_stream"
        if vid and not vid.startswith(("mm:", "gem:")) and avail["elevenlabs"]:
            return "elevenlabs"
        # Auto routing fallback: Chinese -> MiniMax streaming if available; else Gemini single-key; else ElevenLabs
        if has_zh(text) and avail["minimax"] and language_mode == "human_speech":
            return "minimax_stream"
        if avail["gemini"]:
            return "gemini_tts"
        if avail["minimax"]:
            return "minimax_stream"
        if avail["elevenlabs"]:
            return "elevenlabs"
        raise RuntimeError("No TTS API key configured. Open Settings (⚙) and add GEMINI_API_KEY or MINIMAX_API_KEY.")

    def list_voices(self) -> list[dict[str, Any]]:
        avail = self.available_providers()
        out: list[dict[str, Any]] = []
        if avail["minimax"]:
            out.extend(MINIMAX_PUBLIC_VOICES)
        if avail["gemini"]:
            out.extend(GEMINI_PUBLIC_VOICES)
        if avail["elevenlabs"]:
            out.extend(ELEVENLABS_PUBLIC_VOICES)
        return out

    @staticmethod
    def _load_saved_custom_voices() -> list[dict[str, Any]]:
        if not CUSTOM_VOICES_PATH.exists():
            return []
        try:
            data = json.loads(CUSTOM_VOICES_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    @classmethod
    def _save_custom_voice_entry(cls, voice_id: str, name: str, gender: str = "female") -> None:
        items = [x for x in cls._load_saved_custom_voices() if x.get("voice_id") != voice_id]
        items.insert(0, {
            "voice_id": voice_id,
            "raw_id": voice_id.replace("mm:", ""),
            "provider": "minimax" if voice_id.startswith("mm:") else "elevenlabs",
            "name": f"🎛️ {name} (中文自捏)",
            "gender": gender,
            "category": "generated",
        })
        CUSTOM_VOICES_PATH.write_text(json.dumps(items[:40], ensure_ascii=False, indent=2), encoding="utf-8")

    async def list_voices_with_custom(self) -> list[dict[str, Any]]:
        """Return saved native-CN custom voices first, built-in voices, plus any 8765 creature/custom voices."""
        saved_cn = self._load_saved_custom_voices()
        out: list[dict[str, Any]] = list(saved_cn)
        seen = {v.get("voice_id") for v in out}
        for v in self.list_voices():
            if v.get("voice_id") not in seen:
                out.append(v)
                seen.add(v.get("voice_id"))
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            return out
        try:
            client = self._el_pool()
            r = await client.get("/v1/voices", headers={"xi-api-key": key}, timeout=8.0)
            if r.status_code == 200:
                all_v = r.json().get("voices", [])
                # Keep ALL user-created/cloned voices first, then up to 25 premade voices
                all_v.sort(key=lambda x: 0 if x.get("category") in ("generated", "cloned") else 1)
                custom_entries: list[dict[str, Any]] = []
                for v in all_v[:45]:
                    vid = v.get("voice_id", "")
                    if not vid or vid in seen:
                        continue
                    cat = v.get("category", "")
                    tag = "自捏/生物" if cat in ("generated", "cloned") else "扩展"
                    custom_entries.append({
                        "voice_id": vid,
                        "raw_id": vid,
                        "provider": "elevenlabs",
                        "name": f"{v.get('name', vid)} ({tag})",
                        "gender": (v.get("labels") or {}).get("gender", "other"),
                        "category": cat,
                    })
                    seen.add(vid)
                # Put user-created/creature voices first among non-CN voices
                custom_entries.sort(key=lambda x: 0 if x.get("category") in ("generated", "cloned") else 1)
                out.extend(custom_entries)
        except Exception:
            pass
        return out

    @staticmethod
    def cache_path(key_parts: list[str]) -> pathlib.Path:
        h = hashlib.sha256("|".join(key_parts).encode("utf-8")).hexdigest()[:20]
        return AUDIO_CACHE_DIR / f"{h}.mp3"

    @staticmethod
    def _clean_tags(text: str) -> str:
        return re.sub(r"\[[^\]]+\]", "", text or "").strip() or (text or "")

    @staticmethod
    def _to_minimax_expressive_text(text: str, audio_tag: str = "", emotion: str = "calm") -> tuple[str, float, int]:
        """Convert [audio_tags] + emotion into MiniMax native interjections, pauses, vol & pitch deltas."""
        tag_map = {
            "laughs": "(laughs)",
            "cackles": "(chuckle)",
            "chuckles": "(chuckle)",
            "sighs": "(sighs)",
            "gasps": "(gasps)",
            "groans": "(groans)",
            "growls": "(groans)",
            "pants": "(pant)",
        }
        raw_tag = (audio_tag or "").strip().lower()
        vol = 1.0
        pitch = 0

        spoken = (text or "").strip()
        if raw_tag == "[whispers]":
            vol = 0.55
            pitch = -1
            spoken = f"(sighs) {spoken}" if spoken and not spoken.startswith("(") else spoken
        elif raw_tag == "[conceal]":
            vol = 0.85
            # Insert a subtle hesitant pause after the first 2-4 characters/comma for nervous delivery
            if "，" in spoken:
                spoken = spoken.replace("，", "……<#0.35#>", 1)
            elif len(spoken) >= 4:
                spoken = spoken[:2] + "……<#0.35#>" + spoken[2:]
        elif raw_tag == "[shouts]" or emotion == "angry":
            vol = 1.45 if raw_tag == "[shouts]" else 1.25
            pitch = 1 if raw_tag == "[shouts]" else 0
            if spoken and spoken[-1] not in ("！", "!", "？", "?"):
                spoken = spoken.rstrip("。.") + "！"
            if emotion == "fearful" and not spoken.startswith("("):
                spoken = f"(gasps) {spoken}"
        elif raw_tag in ("[pants]", "[sighs]"):
            vol = 0.82
            if "，" in spoken:
                spoken = spoken.replace("，", "，<#0.25#>", 1)
            if audio_tag and not spoken.lstrip().startswith("["):
                spoken = f"{audio_tag.strip()} {spoken}"
        elif audio_tag and audio_tag.strip() and not spoken.lstrip().startswith("["):
            spoken = f"{audio_tag.strip()} {spoken}"

        def _rep(m: re.Match) -> str:
            t = m.group(1).strip().lower()
            return f" {tag_map[t]} " if t in tag_map else " "

        spoken = re.sub(r"\[([^\]]+)\]", _rep, spoken).strip()
        spoken = re.sub(r"\s+", " ", spoken).strip() or (text or "")
        if "……" in spoken and "<#" not in spoken:
            spoken = spoken.replace("……", "……<#0.25#>")
        return spoken, vol, pitch

    async def stream_minimax_tts(
        self,
        text: str,
        voice_id: str,
        emotion: str = "calm",
        speed: float = 1.08,
        cache_file: pathlib.Path | None = None,
        audio_tag: str = "",
    ) -> AsyncIterator[bytes]:
        """Real streaming MiniMax speech-2.6-turbo TTS with native expressive interjections, vol & pitch."""
        key = os.getenv("MINIMAX_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing MINIMAX_API_KEY")
        raw_id = voice_id.replace("mm:", "") if voice_id else "male-qn-badao"
        emo = emotion if emotion in VALID_MM_EMOTIONS else "calm"
        clean_text, vol, pitch = self._to_minimax_expressive_text(text, audio_tag=audio_tag, emotion=emo)
        clamped_speed = max(0.75, min(1.35, float(speed)))

        timber_weights: list[dict[str, Any]] | None = None
        if raw_id.startswith("mix:"):
            timber_weights = []
            for part in raw_id[4:].split(","):
                if ":" in part:
                    p_vid, p_w = part.rsplit(":", 1)
                    timber_weights.append({"voice_id": p_vid, "weight": max(1, min(100, int(p_w)))})
            raw_id = ""

        payload: dict[str, Any] = {
            "model": "speech-2.6-turbo",
            "text": clean_text,
            "stream": True,
            "voice_setting": {
                "voice_id": raw_id,
                "speed": clamped_speed,
                "vol": vol,
                "pitch": pitch,
                "emotion": emo,
            },
            "audio_setting": {
                "sample_rate": 24000,
                "bitrate": 64000,
                "format": "mp3",
                "channel": 1,
            },
            "language_boost": "Chinese" if has_zh(clean_text) else "auto",
        }
        if timber_weights:
            payload["timber_weights"] = timber_weights
        client = self._mm_pool()
        collected = bytearray()
        yielded_any = False

        async with client.stream(
            "POST",
            "/v1/t2a_v2",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
        ) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise RuntimeError(f"MiniMax HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')[:200]}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw_json = line[5:].strip()
                if not raw_json or raw_json == "[DONE]":
                    continue
                try:
                    evt = json.loads(raw_json)
                except json.JSONDecodeError:
                    continue
                base_resp = evt.get("base_resp") or {}
                if base_resp.get("status_code", 0) != 0:
                    raise RuntimeError(f"MiniMax error ({base_resp.get('status_code')}): {base_resp.get('status_msg')}")
                d = evt.get("data") or {}
                status = d.get("status")
                audio_hex = d.get("audio") or ""
                # MiniMax streaming sends incremental chunks with status==1, and a final full summary with status==2
                if audio_hex and (status == 1 or (status == 2 and not yielded_any)):
                    chunk = bytes.fromhex(audio_hex)
                    yielded_any = True
                    collected.extend(chunk)
                    yield chunk

        if cache_file and collected:
            try:
                cache_file.write_bytes(bytes(collected))
            except Exception:
                pass

    def synthesize_gemini_tts(
        self,
        text: str,
        voice_name: str = "Fenrir",
        acting_direction: str = "",
        emotion: str = "calm",
        language_mode: str = "human_speech",
        fast: bool = True,
    ) -> bytes:
        """Single-Key Gemini 3.8 TTS with natural-language acting direction."""
        client = self._gem_tts()
        clean_text = self._clean_tags(text)
        raw_voice = (voice_name or "Fenrir").replace("gem:", "")
        if raw_voice not in {v["raw_id"] for v in GEMINI_PUBLIC_VOICES}:
            raw_voice = "Fenrir"

        if language_mode == "alien_guttural":
            style = (
                "Deliver in fierce, booming guttural sci-fi warrior cadence with sharp uvular K/Q/Gh stops "
                "and commanding theatrical power."
            )
        elif language_mode == "non_human_strict":
            style = (
                "Perform realistic expressive animal/feline vocalizations (hisses, low growls, panicked yowls) "
                "with dramatic intensity, no human speech."
            )
        else:
            zh_guard = "【必须使用标准字正腔圆的中文普通话，不带洋腔】" if has_zh(clean_text) else ""
            style = f"{zh_guard}Act dramatically in character (never flat): {acting_direction or emotion}"

        model = "gemini-3.8-flash-tts"
        interaction = client.interactions.create(
            model=model,
            input=[{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": clean_text,
                    "annotations": [{"type": "speech_metadata", "style": style}],
                }],
            }],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": raw_voice}]},
            store=False,
        )
        return base64.b64decode(interaction.output_audio.data)

    async def _el_voice_category(self, voice_id: str) -> str:
        """Cached lookup of ElevenLabs voice category (premade / generated / cloned)."""
        cache = getattr(self, "_el_cat_cache", None)
        if cache is None:
            cache = self._el_cat_cache = {}
        if voice_id in cache:
            return cache[voice_id]
        if voice_id in {v["voice_id"] for v in ELEVENLABS_PUBLIC_VOICES}:
            cache[voice_id] = "premade"
            return "premade"
        cat = ""
        try:
            key = os.getenv("ELEVENLABS_API_KEY", "").strip()
            r = await self._el_pool().get(f"/v1/voices/{voice_id}", headers={"xi-api-key": key}, timeout=6.0)
            if r.status_code == 200:
                cat = r.json().get("category", "") or ""
        except Exception:
            pass
        cache[voice_id] = cat
        return cat

    async def stream_elevenlabs_tts(
        self,
        text: str,
        voice_id: str,
        speed: float = 1.1,
        drama: float = 0.85,
        ui_lang: str = "zh",
        cache_file: pathlib.Path | None = None,
    ) -> AsyncIterator[bytes]:
        """True low-latency streaming TTS (~150-300ms TTFA) using eleven_flash_v2_5."""
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing ELEVENLABS_API_KEY")
        raw_id = voice_id if (voice_id and not voice_id.startswith(("mm:", "gem:"))) else "N2lVS1w4EtoT3dr4eOWO"
        clean_text = self._clean_tags(text)
        # Force Chinese for digits-only (e.g. "1234") or CJK when ui_lang=="zh"
        pure_ascii_words = bool(re.search(r"[A-Za-z]{2,}", clean_text)) and not has_zh(clean_text)
        is_zh = has_zh(clean_text) or (ui_lang == "zh" and not pure_ascii_words)
        payload: dict[str, Any] = {
            "text": clean_text,
            "model_id": "eleven_flash_v2_5",
            "voice_settings": {
                "stability": max(0.42 if is_zh else 0.30, 0.56 - drama * 0.22),
                "similarity_boost": 0.82,
                "style": min(0.90, float(drama)),
                "use_speaker_boost": True,
                "speed": max(0.8, min(1.2, float(speed))),
            },
        }
        if is_zh:
            payload["language_code"] = "zh"
        # Voice-Design (ttv_v3) "generated" voices are ONLY stable on eleven_v3.
        # Running them on flash_v2_5 makes the timbre drift randomly between sentences (male/female flips).
        category = await self._el_voice_category(raw_id)
        use_v3 = category == "generated"
        if use_v3:
            payload["model_id"] = "eleven_v3"
            payload["voice_settings"]["stability"] = 0.5  # v3 accepts only 0.0 / 0.5 / 1.0
            payload["voice_settings"].pop("speed", None)
            payload["voice_settings"].pop("use_speaker_boost", None)
            payload["voice_settings"].pop("style", None)
        query = "output_format=mp3_44100_128" if use_v3 else "optimize_streaming_latency=4&output_format=mp3_44100_128"
        client = self._el_pool()
        buf = bytearray()
        async with client.stream(
            "POST",
            f"/v1/text-to-speech/{raw_id}/stream?{query}",
            headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            json=payload,
        ) as r:
            if r.status_code >= 400:
                body = await r.aread()
                raise RuntimeError(f"ElevenLabs Stream TTS HTTP {r.status_code}: {body.decode('utf-8', errors='ignore')[:200]}")
            async for chunk in r.aiter_bytes(chunk_size=4096):
                if chunk:
                    buf.extend(chunk)
                    yield chunk
        if cache_file and buf:
            try:
                cache_file.write_bytes(bytes(buf))
            except Exception:
                pass

    async def synthesize_elevenlabs_tts(
        self,
        text: str,
        voice_id: str,
        speed: float = 1.1,
        drama: float = 0.85,
        audio_tag: str = "",
        ui_lang: str = "zh",
    ) -> bytes:
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing ELEVENLABS_API_KEY")
        raw_id = voice_id if (voice_id and not voice_id.startswith(("mm:", "gem:"))) else "N2lVS1w4EtoT3dr4eOWO"
        spoken = f"{audio_tag} {text}".strip() if audio_tag and audio_tag not in text else text
        pure_ascii_words = bool(re.search(r"[A-Za-z]{2,}", spoken)) and not has_zh(spoken)
        is_zh = has_zh(spoken) or (ui_lang == "zh" and not pure_ascii_words)
        payload: dict[str, Any] = {
            "text": spoken,
            "model_id": "eleven_v3",
            "voice_settings": {
                "stability": max(0.40 if is_zh else 0.30, 0.56 - drama * 0.22),
                "similarity_boost": 0.82,
                "style": min(0.95, float(drama)),
                "use_speaker_boost": True,
                "speed": max(0.8, min(1.2, float(speed))),
            },
        }
        if is_zh:
            payload["language_code"] = "zh"
        client = self._el_pool()
        r = await client.post(
            f"/v1/text-to-speech/{raw_id}",
            headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            json=payload,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs TTS HTTP {r.status_code}: {r.text[:200]}")
        return r.content

    async def voice_mask_sts(
        self,
        voice_id: str,
        audio_bytes: bytes,
        mime_type: str = "audio/webm",
        stability: float = 0.45,
        style: float = 0.35,
    ) -> bytes:
        """Verbatim Speech-to-Speech voice mask (keeps user's exact words & cadence)."""
        buf = bytearray()
        async for ch in self.stream_voice_mask_sts(
            voice_id=voice_id,
            audio_bytes=audio_bytes,
            mime_type=mime_type,
            stability=stability,
            style=style,
        ):
            buf.extend(ch)
        return bytes(buf)

    async def stream_voice_mask_sts(
        self,
        voice_id: str,
        audio_bytes: bytes,
        mime_type: str = "audio/webm",
        stability: float = 0.45,
        style: float = 0.35,
    ):
        """True streaming ElevenLabs Speech-to-Speech with dynamic emotion/style amplification."""
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Verbatim Voice Mask (STS) requires ELEVENLABS_API_KEY.")
        raw_id = voice_id if (voice_id and not voice_id.startswith(("mm:", "gem:"))) else "N2lVS1w4EtoT3dr4eOWO"
        ext = "wav" if "wav" in (mime_type or "").lower() else "webm"
        stab = max(0.15, min(0.85, float(stability)))
        sty = max(0.0, min(1.0, float(style)))
        voice_settings = json.dumps({
            "stability": round(stab, 2),
            "similarity_boost": 0.78,
            "style": round(sty, 2),
            "use_speaker_boost": True,
        })
        client = self._el_pool()
        async with client.stream(
            "POST",
            f"/v1/speech-to-speech/{raw_id}/stream?optimize_streaming_latency=4&output_format=mp3_44100_128",
            headers={"xi-api-key": key, "Accept": "audio/mpeg"},
            files={"audio": (f"input.{ext}", audio_bytes, mime_type or "audio/webm")},
            data={
                "model_id": "eleven_multilingual_sts_v2",
                "remove_background_noise": "true",
                "voice_settings": voice_settings,
            },
        ) as r:
            if r.status_code >= 400:
                body = await r.aread()
                raise RuntimeError(f"ElevenLabs STS HTTP {r.status_code}: {body.decode('utf-8', errors='ignore')[:200]}")
            async for chunk in r.aiter_bytes(chunk_size=4096):
                if chunk:
                    yield chunk

    async def synthesize_sfx(self, sfx_prompt: str, duration_seconds: float = 2.2) -> bytes:
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing ELEVENLABS_API_KEY for SFX")
        client = self._el_pool()
        r = await client.post(
            "/v1/sound-generation",
            headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            json={"text": sfx_prompt[:300], "duration_seconds": max(1.0, min(5.0, duration_seconds)), "prompt_influence": 0.45},
        )
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs SFX HTTP {r.status_code}: {r.text[:200]}")
        return r.content

    @staticmethod
    def apply_reverb(audio_bytes: bytes) -> bytes:
        if not has_ffmpeg():
            return audio_bytes
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as fin, \
                 tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as fout:
                fin.write(audio_bytes)
                fin.flush()
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", fin.name,
                        "-af", "aecho=0.8:0.85:55|110:0.32|0.18,volume=1.08",
                        "-codec:a", "libmp3lame", "-qscale:a", "3",
                        fout.name,
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=8,
                )
                return pathlib.Path(fout.name).read_bytes()
        except Exception:
            return audio_bytes

    @staticmethod
    def _to_wav_bytes(audio_bytes: bytes, pitch_semitones: float = 0.0) -> bytes:
        shift = max(-8.0, min(8.0, float(pitch_semitones or 0.0)))
        if audio_bytes[:4] == b"RIFF" and abs(shift) < 0.25 and len(audio_bytes) <= 450_000:
            return audio_bytes
        if not has_ffmpeg():
            return audio_bytes
        try:
            with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as fin, \
                 tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as fout:
                fin.write(audio_bytes)
                fin.flush()
                # Trim reference audio to 14s max and resample to 16kHz BEFORE asetrate pitch/formant shift
                cmd = ["ffmpeg", "-y", "-i", fin.name, "-t", "14"]
                if abs(shift) >= 0.25:
                    ratio = 2.0 ** (shift / 12.0)
                    tempo = max(0.5, min(2.0, 1.0 / ratio))
                    cmd += ["-af", f"aresample=16000,asetrate=16000*{ratio:.4f},aresample=16000,atempo={tempo:.4f}"]
                cmd += ["-ar", "16000", "-ac", "1", "-f", "wav", fout.name]
                subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=10,
                )
                return pathlib.Path(fout.name).read_bytes()
        except Exception:
            return audio_bytes

    @staticmethod
    def _build_acoustic_prompt(voice_description: str, gender: str = "female") -> str:
        """Translate/expand Chinese voice prompt and strictly enforce gender + native Mandarin accent."""
        raw = (voice_description or "").strip()
        g = (gender or "female").lower()
        if g in ("male", "男", "男声"):
            g_prefix = "Clear, natural native Mandarin Chinese MALE voice (strictly male pitch and masculine vocal timbre, NOT female, zero foreign accent)."
        elif g in ("neutral", "中性"):
            g_prefix = "Clear, natural native Mandarin Chinese androgynous voice (zero foreign accent)."
        else:
            g_prefix = "Clear, natural native Mandarin Chinese FEMALE voice (strictly female pitch and feminine vocal timbre, NOT male, zero foreign accent)."

        if has_zh(raw):
            # Translate Chinese description to precise English acoustic traits via DeepSeek if available
            ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if ds_key:
                try:
                    with httpx.Client(base_url="https://api.deepseek.com", timeout=8.0, verify=certifi.where()) as c:
                        resp = c.post(
                            "/chat/completions",
                            headers={"Authorization": f"Bearer {ds_key}", "Content-Type": "application/json"},
                            json={
                                "model": "deepseek-chat",
                                "messages": [
                                    {"role": "system", "content": "Translate the user's Chinese character voice description into a concise English acoustic prompt (25-45 words). CRITICAL: Strictly preserve the requested gender (if female, translate '浑厚/低沉' as 'rich, grounded alto female', NEVER deep bass or gravelly monster; soften '嘶吼' into 'intense, forceful delivery' so it stays human). Output only the English prompt."},
                                    {"role": "user", "content": f"Gender: {g}. Description: {raw}"},
                                ],
                                "temperature": 0.2,
                                "max_tokens": 120,
                            },
                        )
                        if resp.status_code == 200:
                            en = resp.json()["choices"][0]["message"]["content"].strip()
                            if en:
                                return f"{g_prefix} {en}"[:900]
                except Exception:
                    pass
        return f"{g_prefix} {raw}"[:900]

    @staticmethod
    def _ensure_min_wav_duration(wav_bytes: bytes, min_secs: float = 10.5) -> bytes:
        """Loop PCM frames cleanly if user's voice sample is <10.5s (required by MiniMax voice_clone)."""
        if not wav_bytes or wav_bytes[:4] != b"RIFF":
            return wav_bytes
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                nch = wf.getnchannels()
                sw = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            frame_bytes = max(1, nch * sw)
            min_bytes = int(min_secs * sr) * frame_bytes
            if len(frames) >= min_bytes or len(frames) < frame_bytes * 100:
                return wav_bytes
            reps = (min_bytes // len(frames)) + 1
            padded = (frames * reps)[:min_bytes]
            out = io.BytesIO()
            with wave.open(out, "wb") as owf:
                owf.setnchannels(nch)
                owf.setsampwidth(sw)
                owf.setframerate(sr)
                owf.writeframes(padded)
            return out.getvalue()
        except Exception:
            return wav_bytes

    async def _clone_minimax_raw(self, audio_bytes: bytes, pitch_semitones: float = 0.0) -> str:
        """Upload & clone user voice sample on MiniMax (100% native Chinese, zero foreign accent)."""
        mm_key = os.getenv("MINIMAX_API_KEY", "").strip()
        if not mm_key:
            raise RuntimeError("Missing MINIMAX_API_KEY")
        wav_bytes = self._to_wav_bytes(audio_bytes, pitch_semitones=pitch_semitones)
        wav_bytes = self._ensure_min_wav_duration(wav_bytes, min_secs=10.5)
        client = self._mm_pool()
        up = await client.post(
            "/v1/files/upload",
            headers={"Authorization": f"Bearer {mm_key}"},
            data={"purpose": "voice_clone"},
            files={"file": ("sample.wav", wav_bytes, "audio/wav")},
            timeout=30.0,
        )
        up_data = up.json()
        fid = (up_data.get("file") or {}).get("file_id")
        if not fid:
            raise RuntimeError(f"上传声纹样本失败: {up_data.get('base_resp') or up.text[:160]}")
        vid = f"rpclone{int(time.time() * 1000) % 100000000}"
        cl = await client.post(
            "/v1/voice_clone",
            headers={"Authorization": f"Bearer {mm_key}", "Content-Type": "application/json"},
            json={"file_id": fid, "voice_id": vid},
            timeout=30.0,
        )
        cl_data = cl.json()
        code = (cl_data.get("base_resp") or {}).get("status_code", -1)
        if code != 0:
            raise RuntimeError(f"中文声纹复刻失败: {cl_data.get('base_resp') or cl.text[:160]}")
        return vid

    async def design_voice_previews(
        self,
        voice_description: str,
        sample_text: str = "",
        gender: str = "female",
        reference_audio_bytes: bytes | None = None,
        prompt_strength: float = 0.55,
        pitch_semitones: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Generate 3 custom voice samples — prefers MiniMax native Chinese Voice Design + timber_weights fusion (zero foreign accent & zero ElevenLabs quota burn)."""
        mm_key = os.getenv("MINIMAX_API_KEY", "").strip()
        if mm_key:
            g = (gender or "female").lower()
            if g in ("male", "男", "男声"):
                g_cn = "中国成年男性角色，男声（严禁女声），普通话吐字地道自然"
            elif g in ("neutral", "中性"):
                g_cn = "中国中性少年/青年音色，普通话吐字地道自然"
            else:
                g_cn = "中国成年女性角色，女声（严禁男声），普通话吐字地道自然"

            preview_line = (sample_text or "").strip() or "先别乱动，让我看看情况。这扇门后面刚才绝对有东西在动，听我口令再行动。"
            variants = [
                f"{g_cn}。{voice_description}。语气沉稳干练，质感清晰。",
                f"{g_cn}。{voice_description}。自然松弛，富有角色代入感与呼吸感。",
                f"{g_cn}。{voice_description}。情绪张力更强，性格特征鲜明。",
            ]
            client = self._mm_pool()

            async def _one_mm_design(p_text: str) -> tuple[str, bytes]:
                r = await client.post(
                    "/v1/voice_design",
                    headers={"Authorization": f"Bearer {mm_key}", "Content-Type": "application/json"},
                    json={"prompt": p_text[:500], "preview_text": preview_line[:180]},
                    timeout=35.0,
                )
                d = r.json()
                if (d.get("base_resp") or {}).get("status_code", -1) != 0 or not d.get("voice_id"):
                    raise RuntimeError(f"生成声音样本失败: {d.get('base_resp') or r.text[:160]}")
                return d["voice_id"], bytes.fromhex(d.get("trial_audio", ""))

            designed = await asyncio.gather(*[_one_mm_design(v) for v in variants])

            # Mode 2: Native Chinese voiceprint morphing via deterministic timber_weights linear fusion!
            if reference_audio_bytes:
                user_vid = await self._clone_minimax_raw(reference_audio_bytes, pitch_semitones=pitch_semitones)
                base_w = int(round(max(0.15, min(0.80, float(prompt_strength))) * 100))
                offsets = [-8, 0, 10]
                previews_out: list[dict[str, Any]] = []

                async def _synth_fused(target_vid: str, w_char: int) -> dict[str, Any]:
                    wc = max(10, min(88, w_char))
                    wu = 100 - wc
                    r = await client.post(
                        "/v1/t2a_v2",
                        headers={"Authorization": f"Bearer {mm_key}", "Content-Type": "application/json"},
                        json={
                            "model": "speech-2.6-hd",
                            "text": preview_line[:180],
                            "stream": False,
                            "voice_setting": {"voice_id": "", "speed": 1.0, "vol": 1.0, "pitch": 0, "emotion": "calm"},
                            "timber_weights": [
                                {"voice_id": user_vid, "weight": wu},
                                {"voice_id": target_vid, "weight": wc},
                            ],
                            "audio_setting": {"sample_rate": 32000, "bitrate": 128000, "format": "mp3", "channel": 1},
                            "language_boost": "Chinese",
                        },
                        timeout=30.0,
                    )
                    d = r.json()
                    hex_audio = (d.get("data") or {}).get("audio", "")
                    if not hex_audio:
                        raise RuntimeError(f"声纹融合试听失败: {d.get('base_resp')}")
                    mp3_bytes = bytes.fromhex(hex_audio)
                    return {
                        "generated_voice_id": f"mm:mix:{user_vid}:{wu},{target_vid}:{wc}",
                        "audio_base_64": base64.b64encode(mp3_bytes).decode("ascii"),
                        "media_type": "audio/mpeg",
                        "duration_secs": 0,
                    }

                previews_out = list(await asyncio.gather(*[
                    _synth_fused(designed[i][0], base_w + offsets[i]) for i in range(len(designed))
                ]))
                return previews_out

            # Mode 1: Pure native-Chinese text-to-voice design
            return [
                {
                    "generated_voice_id": f"mm:{vid}",
                    "audio_base_64": base64.b64encode(mp3_b).decode("ascii"),
                    "media_type": "audio/mpeg",
                    "duration_secs": 0,
                }
                for vid, mp3_b in designed
            ]

        # Fallback when MINIMAX_API_KEY is not configured
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("请先配置 MINIMAX_API_KEY 或 ELEVENLABS_API_KEY")
        desc = self._build_acoustic_prompt(voice_description, gender)
        text = (sample_text or "").strip()
        if len(text) < 100:
            filler = (
                "先别乱动，让我看看情况。这扇门后面刚才绝对有东西在动，我们只有一次机会确认里面到底是什么。"
                "大家保持呼吸平稳，听我口令再一起行动，千万不要发出多余的声响，也不要轻易分开，否则谁也顾不上谁。"
            )
            text = (text + "。" + filler) if text else filler
            while len(text) < 105:
                text += "请继续保持警戒，注意四周动静。"
        payload: dict[str, Any] = {
            "voice_description": desc,
            "model_id": "eleven_ttv_v3",
            "guidance_scale": 5.0,
            "should_enhance": False,
            "text": text[:320],
        }
        if reference_audio_bytes:
            clean_ref = self._to_wav_bytes(reference_audio_bytes, pitch_semitones=pitch_semitones)
            payload["reference_audio_base64"] = base64.b64encode(clean_ref).decode("ascii")
            payload["prompt_strength"] = max(0.18, min(0.55, float(prompt_strength)))
            payload["guidance_scale"] = 4.0

        client = self._el_pool()
        r = await client.post(
            "/v1/text-to-voice/design",
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=httpx.Timeout(90.0, connect=10.0),
        )
        if r.status_code >= 400:
            raise RuntimeError(f"生成声音样本失败 HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        return [
            {
                "generated_voice_id": p.get("generated_voice_id", ""),
                "audio_base_64": p.get("audio_base_64", ""),
                "media_type": p.get("media_type", "audio/mpeg"),
                "duration_secs": p.get("duration_secs", 0),
            }
            for p in (data.get("previews") or [])
        ]

    async def create_voice_from_preview(
        self, voice_name: str, voice_description: str, generated_voice_id: str, gender: str = "female"
    ) -> dict[str, Any]:
        """Save a selected Voice Design preview as a reusable voice_id."""
        if generated_voice_id.startswith("mm:"):
            self._save_custom_voice_entry(generated_voice_id, voice_name or "定制声线", gender=gender)
            return {"voice_id": generated_voice_id, "name": voice_name}

        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing ELEVENLABS_API_KEY")
        client = self._el_pool()
        payload = {
            "voice_name": (voice_name or "Custom RP Voice")[:60],
            "voice_description": (voice_description or "Custom RP character voice")[:500],
            "generated_voice_id": generated_voice_id,
        }
        r = await client.post(
            "/v1/text-to-voice",
            headers={"xi-api-key": key, "Content-Type": "application/json"},
            json=payload,
            timeout=30.0,
        )
        if r.status_code >= 400 and "voice_limit_reached" in r.text:
            vr = await client.get("/v1/voices", headers={"xi-api-key": key}, timeout=15.0)
            if vr.status_code == 200:
                custom = [v for v in vr.json().get("voices", []) if v.get("category") in ("generated", "cloned")]
                if custom:
                    await client.delete(f"/v1/voices/{custom[-1]['voice_id']}", headers={"xi-api-key": key}, timeout=15.0)
                    r = await client.post(
                        "/v1/text-to-voice",
                        headers={"xi-api-key": key, "Content-Type": "application/json"},
                        json=payload,
                        timeout=30.0,
                    )
        if r.status_code >= 400:
            raise RuntimeError(f"保存音色失败 HTTP {r.status_code}: {r.text[:200]}")
        return r.json()

    async def clone_voice_ivc(
        self,
        name: str,
        filename: str,
        audio_bytes: bytes,
        mime_type: str = "audio/mpeg",
        description: str = "",
    ) -> dict[str, Any]:
        """Clone an uploaded/recorded user voice sample — prefers MiniMax native Chinese voice_clone."""
        if os.getenv("MINIMAX_API_KEY", "").strip():
            raw_vid = await self._clone_minimax_raw(audio_bytes, pitch_semitones=0.0)
            mm_vid = f"mm:{raw_vid}"
            self._save_custom_voice_entry(mm_vid, name or "克隆声线")
            return {"voice_id": mm_vid, "name": name}

        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("Missing ELEVENLABS_API_KEY")
        client = self._el_pool()
        r = await client.post(
            "/v1/voices/add",
            headers={"xi-api-key": key},
            files=[("files", (filename or "sample.mp3", audio_bytes, mime_type or "audio/mpeg"))],
            data={
                "name": (name or "My Custom Voice")[:60],
                "remove_background_noise": "true",
                "description": (description or "Uploaded custom voice sample")[:400],
            },
            timeout=60.0,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"克隆声音失败 HTTP {r.status_code}: {r.text[:200]}")
        d = r.json()
        return {"voice_id": d.get("voice_id", ""), "name": name}
