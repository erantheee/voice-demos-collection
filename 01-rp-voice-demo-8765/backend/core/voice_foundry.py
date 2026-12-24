from __future__ import annotations
import base64
import os
import subprocess
import tempfile
from typing import Any

import certifi
import httpx
from google import genai

BASE_URL = "https://api.elevenlabs.io"

ACTING_DIRECTOR_PROMPTS = {
    "rousing": (
        "用《炉石传说》旅店老板般极度激昂、洪亮、胸腔共鸣爆棚的舞台豪迈男声大喊！"
        "情绪饱满炸裂，充满鼓舞人心的热血和酒馆大笑的感染力，重音极度夸张，语速明快有力！"
    ),
    "epic": (
        "用史诗级奇幻电影预告片旁白或古老巨龙Boss的极致压迫感演绎！"
        "声音极其低沉厚重、庄严宏大、字字千钧，带有强烈的命运宣判感与戏剧性停顿，震撼人心！"
    ),
    "absurd": (
        "用极度夸张的荒诞幽默、滑稽阴阳怪气、充满戏谑和讽刺的舞台喜剧配音演绎！"
        "语调大起大落，带着荒谬的得意、突然的怪笑或难以置信的吐槽腔，节目效果拉满！"
    ),
    "hysterical": (
        "用极度疯狂、彻底失控、声嘶力竭的歇斯底里嗓音尖厉咆哮！充满神经质的剧烈喘息、颤抖疯笑、嗓子快吼破般的撕裂感与癫狂尾音拉长，情绪从阴冷发抖瞬间炸裂到歇斯底里狂吼！"
    ),
    "godfrey_king": (
        "用震天动地、胸腔共鸣爆棚的狂野战神王者怒吼演绎！前半句极度低沉压抑、咬牙蓄力，后半句彻底撕碎克制、用尽全身力气发出雷鸣般的狂暴战吼！"
    ),
    "klingon": (
        "Speak authentic Klingon (tlhIngan Hol) like a fierce, booming Klingon warrior! "
        "Pronounce every Klingon consonant sharply: harsh uvular guttural 'Q' and 'q', "
        "raspy 'H' and 'gh', crisp lateral affricate 'tlh', and abrupt glottal stops at every apostrophe ('). "
        "Deliver with intense theatrical warrior power, staccato rhythm, and commanding dramatic cadence — never soft or casual!"
    ),
    "auto": (
        "用暴雪游戏与《炉石传说》资深配音演员那种极度夸张、大开大合的戏剧舞台腔演绎！"
        "情绪起伏剧烈，重音突出，充满角色代入感和表演张力，绝不平淡播报！"
    ),
}


MINIMAX_PRESET_VOICES: list[dict[str, Any]] = [
    {
        "voice_id": "mm:lengdan_xiongzhang",
        "raw_id": "lengdan_xiongzhang",
        "name": "CN·冷峻隐忍男（安度因/暗影牧师）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "冷峻克制压抑"},
        "sample_text": "别再提圣光了……这些年我背负的债，够压垮十个国王。",
    },
    {
        "voice_id": "mm:Chinese (Mandarin)_Reliable_Executive",
        "raw_id": "Chinese (Mandarin)_Reliable_Executive",
        "name": "CN·厚重沉稳男（沧桑国王/大领主）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "厚重沧桑压迫"},
        "sample_text": "握紧你的剑，前方的阴影不会对任何人手下留情。",
    },
    {
        "voice_id": "mm:male-qn-badao",
        "raw_id": "male-qn-badao",
        "name": "CN·霸道粗犷男（巨魔/兽人/战将）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "霸道粗犷豪迈"},
        "sample_text": "哈哈！想挡住我的去路？先问问我手里的战斧答不答应！",
    },
    {
        "voice_id": "mm:audiobook_male_2",
        "raw_id": "audiobook_male_2",
        "name": "CN·低沉厚重男（亡灵/古尔丹/反派）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "低沉沧桑反派"},
        "sample_text": "活人总是这么天真……黑暗早已在你的骨髓里生根发芽。",
    },
    {
        "voice_id": "mm:Chinese (Mandarin)_Unrestrained_Young_Man",
        "raw_id": "Chinese (Mandarin)_Unrestrained_Young_Man",
        "name": "CN·不羁嘴贫男（地精/游侠/浪子）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "不羁滑头嘴贫"},
        "sample_text": "嘿，这笔买卖划算得很！只要金币到位，炸药管够！",
    },
    {
        "voice_id": "mm:male-qn-jingying",
        "raw_id": "male-qn-jingying",
        "name": "CN·清朗骑士男（年轻骑士/法师）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "male", "language": "zh", "descriptive": "清朗干练男声"},
        "sample_text": "别慌，守住阵线，我们还能杀出一条血路！",
    },
    {
        "voice_id": "mm:female-yujie",
        "raw_id": "female-yujie",
        "name": "CN·清冷御姐女（暗夜/血精灵）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "female", "language": "zh", "descriptive": "清冷优雅御姐"},
        "sample_text": "月光见证着我们的誓言，踏入这片古林前，最好先掂量清楚。",
    },
    {
        "voice_id": "mm:female-shaonv",
        "raw_id": "female-shaonv",
        "name": "CN·灵动少女女（法师/冒险者）",
        "category": "minimax",
        "provider": "minimax",
        "labels": {"gender": "female", "language": "zh", "descriptive": "灵动活泼少女"},
        "sample_text": "快看快看！我新学了一招奥术飞弹，保证把那家伙吓一跳！",
    },
]
MINIMAX_VOICE_MAP = {v["voice_id"]: v for v in MINIMAX_PRESET_VOICES}
MINIMAX_RAW_IDS = {v["raw_id"] for v in MINIMAX_PRESET_VOICES}


class VoiceFoundry:
    """ElevenLabs + MiniMax + Gemini audio engine."""

    def __init__(self) -> None:
        self._shared_client: httpx.AsyncClient | None = None
        self._minimax_client: httpx.AsyncClient | None = None
        self._minimax_preview_cache: dict[str, bytes] = {}
        self._saved_design_cache: dict[str, dict[str, str]] = {}
        self._gemini_tts_client: genai.Client | None = None
        self._gemini_tts_key: str = ""

    def has_minimax_key(self) -> bool:
        return bool(os.getenv("MINIMAX_API_KEY", "").strip())

    def list_minimax_voices(self) -> list[dict[str, Any]]:
        if not self.has_minimax_key():
            return []
        return [
            {
                "voice_id": v["voice_id"],
                "name": v["name"],
                "category": "minimax",
                "provider": "minimax",
                "preview_url": f"/api/voice/minimax-preview?voice_id={v['voice_id']}",
                "labels": v["labels"],
            }
            for v in MINIMAX_PRESET_VOICES
        ]

    async def get_minimax_preview(self, voice_id: str) -> bytes:
        if voice_id in self._minimax_preview_cache:
            return self._minimax_preview_cache[voice_id]
        info = MINIMAX_VOICE_MAP.get(voice_id) or MINIMAX_PRESET_VOICES[0]
        audio_bytes, _ = await self.synthesize_minimax_tts(
            text=info["sample_text"],
            card={},
            voice_id=info["voice_id"],
            acting_style="auto",
            speed=1.05,
            drama=0.65,
            fast_output=True,
        )
        self._minimax_preview_cache[voice_id] = audio_bytes
        return audio_bytes

    def _minimax_pool(self) -> httpx.AsyncClient:
        if self._minimax_client is None or self._minimax_client.is_closed:
            self._minimax_client = httpx.AsyncClient(
                base_url="https://api.minimaxi.com",
                verify=certifi.where(),
                timeout=30.0,
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
        return self._minimax_client

    async def synthesize_minimax_tts(
        self,
        text: str,
        card: dict[str, Any],
        voice_id: str | None = None,
        acting_style: str = "auto",
        detected_emotion: str = "",
        audio_tag: str = "",
        heard_text: str = "",
        speed: float = 1.05,
        drama: float = 0.65,
        fast_output: bool = True,
    ) -> tuple[bytes, dict[str, Any]]:
        """Native zero-accent expressive Chinese TTS via MiniMax speech-2.6-turbo with strict voice locking, real speed & drama control."""
        import re
        key = os.getenv("MINIMAX_API_KEY", "").strip()
        if not key:
            raise RuntimeError("MINIMAX_API_KEY_MISSING")

        clamped_speed = max(0.8, min(1.25, float(speed)))
        clamped_drama = max(0.0, min(1.0, float(drama)))

        # 1. STRICT VOICE LOCKING: Always honor explicit MiniMax voice_id if selected! Never randomly change pitch/age/gender!
        resolved_raw_id: str | None = None
        if voice_id and voice_id.startswith("mm:"):
            resolved_raw_id = voice_id[3:]
        elif voice_id and voice_id in MINIMAX_RAW_IDS:
            resolved_raw_id = voice_id

        if not resolved_raw_id:
            meta = card.get("meta") or {}
            race_key = str(meta.get("race_key", "")).lower()
            race_txt = str(meta.get("race", "")).lower()
            gender = str(meta.get("gender", ""))
            pers = " ".join(meta.get("personality") or [])
            is_female = any(k in gender for k in ("女", "female", "girl", "woman"))
            if race_key == "goblin" or "地精" in race_txt:
                resolved_raw_id = "Chinese (Mandarin)_Unrestrained_Young_Man"
            elif race_key == "undead" or "亡灵" in race_txt or "遗忘者" in race_txt:
                resolved_raw_id = "audiobook_male_2"
            elif is_female:
                resolved_raw_id = "female-shaonv" if any(k in pers for k in ("活泼", "可爱", "俏皮", "少女")) else "female-yujie"
            elif race_key in ("troll", "orc", "dwarf", "tauren") or any(k in race_txt for k in ("巨魔", "兽人", "矮人", "牛头")):
                resolved_raw_id = "male-qn-badao"
            elif any(k in pers for k in ("苦大仇深", "忧郁", "疲惫", "隐忍", "挣扎", "沉重", "沧桑", "复仇")):
                resolved_raw_id = "lengdan_xiongzhang"
            else:
                resolved_raw_id = "Chinese (Mandarin)_Reliable_Executive"

        # 2. Convert [audio_tags] into MiniMax speech-2.6-turbo native interjections when drama >= 0.55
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

        def _replace_tag(m: re.Match) -> str:
            t = m.group(1).strip().lower()
            if clamped_drama >= 0.55 and t in tag_map:
                return f" {tag_map[t]} "
            return " "

        spoken_text = re.sub(r"\[([^\]]+)\]", _replace_tag, text or "").strip()
        spoken_text = re.sub(r"\s+", " ", spoken_text).strip() or text
        # Add natural dramatic pause on ellipsis when drama is high
        if clamped_drama >= 0.70 and "……" in spoken_text:
            spoken_text = spoken_text.replace("……", "……<#0.25#>")

        # 3. Map acting_style + detected_emotion + audio_tag + heard_text -> MiniMax emotion & voice_modify.intensity
        direct_em = (detected_emotion or "").strip().lower()
        valid_emotions = {"angry", "happy", "sad", "fearful", "disgusted", "surprised", "calm"}
        sig = f"{acting_style} {direct_em} {audio_tag} {heard_text} {text}".lower()

        if acting_style == "hysterical":
            emotion = "angry"
        elif acting_style == "rousing":
            emotion = "happy"
        elif acting_style == "absurd":
            emotion = "disgusted"
        elif acting_style == "epic":
            emotion = "calm"
        elif direct_em in valid_emotions and direct_em != "calm":
            emotion = direct_em
        elif any(k in sig for k in ("angry", "furious", "mad", "shout", "roar", "growl", "rage", "生气", "愤怒", "暴怒", "恼火", "火大", "发火", "气死", "闭嘴", "滚开", "混蛋", "可恶", "歇斯底里")):
            emotion = "angry"
        elif any(k in sig for k in ("fearful", "panic", "fear", "gasp", "害怕", "救命", "慌", "急", "完了", "快跑", "扛不住", "快死", "恐")):
            emotion = "fearful"
        elif any(k in sig for k in ("sad", "bitter", "sigh", "难过", "伤心", "悲", "疲惫", "委屈", "失望", "绝望", "沉重", "叹气")):
            emotion = "sad"
        elif any(k in sig for k in ("surprised", "surprise", "shock", "惊讶", "震惊", "天哪", "居然", "怎么可能")):
            emotion = "surprised"
        elif any(k in sig for k in ("happy", "laugh", "cackle", "excited", "开心", "高兴", "太好了", "哈哈", "爽", "激昂", "豪迈")):
            emotion = "happy"
        elif any(k in sig for k in ("disgusted", "sneer", "sarcastic", "sneaky", "恶心", "讨厌", "鄙视", "嘲讽", "荒诞")):
            emotion = "disgusted"
        else:
            emotion = "calm"

        # Persona baseline: brooding / heavy characters OR user's ideal_voice_cn shouldn't sound light or airy!
        meta_all = card.get("meta") or {}
        ideal_voice_cn = str((card.get("voice_profile") or {}).get("ideal_voice_cn") or "")
        persona_blob = f"{meta_all.get('title', '')} {' '.join(meta_all.get('personality') or [])} {ideal_voice_cn}"
        is_heavy_persona = any(k in persona_blob for k in ("苦大仇深", "隐忍", "疲惫", "挣扎", "沉重", "沧桑", "阴影", "迷失", "复仇", "冷酷", "亡灵", "低沉", "厚重", "沙哑", "压抑"))
        is_bright_voice = any(k in ideal_voice_cn for k in ("尖细", "清脆", "清亮", "活泼", "少女", "少年"))
        if emotion == "calm" and is_heavy_persona and acting_style == "auto":
            emotion = "sad"

        # Use speech-2.6-hd (native expressive emotion, 32kHz/128kbps) WITHOUT voice_modify DSP warping
        # so the character's voice timbre & pitch stay 100% rock-solid (no wobbling up/down!)
        payload: dict[str, Any] = {
            "model": "speech-2.6-hd",
            "text": spoken_text,
            "stream": False,
            "voice_setting": {
                "voice_id": resolved_raw_id,
                "speed": clamped_speed,
                "vol": 1.0,
                "pitch": 0,
                "emotion": emotion,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "mp3",
                "channel": 1,
            },
            "language_boost": "Chinese",
        }
        client = self._minimax_pool()
        r = await client.post(
            "/v1/t2a_v2",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"MiniMax TTS HTTP {r.status_code}: {r.text[:250]}")
        data = r.json()
        base_resp = data.get("base_resp") or {}
        if base_resp.get("status_code", 0) != 0:
            raise RuntimeError(f"MiniMax TTS error ({base_resp.get('status_code')}): {base_resp.get('status_msg')}")
        audio_hex = (data.get("data") or {}).get("audio") or ""
        if not audio_hex:
            raise RuntimeError("MiniMax TTS returned empty audio")
        info = {
            "provider": "minimax_hd",
            "voice_id": f"mm:{resolved_raw_id}",
            "emotion": emotion,
            "speed": clamped_speed,
            "intensity": 0,
        }
        return bytes.fromhex(audio_hex), info

    def _to_wav_if_needed(self, audio_bytes: bytes) -> bytes:
        """Convert browser WebM/Opus recordings to clean 24kHz mono WAV so ElevenLabs reads user voiceprint accurately."""
        if audio_bytes[:4] == b"RIFF" or audio_bytes[:3] == b"ID3":
            return audio_bytes
        try:
            with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as fin, \
                 tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fout:
                fin.write(audio_bytes)
                in_path, out_path = fin.name, fout.name
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", in_path, "-ac", "1", "-ar", "24000", "-f", "wav", out_path],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                with open(out_path, "rb") as f:
                    return f.read()
            finally:
                for p in (in_path, out_path):
                    if os.path.exists(p):
                        os.remove(p)
        except Exception:
            return audio_bytes

    def _headers(self, json_mode: bool = True) -> dict[str, str]:
        key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ELEVENLABS_API_KEY_MISSING")
        h = {"xi-api-key": key}
        if json_mode:
            h["Content-Type"] = "application/json"
        return h

    def has_key(self) -> bool:
        return bool(os.getenv("ELEVENLABS_API_KEY", "").strip())

    def _client(self, timeout: float = 45.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=BASE_URL, verify=certifi.where(), timeout=timeout)

    def _pool(self) -> httpx.AsyncClient:
        if self._shared_client is None or self._shared_client.is_closed:
            self._shared_client = httpx.AsyncClient(
                base_url=BASE_URL,
                verify=certifi.where(),
                timeout=45.0,
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
        return self._shared_client

    async def check_subscription(self) -> dict[str, Any]:
        async with self._client(15.0) as client:
            r = await client.get("/v1/user/subscription", headers=self._headers(False))
            r.raise_for_status()
            d = r.json()
            return {
                "tier": d.get("tier"),
                "character_count": d.get("character_count"),
                "character_limit": d.get("character_limit"),
                "voice_limit": d.get("voice_limit"),
            }

    async def list_voices(self) -> list[dict[str, Any]]:
        async with self._client(15.0) as client:
            r = await client.get("/v1/voices", headers=self._headers(False))
            r.raise_for_status()
            voices = r.json().get("voices", [])
            return [
                {
                    "voice_id": v["voice_id"],
                    "name": v["name"],
                    "category": v.get("category", ""),
                    "preview_url": v.get("preview_url"),
                    "labels": v.get("labels", {}),
                }
                for v in voices[:30]
            ]

    async def design_voice_previews(
        self,
        voice_description: str,
        reference_audio_bytes: bytes | None = None,
        prompt_strength: float = 0.55,
        preview_text: str | None = None,
    ) -> dict[str, Any]:
        """Generate 3 voice previews using eleven_ttv_v3.
        - Without reference_audio_bytes: pure character voice design.
        - With reference_audio_bytes: converts WebM -> clean WAV first and morphs/fuses user's voiceprint cleanly.
        """
        default_short_preview = (
            "Listen closely, friend! Our adventure begins right now—stay sharp, keep your spirits high, "
            "and let everyone hear the true voice of a hero!"
        )
        text_to_use = preview_text.strip() if (preview_text and len(preview_text.strip()) >= 100) else default_short_preview
        payload: dict[str, Any] = {
            "voice_description": voice_description[:900],
            "model_id": "eleven_ttv_v3",
            "guidance_scale": 5.0,
            "should_enhance": False,
            "text": text_to_use[:320],
        }

        if reference_audio_bytes:
            clean_ref = self._to_wav_if_needed(reference_audio_bytes)
            payload["reference_audio_base64"] = base64.b64encode(clean_ref).decode("ascii")
            payload["prompt_strength"] = max(0.05, min(0.95, float(prompt_strength)))

        client = self._pool()
        r = await client.post("/v1/text-to-voice/design", headers=self._headers(True), json=payload, timeout=60.0)
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs Voice Design error ({r.status_code}): {r.text[:300]}")
        return r.json()

    async def delete_voice(self, voice_id: str) -> bool:
        client = self._pool()
        r = await client.delete(f"/v1/voices/{voice_id}", headers=self._headers(False), timeout=20.0)
        return r.status_code < 400

    async def _free_one_custom_voice_slot(self, protect_ids: set[str] | None = None) -> str | None:
        """Delete the oldest non-protected generated/cloned custom voice to free a slot when limit is reached."""
        protect = set(protect_ids or set())
        # Protect preset character voices from wow_presets.json
        try:
            import json, pathlib
            presets_p = pathlib.Path(__file__).resolve().parent.parent / "data" / "presets" / "wow_presets.json"
            if presets_p.exists():
                for p in json.loads(presets_p.read_text(encoding="utf-8")):
                    vid = (p.get("voice_profile") or {}).get("voice_id")
                    if vid:
                        protect.add(vid)
        except Exception:
            pass

        client = self._pool()
        r = await client.get("/v1/voices", headers=self._headers(False), timeout=15.0)
        r.raise_for_status()
        voices = r.json().get("voices", [])
        custom = [v for v in voices if v.get("category") in ("generated", "cloned") and v["voice_id"] not in protect]
        if not custom:
            # If all custom voices are in presets, pick the oldest generated one
            custom = [v for v in voices if v.get("category") in ("generated", "cloned")]
        if not custom:
            return None
        victim = custom[-1]  # oldest / tail of list
        if await self.delete_voice(victim["voice_id"]):
            return victim["name"]
        return None

    async def save_designed_voice(
        self,
        voice_name: str,
        voice_description: str,
        generated_voice_id: str,
    ) -> dict[str, Any]:
        # Idempotent cache: clicking the same preview again returns the saved voice immediately!
        if generated_voice_id in self._saved_design_cache:
            return self._saved_design_cache[generated_voice_id]

        payload = {
            "voice_name": voice_name[:60],
            "voice_description": voice_description[:500],
            "generated_voice_id": generated_voice_id,
        }
        client = self._pool()
        r = await client.post("/v1/text-to-voice", headers=self._headers(True), json=payload, timeout=30.0)
        # Auto-evict an old temporary custom voice if account reached 10/10 custom voice limit!
        if r.status_code >= 400 and "voice_limit_reached" in r.text:
            import asyncio
            for _ in range(3):
                freed = await self._free_one_custom_voice_slot()
                if not freed:
                    break
                await asyncio.sleep(0.8)
                r = await client.post("/v1/text-to-voice", headers=self._headers(True), json=payload, timeout=30.0)
                if r.status_code < 400 or "voice_limit_reached" not in r.text:
                    break

        if r.status_code >= 400:
            # Handle "has already been created" gracefully by looking up the existing voice!
            if "already been created" in r.text:
                voices = await self.list_voices()
                matched = next((v for v in voices if v["name"] == voice_name[:60]), None)
                if not matched and voices:
                    matched = next((v for v in voices if voice_name[:12] in v["name"]), voices[0])
                if matched:
                    res = {"voice_id": matched["voice_id"], "name": matched["name"], "already_existed": True}
                    self._saved_design_cache[generated_voice_id] = res
                    return res
            raise RuntimeError(f"ElevenLabs Save Voice error ({r.status_code}): {r.text[:300]}")
        d = r.json()
        res = {"voice_id": d["voice_id"], "name": d.get("name", voice_name)}
        self._saved_design_cache[generated_voice_id] = res
        return res

    async def clone_voice_ivc(
        self,
        name: str,
        files_list: list[tuple[str, bytes, str]],
        description: str = "",
        remove_background_noise: bool = True,
    ) -> dict[str, Any]:
        """Instant Voice Cloning (POST /v1/voices/add): clone any uploaded audio clip(s) into a permanent custom voice_id."""
        multipart_files = [("files", (fname, data, mime)) for fname, data, mime in files_list]
        form_data = {
            "name": name[:60],
            "remove_background_noise": "true" if remove_background_noise else "false",
        }
        if description:
            form_data["description"] = description[:400]
        async with self._client(60.0) as client:
            r = await client.post(
                "/v1/voices/add",
                headers=self._headers(False),
                files=multipart_files,
                data=form_data,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"ElevenLabs IVC Clone error ({r.status_code}): {r.text[:300]}")
            d = r.json()
            return {"voice_id": d["voice_id"], "name": name}

    async def synthesize_tts(
        self,
        voice_id: str,
        text: str,
        audio_tag: str = "",
        environment_id: str | None = None,
        model_id: str = "eleven_v3",
        speed: float = 1.15,
        creature_mode: bool = False,
        drama: float = 0.88,
        fast_output: bool = False,
    ) -> bytes:
        import re
        def _strip_tags(s: str) -> str:
            return re.sub(r"\s*\[[^\]]+\]\s*", " ", s or "").strip()

        clamped_speed = max(0.7, min(1.2, float(speed)))
        clamped_drama = max(0.0, min(1.0, float(drama)))
        has_zh_input = any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))
        # For Chinese, keep stability >= 0.45 so tones don't drift into weird foreign accent
        stability = max(0.45 if has_zh_input else 0.18, round(0.68 - clamped_drama * 0.23, 2))
        if creature_mode:
            model_id = "eleven_multilingual_v2"
            spoken_text = _strip_tags(text)
            payload: dict[str, Any] = {
                "text": spoken_text,
                "model_id": model_id,
                "voice_settings": {
                    "stability": 0.22,
                    "similarity_boost": 0.96,
                    "style": max(0.85, clamped_drama),
                    "use_speaker_boost": True,
                    "speed": clamped_speed,
                },
            }
        else:
            if model_id == "eleven_v3":
                if audio_tag and not text.lstrip().startswith("["):
                    spoken_text = f"{audio_tag} {text}".strip()
                else:
                    spoken_text = text
            else:
                spoken_text = _strip_tags(text)
            payload = {
                "text": spoken_text,
                "model_id": model_id,
                "voice_settings": {
                    "stability": stability,
                    "similarity_boost": 0.88,
                    "style": clamped_drama,
                    "use_speaker_boost": True,
                    "speed": clamped_speed,
                },
            }
            # Force Mandarin Chinese pronunciation for v3/flash/turbo models when text contains Chinese
            has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in spoken_text)
            if has_zh and model_id in ("eleven_v3", "eleven_flash_v2_5", "eleven_turbo_v2_5"):
                payload["language_code"] = "zh"
        if environment_id:
            payload["audio_effects"] = {"environment_id": environment_id, "send_level": 0.7}

        # Note: eleven_v3 does NOT support optimize_streaming_latency; passing it causes 400 fallback to v2!
        if fast_output:
            params = {"output_format": "mp3_22050_32"}
            if model_id != "eleven_v3":
                params["optimize_streaming_latency"] = "3"
        else:
            params = {}
        client = self._pool()
        r = await client.post(
            f"/v1/text-to-speech/{voice_id}",
            params=params,
            headers=self._headers(True),
            json=payload,
        )
        if r.status_code >= 400 and model_id == "eleven_v3":
            # Fallback to eleven_multilingual_v2 if account tier doesn't enable eleven_v3
            payload["model_id"] = "eleven_multilingual_v2"
            payload["text"] = _strip_tags(text)
            payload.pop("audio_effects", None)
            r = await client.post(
                f"/v1/text-to-speech/{voice_id}",
                params=params,
                headers=self._headers(True),
                json=payload,
            )
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs TTS error ({r.status_code}): {r.text[:300]}")
        return r.content

    async def generate_sfx(
        self,
        prompt: str,
        duration_seconds: float = 3.0,
        prompt_influence: float = 0.5,
    ) -> bytes:
        """Generate non-human creature vocals/sounds (murloc, cat, bear, ooze)."""
        payload = {
            "text": prompt,
            "duration_seconds": max(0.8, min(8.0, duration_seconds)),
            "prompt_influence": prompt_influence,
            "model_id": "eleven_text_to_sound_v2",
        }
        async with self._client(45.0) as client:
            r = await client.post("/v1/sound-generation", headers=self._headers(True), json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"ElevenLabs SFX error ({r.status_code}): {r.text[:300]}")
            return r.content

    def direct_act_gemini_tts(
        self,
        text: str,
        acting_style: str = "auto",
        gender: str = "男",
        emotion_hint: str = "",
        fast: bool = False,
        persona_direction: str = "",
    ) -> bytes:
        """Stage 1 (借演技): Use Gemini 3.8 Flash (or Flash-Lite) TTS driven by character card personality + seven emotions + optional style override."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY for director TTS")
        if self._gemini_tts_client is None or self._gemini_tts_key != api_key:
            self._gemini_tts_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
            self._gemini_tts_key = api_key
        client = self._gemini_tts_client
        if acting_style == "klingon":
            style_prompt = ACTING_DIRECTOR_PROMPTS["klingon"]
            if persona_direction:
                style_prompt += f" 角色情绪与性格：{persona_direction}"
        elif acting_style != "auto" and acting_style in ACTING_DIRECTOR_PROMPTS:
            # Explicit style button + character's own persona flavor
            style_prompt = f"{ACTING_DIRECTOR_PROMPTS[acting_style]} 同时严格保持该角色的人设发声特征：{persona_direction}"
        elif persona_direction:
            # Auto mode: 100% driven by character card's unique personality & seven emotions!
            style_prompt = f"严格按以下角色人设与七情六欲做极具戏剧张力的专业配音演绎（绝不平淡播报）：{persona_direction}"
        else:
            style_prompt = ACTING_DIRECTOR_PROMPTS["auto"]
        if emotion_hint and acting_style != "klingon":
            style_prompt += f"（当前情绪强度：{emotion_hint}）"
        import re
        clean_text = re.sub(r"\[[^\]]+\]", "", text).strip() or text
        has_zh = any("\u4e00" <= ch <= "\u9fff" for ch in clean_text)
        if has_zh and acting_style != "klingon":
            style_prompt = f"【必须使用标准、字正腔圆的中文普通话发音，绝不带任何洋腔或英文口音！】{style_prompt}"
        voice_name = "Kore" if ("女" in (gender or "")) else "Fenrir"
        # Use full gemini-3.8-flash-tts for extreme theatrical acting (hysterical / godfrey_king / epic)
        tts_model = "gemini-3.8-flash-tts" if (not fast or acting_style in ("hysterical", "godfrey_king", "epic")) else "gemini-3.8-flash-lite-tts" if fast else "gemini-3.8-flash-tts"
        interaction = client.interactions.create(
            model=tts_model,
            input=[{
                "type": "user_input",
                "content": [{
                    "type": "text",
                    "text": clean_text,
                    "annotations": [{
                        "type": "speech_metadata",
                        "style": style_prompt,
                    }],
                }],
            }],
            response_format={"type": "audio"},
            generation_config={"speech_config": [{"voice": voice_name}]},
            store=False,
        )
        return base64.b64decode(interaction.output_audio.data)

    @staticmethod
    def apply_hall_reverb(mp3_bytes: bytes, intense_roar: bool = False) -> bytes:
        """Add fantasy cathedral/hall reverb (+ optional gritty roar presence for Godrick/Godfrey)."""
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as fin, \
                 tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as fout:
                fin.write(mp3_bytes)
                fin.flush()
                if intense_roar:
                    # Boost vocal bite (2.6kHz) + subtle gritty compression + grand cathedral reverb
                    af = (
                        "equalizer=f=2600:width_type=o:width=1.4:g=4.5,"
                        "acompressor=threshold=-16dB:ratio=4.5:attack=5:release=60:makeup=3,"
                        "aecho=0.82:0.88:65|135:0.36|0.20,volume=1.18"
                    )
                else:
                    af = "aecho=0.8:0.85:55|110:0.32|0.18,volume=1.1"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", fin.name,
                        "-af", af,
                        "-codec:a", "libmp3lame", "-qscale:a", "3",
                        fout.name,
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=10,
                )
                return open(fout.name, "rb").read()
        except Exception:
            return mp3_bytes

    async def voice_changer_sts(
        self,
        voice_id: str,
        audio_bytes: bytes,
        filename: str = "input.webm",
        mime_type: str = "audio/webm",
        fast_output: bool = False,
    ) -> bytes:
        """Direct Speech-to-Speech preserving exact acting cadence & emotion, using keep-alive pool."""
        client = self._pool()
        files = {"audio": (filename, audio_bytes, mime_type)}
        data = {"model_id": "eleven_multilingual_sts_v2", "remove_background_noise": "false"}
        params = {"output_format": "mp3_22050_32"} if fast_output else {}
        r = await client.post(
            f"/v1/voice-changer/{voice_id}",
            params=params,
            headers=self._headers(False),
            files=files,
            data=data,
            timeout=45.0,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"ElevenLabs STS error ({r.status_code}): {r.text[:300]}")
        return r.content
