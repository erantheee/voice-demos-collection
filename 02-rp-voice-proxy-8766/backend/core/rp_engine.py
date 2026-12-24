from __future__ import annotations

import base64
import json
import os
import random
import re
from typing import Any

import certifi
import httpx
from google import genai

_GENAI_CLIENT: genai.Client | None = None
_GENAI_KEY: str = ""
_DEEPSEEK_CLIENT: httpx.Client | None = None
_DASHSCOPE_CLIENT: httpx.Client | None = None


def _get_genai_client() -> genai.Client:
    global _GENAI_CLIENT, _GENAI_KEY
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    if _GENAI_CLIENT is None or _GENAI_KEY != key:
        _GENAI_CLIENT = genai.Client(api_key=key)
        _GENAI_KEY = key
    return _GENAI_CLIENT


def _call_deepseek_json(system_instruction: str, user_text: str, schema_hint: str, max_tokens: int = 240) -> dict[str, Any]:
    global _DEEPSEEK_CLIENT
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY")
    if _DEEPSEEK_CLIENT is None or _DEEPSEEK_CLIENT.is_closed:
        _DEEPSEEK_CLIENT = httpx.Client(
            base_url="https://api.deepseek.com",
            timeout=httpx.Timeout(18.0, connect=5.0),
            verify=certifi.where(),
        )
    resp = _DEEPSEEK_CLIENT.post(
        "/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": f"{system_instruction}\n\nReturn strict JSON matching: {schema_hint}"},
                {"role": "user", "content": user_text},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
            "max_tokens": max_tokens,
        },
    )
    resp.raise_for_status()
    return json.loads(resp.json()["choices"][0]["message"]["content"])


RP_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "heard_text": {"type": "string"},
        "detected_emotion": {"type": "string"},
        "acting_direction": {"type": "string"},
        "audio_tag": {"type": "string"},
        "rp_line": {"type": "string"},
        "emote": {"type": "string"},
        "inner_meaning": {"type": "string"},
        "sfx_prompt": {"type": "string"},
    },
    "required": ["heard_text", "detected_emotion", "acting_direction", "rp_line", "emote"],
}

CARD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "name_zh": {"type": "string"},
        "title": {"type": "string"},
        "race": {"type": "string"},
        "class_name": {"type": "string"},
        "gender": {"type": "string"},
        "genre": {"type": "string"},
        "personality": {"type": "array", "items": {"type": "string"}},
        "at_a_glance": {"type": "array", "items": {"type": "string"}},
        "catchphrases": {"type": "array", "items": {"type": "string"}},
        "background": {"type": "string"},
        "sheet_stats": {"type": "string"},
        "ideal_voice_cn": {"type": "string"},
        "voice_description": {"type": "string"},
    },
    "required": ["name", "name_zh", "title", "race", "class_name", "gender", "personality", "catchphrases", "background"],
}


def _active_form(card: dict[str, Any]) -> dict[str, Any]:
    forms = card.get("forms") or []
    fid = card.get("active_form_id") or (forms[0]["form_id"] if forms else "humanoid")
    return next((f for f in forms if f.get("form_id") == fid), forms[0] if forms else {"form_id": "humanoid", "name": "Default", "language_mode": "human_speech"})


STATE_REGIME_LABELS: dict[str, tuple[str, str]] = {
    "coc_horror": ("SAN / 理智偏移 (0=清醒冷静, 100=理智崩溃/疯狂)", "sanity erosion & cosmic dread"),
    "coc_secret": ("情感破防度 (0=克制伪装, 100=情绪崩溃/绝望哭腔)", "emotional breakdown & betrayal grief"),
    "dnd_combat": ("HP 危急/疲惫度 (0=满血稳健, 100=濒死重伤喘息)", "combat exhaustion & critical injury"),
    "cyber_vtm": ("异化/压力值 (0=人性清醒, 100=赛博精神病/兽性失控)", "humanity loss & cold dissociation"),
}

STATE_TAG_RULES: dict[str, str] = {
    "none": "",
    "whisper": "DELIVERY OVERRIDE: Whispering / stealthy hushed breath, speaking softly so nearby enemies won't hear. Prefer [whispers] tag.",
    "weak": "DELIVERY OVERRIDE: Weak, breathless, injured, short gasping pauses between phrases.",
    "conceal": "DELIVERY OVERRIDE: Trying hard to sound calm while hiding a secret; subtle nervous hesitation.",
    "burst": "DELIVERY OVERRIDE: High-intensity emotional outburst, shouting, roaring, or manic laughter. Prefer [shouts] or [laughs] tag.",
}


def _build_state_instruction(
    state_regime: str,
    state_level: int,
    state_tag: str,
    scenario_context: str,
) -> str:
    lvl = max(0, min(100, int(state_level)))
    desc_zh, desc_en = STATE_REGIME_LABELS.get(state_regime, STATE_REGIME_LABELS["coc_horror"])
    if lvl <= 25:
        intensity = "STEADY (0-25%): Composed, controlled, normal pacing."
    elif lvl <= 60:
        intensity = "STRAINED (26-60%): Tense, guarded, slight edge or tremor in voice."
    elif lvl <= 85:
        intensity = "FRACTURING (61-85%): Visibly shaken, erratic pacing, breathless or cracking voice."
    else:
        if state_regime == "coc_horror":
            intensity = (
                "CRITICAL SAN=0 BREAKDOWN (86-100%): The character CANNOT finish a coherent, grammatically neat sentence! "
                "Break `rp_line` into fragmented, stuttering phrases interrupted by gasps, ellipses (`……`), repeated words, "
                "manic giggles, or sudden fixation on horror imagery (e.g., '门、门外……不，不是门……它在笑……哈哈……别看！'). "
                "NEVER output a smooth, complete, literary sentence."
            )
        elif state_regime == "coc_secret":
            intensity = (
                "CRITICAL EMOTIONAL COLLAPSE (86-100%): Voice breaking with sobs or suppressed hysteria. "
                "Use broken clauses, choked pauses (`……`), and raw emotional repetition; never sound calm or polished."
            )
        elif state_regime == "dnd_combat":
            intensity = (
                "CRITICAL HP / RAGE (86-100%): Either gasping every 3-4 words from lethal wounds (`……`) "
                "or roaring in short, visceral, primal bursts."
            )
        else:
            intensity = (
                "CRITICAL BREAKDOWN (86-100%): Extreme state! Fragmented, unhinged, trembling, gasping, or manic delivery."
            )

    parts = [f"CURRENT CHARACTER STATE ({desc_en} | {desc_zh}): {lvl}% -> {intensity}"]
    if state_tag in STATE_TAG_RULES and STATE_TAG_RULES[state_tag]:
        parts.append(STATE_TAG_RULES[state_tag])
    if scenario_context.strip():
        parts.append(f"ACTIVE SCENE / MODULE CONTEXT:\n{scenario_context.strip()[:800]}")
    return "\n".join(parts)


def map_state_to_acting(
    state_regime: str,
    state_level: int,
    state_tag: str,
    asr_emotion: str = "",
    intensity: float = 0.0,
) -> dict[str, Any]:
    """Zero-LLM deterministic mapping from (regime, level, tag, asr_emotion, intensity) -> TTS emotion, acting direction, tag & speed."""
    lvl = max(0, min(100, int(state_level)))
    tag = (state_tag or "none").lower()
    amp = max(0.0, min(1.0, float(intensity or 0.0)))
    qwen_emo_map = {
        "angry": "angry", "happy": "happy", "sad": "sad",
        "fearful": "fearful", "fear": "fearful", "disgusted": "disgusted",
        "surprised": "surprised", "surprise": "surprised",
    }
    vocal_emo = qwen_emo_map.get((asr_emotion or "").lower(), "")

    if tag == "whisper":
        emo = vocal_emo or "fearful"
        return {
            "detected_emotion": emo,
            "acting_direction": "压低嗓音、贴耳气声低语，节奏放慢",
            "audio_tag": "[whispers]",
            "speed_mult": 0.90,
        }
    if tag == "weak":
        return {
            "detected_emotion": vocal_emo or "sad",
            "acting_direction": "虚弱气短、带着轻微喘息与停顿",
            "audio_tag": "[pants]",
            "speed_mult": 0.86,
        }
    if tag == "conceal":
        emo = vocal_emo or "fearful"
        return {
            "detected_emotion": emo,
            "acting_direction": "表面克制镇定，语中带犹豫停顿与防备",
            "audio_tag": "[conceal]",
            "speed_mult": 0.94,
        }
    if tag == "burst":
        if vocal_emo:
            emo = vocal_emo
        elif state_regime == "coc_horror" and lvl >= 65:
            emo = "fearful"
        elif state_regime == "coc_secret" and lvl >= 65:
            emo = "sad"
        else:
            emo = "angry"
        return {
            "detected_emotion": emo,
            "acting_direction": "情绪彻底爆发、声调陡然拔高且富有冲击力",
            "audio_tag": "[shouts]",
            "speed_mult": 1.12,
        }

    # tag == "none": blend state level with live vocal emotion + acoustic intensity amplification
    if lvl <= 25:
        res = {"detected_emotion": vocal_emo or "calm", "acting_direction": "平稳克制、自然口语", "audio_tag": "", "speed_mult": 1.0}
    elif lvl <= 60:
        emo = vocal_emo or ("fearful" if state_regime == "coc_horror" else ("sad" if state_regime == "coc_secret" else "angry"))
        res = {"detected_emotion": emo, "acting_direction": "语气紧绷、警觉微颤", "audio_tag": "", "speed_mult": 1.03}
    elif lvl <= 85:
        emo = vocal_emo or ("fearful" if state_regime == "coc_horror" else ("sad" if state_regime == "coc_secret" else "angry"))
        res = {"detected_emotion": emo, "acting_direction": "明显动摇、语速起伏不定且带急促感", "audio_tag": "", "speed_mult": 1.06}
    elif state_regime == "coc_horror":
        res = {"detected_emotion": vocal_emo or "fearful", "acting_direction": "理智崩溃、极度惊恐发颤且语无伦次", "audio_tag": "[shouts]", "speed_mult": 1.10}
    elif state_regime == "coc_secret":
        res = {"detected_emotion": vocal_emo or "sad", "acting_direction": "彻底破防哽咽、声音发抖", "audio_tag": "[sighs]", "speed_mult": 0.92}
    else:
        res = {"detected_emotion": vocal_emo or "angry", "acting_direction": "极限高张力、嘶哑紧迫", "audio_tag": "[shouts]", "speed_mult": 1.10}

    # Amplify vocal emotion when acoustic intensity is high
    if amp >= 0.55 and res["detected_emotion"] in ("angry", "fearful", "surprised"):
        res["audio_tag"] = res["audio_tag"] or "[shouts]"
        res["speed_mult"] = round(min(1.18, res["speed_mult"] + 0.05), 2)
        res["acting_direction"] += "（情绪张力放大）"
    elif amp >= 0.55 and res["detected_emotion"] == "sad":
        res["audio_tag"] = res["audio_tag"] or "[sighs]"
        res["acting_direction"] += "（哽咽情绪放大）"
    return res


def compute_wav_intensity(audio_bytes: bytes) -> float:
    """Compute vocal emotion intensity [0.0..1.0] from 16-bit PCM WAV peak & dynamic variance (<0.5ms)."""
    if not audio_bytes or audio_bytes[:4] != b"RIFF":
        return 0.0
    try:
        import io
        import math
        import struct
        import wave

        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if wf.getsampwidth() != 2:
                return 0.0
            frames = wf.readframes(wf.getnframes())
        n = len(frames) // 2
        if n < 800:
            return 0.0
        samples = struct.unpack(f"<{n}h", frames[: n * 2])
        win = 800  # 50ms windows @ 16kHz
        rms_vals: list[float] = []
        for off in range(0, n - win + 1, win):
            chunk = samples[off : off + win]
            rms_vals.append(math.sqrt(sum(s * s for s in chunk) / win) / 32768.0)
        if not rms_vals:
            return 0.0
        peak = max(rms_vals)
        avg = sum(rms_vals) / len(rms_vals)
        return max(0.0, min(1.0, peak * 3.8 + (peak - avg) * 4.5))
    except Exception:
        return 0.0


def infer_semantic_emotion(text: str, asr_emotion: str = "", intensity: float = 0.0) -> str:
    """Combine utterance text context/punctuation + vocal acoustic intensity + ASR emotion in <0.1ms."""
    t = (text or "").strip()
    raw_emo = (asr_emotion or "").lower().strip()
    amp = float(intensity or 0.0)

    # 1. Strong lexical / contextual cues in what the player actually said
    if any(w in t for w in ("滚", "妈的", "闭嘴", "敢说", "找死", "混蛋", "该死", "医闹", "放屁", "别惹", "去死", "胡说")):
        return "angry"
    if any(w in t for w in ("救命", "害怕", "别过来", "后面有", "不对劲", "快跑", "怪物", "发抖", "死定了", "完了", "有鬼")):
        return "fearful"
    if any(w in t for w in ("？！", "?!", "怎么可能", "卧槽", "真的假的", "天哪", "竟然", "什么鬼")):
        return "surprised"
    if any(w in t for w in ("哈哈", "嘿嘿", "太好了", "搞定", "漂亮", "开心", "成功了", "太棒了")):
        return "happy"
    if any(w in t for w in ("恶心", "真脏", "吐了", "晦气", "下流")):
        return "disgusted"
    if any(w in t for w in ("对不起", "唉", "难过", "可惜", "救不了", "撑不住", "永别", "呜呜")):
        return "sad"

    # 2. Punctuation + vocal volume intensity cues
    if ("！" in t or "!" in t) and amp >= 0.48:
        return "surprised" if ("？" in t or "?" in t) else "angry"

    # 3. Debias Qwen ASR's tendency to label normal calm low-pitched speech as 'sad'
    if raw_emo == "sad" and amp < 0.30:
        return "calm"

    if raw_emo in ("angry", "happy", "sad", "fearful", "fear", "disgusted", "surprised", "surprise"):
        return {"fear": "fearful", "surprise": "surprised"}.get(raw_emo, raw_emo)

    # 4. Loud/intense delivery without explicit emotion label -> urgent/angry or surprised
    if amp >= 0.62:
        return "surprised" if ("？" in t or "?" in t) else "angry"
    return "calm"


def _to_wav_16k(audio_bytes: bytes, audio_mime: str = "audio/wav", denoise_level: int = 35) -> bytes:
    """Convert audio to 16kHz mono WAV via in-memory pipe with continuous 0-100 breath-preserving denoise."""
    lvl = max(0, min(100, int(denoise_level or 0)))
    if audio_bytes[:4] == b"RIFF" and lvl == 0:
        return audio_bytes
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        return audio_bytes
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0"]
    if 1 <= lvl <= 55:
        # Breath-preserving zone: high-pass only (70-180Hz) removes AC/fan/desk rumble without touching 2-8kHz whispers
        hp_freq = 70 + lvl * 2
        cmd += ["-af", f"highpass=f={hp_freq}"]
    elif lvl > 55:
        # Strong denoise zone: 180Hz high-pass + progressive FFT denoise (6dB..22dB)
        nr_db = 6.0 + (lvl - 55) * 0.35
        cmd += ["-af", f"highpass=f=180,afftdn=nr={nr_db:.1f}:nf=-30"]
    cmd += ["-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"]
    proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, timeout=6)
    return proc.stdout if (proc.returncode == 0 and proc.stdout[:4] == b"RIFF") else audio_bytes


def _is_silent_wav(audio_bytes: bytes, threshold: float = 0.0015) -> bool:
    """Reject near-silent 16-bit PCM WAV frames (e.g. CoreS3 room noise) before ASR to prevent hallucinations."""
    if not audio_bytes or audio_bytes[:4] != b"RIFF":
        return False
    try:
        import io
        import math
        import struct
        import wave

        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if wf.getsampwidth() != 2:
                return False
            frames = wf.readframes(wf.getnframes())
        n = len(frames) // 2
        if n < 800:  # <50ms at 16kHz
            return True
        samples = struct.unpack(f"<{n}h", frames[: n * 2])
        rms = math.sqrt(sum(s * s for s in samples) / n) / 32768.0
        return rms < threshold
    except Exception:
        return False


def transcribe_qwen_asr(audio_bytes: bytes, audio_mime: str = "audio/wav") -> tuple[str, str]:
    """Transcribe audio via Alibaba DashScope qwen3-asr-flash (~600ms, supports long speech + returns emotion)."""
    global _DASHSCOPE_CLIENT
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing DASHSCOPE_API_KEY")
    wav_bytes = _to_wav_16k(audio_bytes, audio_mime)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    data_url = f"data:audio/wav;base64,{b64}"

    if _DASHSCOPE_CLIENT is None or _DASHSCOPE_CLIENT.is_closed:
        _DASHSCOPE_CLIENT = httpx.Client(
            base_url="https://dashscope.aliyuncs.com",
            timeout=httpx.Timeout(20.0, connect=5.0),
            verify=certifi.where(),
        )
    resp = _DASHSCOPE_CLIENT.post(
        "/api/v1/services/aigc/multimodal-generation/generation",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": "qwen3-asr-flash",
            "input": {"messages": [{"role": "user", "content": [{"audio": data_url}]}]},
            "parameters": {"asr_options": {"enable_itn": True}},
        },
    )
    resp.raise_for_status()
    data = resp.json()
    msg = (data.get("output") or {}).get("choices", [{}])[0].get("message") or {}
    content = msg.get("content") or []
    text = ""
    if isinstance(content, list) and content:
        text = str(content[0].get("text") or "").strip()
    elif isinstance(content, str):
        text = content.strip()
    emotion = "neutral"
    for ann in msg.get("annotations") or []:
        if isinstance(ann, dict) and ann.get("emotion"):
            emotion = str(ann["emotion"]).lower()
            break
    return text, emotion


def transcribe_audio_only(audio_bytes: bytes, audio_mime: str = "audio/webm") -> tuple[str, str]:
    """Fast cloud ASR: prefers DashScope qwen3-asr-flash (~600ms + emotion), falls back to Gemini."""
    if os.getenv("DASHSCOPE_API_KEY", "").strip():
        try:
            return transcribe_qwen_asr(audio_bytes, audio_mime)
        except Exception:
            pass
    clean_mime = (audio_mime or "audio/webm").split(";")[0].strip()
    b64 = base64.b64encode(audio_bytes).decode("ascii")
    client = _get_genai_client()
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        system_instruction=(
            "你是精准的中文语音听写器。说话人默认说【简体中文普通话】（仅当对方明确说整句英文时才输出英文）。\n"
            "严格禁止把模糊发音或底噪幻听成韩语、日语、越南语、俄语、阿拉伯语或其他陌生语种。\n"
            "只输出听到的原话文本，不加引号和解释；如果只有静音、呼吸声或无法听清的杂音，直接输出空字符串。"
        ),
        input=[
            {"type": "text", "text": "请逐字听写这段简体中文语音："},
            {"type": "audio", "data": b64, "mime_type": clean_mime},
        ],
        generation_config={"thinking_level": "minimal", "max_output_tokens": 512},
        store=False,
    )
    return (interaction.output_text or "").strip().strip('"').strip("'"), "neutral"


_QUESTION_HINT_RE = re.compile(r"[?？]|(吗|呢|么|几|什么|谁|哪|怎么|为啥|为什么|是不是|对不对|有没有|可不可以|行不行|能不能)[\s。，！!？?]*$")


def validate_rewrite_guard(heard_text: str, rp_line: str, state_level: int = 0) -> tuple[bool, str]:
    """Programmatic anti-reply & anti-overact guardrail for dialect rewrites."""
    src = (heard_text or "").strip()
    dst = (rp_line or "").strip()
    if not src or not dst:
        return True, ""

    # 1. Preserve all numbers (dates, dice rolls, counts, times)
    src_nums = re.findall(r"\d+", src)
    for num in src_nums:
        if num not in dst:
            return False, f"丢失原话数字({num})"

    # 2. Question must remain a question (catches AI answering instead of restating)
    src_is_q = bool(_QUESTION_HINT_RE.search(src))
    dst_is_q = bool(_QUESTION_HINT_RE.search(dst)) or ("?" in dst) or ("？" in dst)
    if src_is_q and not dst_is_q:
        return False, "原话是问句但改写失去了疑问语气(疑似回答)"

    # 3. Length inflation check (strip punctuation/spaces to avoid penalizing SAN=0 ellipses)
    src_clean = re.sub(r"[\s，。！？、…,.!?;:：；—\-~\"'“”‘’]+", "", src)
    dst_clean = re.sub(r"[\s，。！？、…,.!?;:：；—\-~\"'“”‘’]+", "", dst)
    max_ratio = 2.0 if int(state_level) >= 86 else 1.55
    if len(src_clean) >= 4 and len(dst_clean) > max(int(len(src_clean) * max_ratio), len(src_clean) + 10):
        return False, f"字数膨胀过度({len(src_clean)}->{len(dst_clean)}字)"

    return True, ""


def rewrite_in_character(
    card: dict[str, Any],
    text_input: str | None = None,
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/webm",
    lore_text: str = "",
    fast_live: bool = False,
    acted_verbatim: bool = False,
    state_regime: str = "coc_horror",
    state_level: int = 0,
    state_tag: str = "none",
    scenario_context: str = "",
    conversation_history: str = "",
) -> dict[str, Any]:
    """Listen (if audio) + rewrite plain speech (or preserve verbatim + inject acting) into first-person RP."""
    meta = card.get("meta") or {}
    form = _active_form(card)
    lang_mode = form.get("language_mode", "human_speech")
    creature_type = form.get("creature_type", "")

    mode_rules = {
        "human_speech": (
            "在保持说话人原意和句型完全不变的前提下，只微调口癖和语气，使其贴合角色人设（保持同一语种：中文输入必须输出地道现代汉语口语）。\n"
            "严格遵守以下 3 条红线：\n"
            "1) 现代汉语语序：严禁英文翻译腔和倒装（禁止出现“……，我的朋友”、“噢，老天”、“以……之名”等译制片腔），必须像真人在语音里脱口而出。\n"
            "2) 禁止过度加戏：严禁脑补原话里没有的新剧情、新物品、新动作，严禁硬塞冷僻黑话（如“洛阿神灵”等没几个人懂的词）。输出字数控制在原话的 0.8~1.3 倍。\n"
            "3) 绝不回答原话：如果原话是问句，输出必须是同一意思的问句；如果是报数/指令，就还是报数/指令。"
        ),
        "non_human_strict": (
            f"STRICT NON-HUMAN FORM ({creature_type or 'beast'}): NEVER output human words in `rp_line`! "
            "Output ONLY expressive animal/creature vocalizations (e.g. feline hiss/growl/purr/yowl like 'Hssss—! Mrrrow!!'), "
            "put a vivid `/e` physical action in `emote`, put the translated intent in `inner_meaning`, "
            "and write a concise English sound-effect prompt in `sfx_prompt` (e.g. 'panicked panther hiss and defensive growl')."
        ),
        "creature_tongue": (
            "Translate the user's meaning into high-energy, bubbly amphibious creature syllables "
            "(e.g. 'Mrgl-rgl! Glub-blub-raah!'), put a vivid `/e` action in `emote`, and put the translation in `inner_meaning`."
        ),
        "alien_guttural": (
            "Translate the user's meaning into fierce, guttural sci-fi warrior speech with harsh K/Q/Gh/Th consonants and glottal stops "
            "(e.g. \"Kha'vor! Q'thal grakh-tor!\"), put a vivid `/e` action in `emote`, and put the translation in `inner_meaning`."
        ),
    }

    if acted_verbatim and lang_mode == "human_speech":
        lang_rule_text = (
            "ACTED VERBATIM MODE (CLUE-SAFE): Keep `rp_line` WORD-FOR-WORD identical to `heard_text` (or the user's input text). "
            "DO NOT alter, paraphrase, add, or drop any words, numbers, or names. "
            "Your ONLY job is to infer the exact `detected_emotion`, `acting_direction`, `audio_tag`, and subtle `/e` `emote` "
            "matching the character's current state and scene context."
        )
    else:
        lang_rule_text = mode_rules.get(lang_mode, mode_rules["human_speech"])

    state_block = _build_state_instruction(state_regime, state_level, state_tag, scenario_context)

    system_instruction = (
        "你是一个【纯第一人称台词转述器】，不是聊天机器人，绝对禁止回答或回应说话人！\n"
        "铁律：用户说什么意思，你就用角色口吻把那个意思转述出来。问句必须还是问句，祈使句还是祈使句。\n"
        "正反例参考：\n"
        "  输入：\"门外有几个人？\" -> 正确输出：\"嘿，外面到底有几号人？\" | 严禁输出：\"门外大概有三个人。\"\n"
        "  输入：\"你叫什么名字？\" -> 正确输出：\"报上你的名号，老兄。\" | 严禁输出：\"我叫祖尔卡。\"\n\n"
        f"角色：{meta.get('name_zh') or meta.get('name', 'Traveler')}（{meta.get('title', '')}）\n"
        f"性格：{', '.join(meta.get('personality') or [])}\n"
        + (f"车卡数值/技能：{meta.get('sheet_stats')}\n" if meta.get('sheet_stats') else "")
        + f"常用口癖（最多顺带用1个，不合适就不用）：{', '.join(meta.get('catchphrases') or [])}\n"
        f"当前形态：{form.get('name', 'Default')} | 规则：{form.get('rule_note', '')}\n\n"
        f"{state_block}\n\n"
        f"语言转换规则：\n{lang_rule_text}\n\n"
        "`detected_emotion` 只能选其一: angry, happy, sad, fearful, disgusted, surprised, calm。\n"
        "`acting_direction` 用简短中文或英文写明语气演法（<=18字）。\n"
        "`audio_tag` 填 [shouts]、[whispers]、[laughs]、[sighs] 或空字符串。\n"
    )
    if lore_text.strip():
        system_instruction += f"\nWORLD LORE GUIDELINES (use only if directly relevant, do NOT force obscure jargon):\n{lore_text.strip()[:2000]}\n"
    if conversation_history.strip():
        system_instruction += f"\nRECENT LIVE DIALOGUE MEMORY (use for emotional continuity, NEVER reply to it):\n{conversation_history.strip()[:1200]}\n"

    # Reject near-silent WAV (e.g. CoreS3 desk noise) before ASR to avoid hallucinations
    if audio_bytes and _is_silent_wav(audio_bytes):
        return {
            "heard_text": "",
            "detected_emotion": "calm",
            "acting_direction": "",
            "audio_tag": "",
            "rp_line": "",
            "emote": "",
            "inner_meaning": "",
            "sfx_prompt": "",
            "language_mode": lang_mode,
            "active_form_name": form.get("name", "Default"),
            "fast_path": False,
            "guard_fallback": False,
            "guard_reason": "",
        }

    # If DashScope Qwen ASR is configured, transcribe audio first (~600ms, long-speech accurate + emotion)
    # and then run pure-text style transfer (prevents multimodal chat-reply hallucinations & long-audio errors!)
    qwen_asr_emotion = ""
    if audio_bytes and os.getenv("DASHSCOPE_API_KEY", "").strip():
        try:
            heard_qwen, qwen_asr_emotion = transcribe_qwen_asr(audio_bytes, audio_mime)
            if not heard_qwen.strip():
                return {
                    "heard_text": "",
                    "detected_emotion": "calm",
                    "acting_direction": "",
                    "audio_tag": "",
                    "rp_line": "",
                    "emote": "",
                    "inner_meaning": "",
                    "sfx_prompt": "",
                    "language_mode": lang_mode,
                    "active_form_name": form.get("name", "Default"),
                    "fast_path": False,
                    "guard_fallback": False,
                    "guard_reason": "",
                }
            text_input = heard_qwen
            audio_bytes = None
        except Exception:
            pass

    if audio_bytes:
        clean_mime = (audio_mime or "audio/webm").split(";")[0].strip()
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        user_payload: Any = [
            {
                "type": "text",
                "text": (
                    "听取这段【简体中文普通话】语音（除非对方明显说整句英文，否则严禁识别成韩语/日语/俄语等陌生语种）。"
                    "按第一人称角色转述原话，绝不回答说话人；如果只有静音或底噪，将 heard_text 和 rp_line 均设为空字符串。"
                ),
            },
            {"type": "audio", "data": b64, "mime_type": clean_mime},
        ]
    else:
        user_payload = f"[SOURCE_TEXT_TO_RESTATE]: {text_input or ''}\n[TASK]: Restate [SOURCE_TEXT_TO_RESTATE] as the character without answering it or inventing extra plot."

    result: dict[str, Any] | None = None
    # Text-only fast path: DeepSeek if configured
    if not audio_bytes and os.getenv("DEEPSEEK_API_KEY", "").strip():
        schema_hint = (
            '{"heard_text":"original","detected_emotion":"angry|happy|sad|fearful|disgusted|surprised|calm",'
            '"acting_direction":"short direction","audio_tag":"[shouts]","rp_line":"in-character line",'
            '"emote":"/e action","inner_meaning":"","sfx_prompt":""}'
        )
        try:
            result = _call_deepseek_json(
                system_instruction=system_instruction,
                user_text=str(user_payload),
                schema_hint=schema_hint,
                max_tokens=260 if fast_live else 512,
            )
        except Exception:
            result = None

    if result is None:
        client = _get_genai_client()
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=system_instruction,
            input=user_payload,
            generation_config={
                "thinking_level": "minimal",
                "max_output_tokens": 260 if fast_live else 512,
            },
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RP_OUTPUT_SCHEMA,
            },
            store=False,
        )
        result = json.loads(interaction.output_text)

    result.setdefault("heard_text", text_input or "")
    result.setdefault("detected_emotion", "calm")
    result.setdefault("acting_direction", "")
    result.setdefault("audio_tag", "")
    result.setdefault("emote", f"/e {meta.get('name_zh') or meta.get('name', 'Character')} speaks.")
    result.setdefault("inner_meaning", "")
    result.setdefault("sfx_prompt", "")
    result["language_mode"] = lang_mode
    result["active_form_name"] = form.get("name", "Default")
    result["fast_path"] = False
    result["guard_fallback"] = False
    result["guard_reason"] = ""

    # Programmatic guardrail on human_speech dialect rewrites
    if not acted_verbatim and lang_mode == "human_speech":
        ok_guard, reason = validate_rewrite_guard(result.get("heard_text", ""), result.get("rp_line", ""), state_level)
        if not ok_guard:
            mapped = map_state_to_acting(state_regime, state_level, state_tag)
            result["rp_line"] = result.get("heard_text", "") or text_input or ""
            result["detected_emotion"] = mapped["detected_emotion"]
            result["acting_direction"] = mapped["acting_direction"]
            result["audio_tag"] = mapped["audio_tag"]
            result["guard_fallback"] = True
            result["guard_reason"] = reason

    return result


def _card_dict_from_data(data: dict[str, Any], ideal_voice: str = "") -> dict[str, Any]:
    gender = (data.get("gender") or "male").lower()
    is_female = any(k in gender for k in ("female", "女", "she"))
    mm_voice = "mm:female-yujie" if is_female else "mm:male-qn-badao"
    gem_voice = "Kore" if is_female else "Fenrir"
    el_voice = "EXAVITQu4vr4xnSDxMaL" if is_female else "N2lVS1w4EtoT3dr4eOWO"

    avatar_choices = ["mystic", "shifter", "tinker", "vanguard", "cyber"]
    return {
        "card_id": f"custom_{random.randint(10000, 99999)}",
        "meta": {
            "name": data.get("name", "Traveler"),
            "name_zh": data.get("name_zh") or data.get("name", "旅者"),
            "title": data.get("title", "Wanderer"),
            "race": data.get("race", "Human"),
            "class_name": data.get("class_name", "Adventurer"),
            "gender": "female" if is_female else "male",
            "genre": data.get("genre", "fantasy"),
            "avatar_key": random.choice(avatar_choices),
            "accent_color": "#f97316",
            "personality": data.get("personality") or ["机敏", "幽默"],
            "at_a_glance": data.get("at_a_glance") or [],
            "catchphrases": data.get("catchphrases") or [],
            "background": data.get("background", ""),
            "sheet_stats": data.get("sheet_stats", ""),
        },
        "voice_profile": {
            "minimax_voice_id": mm_voice,
            "gemini_voice": gem_voice,
            "elevenlabs_voice_id": el_voice,
            "ideal_voice_cn": ideal_voice.strip() or data.get("ideal_voice_cn", ""),
            "voice_description": data.get("voice_description", ""),
        },
        "active_form_id": "humanoid",
        "forms": [
            {
                "form_id": "humanoid",
                "name": "默认形态 / Default",
                "language_mode": "human_speech",
                "rule_note": "贴合人设的第一人称台词",
            }
        ],
    }


def _build_card_from_llm(sys_msg: str, user_msg: str, ideal_voice: str = "") -> dict[str, Any]:
    data: dict[str, Any] | None = None
    if os.getenv("DEEPSEEK_API_KEY", "").strip() and not os.getenv("GEMINI_API_KEY", "").strip():
        data = _call_deepseek_json(sys_msg, user_msg, json.dumps(CARD_SCHEMA["properties"]), max_tokens=1200)
    else:
        client = _get_genai_client()
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=sys_msg,
            input=user_msg,
            generation_config={"thinking_level": "minimal", "max_output_tokens": 1200},
            response_format={"type": "text", "mime_type": "application/json", "schema": CARD_SCHEMA},
            store=False,
        )
        data = json.loads(interaction.output_text)
    return _card_dict_from_data(data, ideal_voice)


def roll_character_card(idea: str = "", ideal_voice: str = "", ui_lang: str = "zh") -> dict[str, Any]:
    """Generate an original tabletop/gaming character card (no copyrighted IPs)."""
    archetypes = [
        "grumpy tavern alchemist",
        "overdramatic rookie paladin",
        "sarcastic deep-space mechanic",
        "sleepy swamp fortune-teller",
        "chaotic clockwork bard",
        "stoic wasteland sniper",
    ]
    prompt_idea = idea.strip() or f"Create a memorable, original character inspired by: {random.choice(archetypes)}"
    voice_hint = f"\nUser's ideal voice description: {ideal_voice.strip()}" if ideal_voice.strip() else ""
    sys_msg = (
        "You create original, copyright-free tabletop/gaming RP character cards. "
        "Never use copyrighted franchise names (no WoW, Elden Ring, Star Wars, etc.). "
        f"Write descriptions primarily in {'Chinese' if ui_lang == 'zh' else 'English'}, while filling both `name` and `name_zh`."
    )
    return _build_card_from_llm(sys_msg, f"Idea: {prompt_idea}{voice_hint}", ideal_voice)


_SHEET_STOP_MARKERS = (
    "快速参考规则",
    "理智参考规则",
    "技能成长表",
    "现代物价参考表",
    "1920年代物价参考表",
    "疯狂发作—即时症状",
    "更新日志",
    "史前版本",
    "序号,职业,,信用评级",
)


def _preclean_sheet_text(raw_text: str) -> str:
    """Strip CSV/XLSX empty-cell noise and CoC/D&D rulebook reference appendices before LLM parsing."""
    lines = (raw_text or "").splitlines()
    kept: list[str] = []
    st_lines: list[str] = []
    in_appendix = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if any(m in stripped for m in _SHEET_STOP_MARKERS):
            in_appendix = True
            continue
        compact = re.sub(r"[,\t]{2,}", " | ", stripped).strip(" |,\t")
        if not compact:
            continue
        if compact.startswith(".st "):
            if len(st_lines) < 1:
                st_lines.append(compact)
            continue
        if in_appendix:
            continue
        if re.match(r"^(189\d|19\d\d|20[0-2]\d)\s*[,|\t]", compact):
            continue
        kept.append(compact)
        if sum(len(x) for x in kept) > 3600:
            break

    if st_lines:
        kept.append("DICE_ST: " + st_lines[0][:500])
    return "\n".join(kept)[:4000]


def parse_character_sheet(raw_text: str, ui_lang: str = "zh") -> dict[str, Any]:
    """Parse any pasted TRPG/RP character sheet text or JSON into a structured Avatar Card."""
    cleaned = _preclean_sheet_text(raw_text)
    sys_msg = (
        "You extract a clean, structured RP character card from raw pasted player character sheets "
        "(CoC, D&D, DiceQQ, D&D Beyond, or plain text bios). Preserve the character's exact name, traits, "
        "backstory, flaws, high-skill contrasts (e.g. high combat/intimidation on a doctor), and speech style. "
        "Put all numeric attributes, HP/SAN/MP/AC, top skills with values, and key weapons/items concisely into `sheet_stats`. "
        "Infer an appropriate voice description. "
        f"Write descriptions primarily in {'Chinese' if ui_lang == 'zh' else 'English'}, while filling both `name` and `name_zh`."
    )
    return _build_card_from_llm(sys_msg, f"RAW CHARACTER SHEET:\n{cleaned}")


def _extract_office_xml_text(raw_bytes: bytes, ext: str) -> str:
    import io
    import xml.etree.ElementTree as ET
    import zipfile

    buf = io.BytesIO(raw_bytes)
    with zipfile.ZipFile(buf) as zf:
        names = set(zf.namelist())
        if ext == ".docx":
            if "word/document.xml" not in names:
                return ""
            root = ET.fromstring(zf.read("word/document.xml"))
            return "\n".join(txt.strip() for txt in root.itertext() if txt.strip())

        # .xlsx: resolve sharedStrings + read sheet1/sheet2 row-by-row so numeric stats/skills are preserved
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    shared_strings.append(
                        "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                    )

        # Prefer sheet2 ("简化卡/骰娘导入" in standard CoC templates) and sheet1 ("人物卡")
        sheet_candidates = [n for n in ("xl/worksheets/sheet2.xml", "xl/worksheets/sheet1.xml") if n in names]
        if not sheet_candidates:
            sheet_candidates = sorted(n for n in names if n.startswith("xl/worksheets/") and n.endswith(".xml"))[:2]

        rows_out: list[str] = []
        for s_name in sheet_candidates:
            s_root = ET.fromstring(zf.read(s_name))
            for row in s_root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                vals: list[str] = []
                for cell in row:
                    ctype = cell.attrib.get("t", "")
                    v_el = next((x for x in cell if x.tag.endswith("}v") or x.tag == "v"), None)
                    is_el = next((x for x in cell if x.tag.endswith("}is") or x.tag == "is"), None)
                    val = ""
                    if ctype == "s" and v_el is not None and v_el.text:
                        idx = int(v_el.text)
                        val = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(x.text or "" for x in is_el.iter() if x.tag.endswith("}t") or x.tag == "t")
                    elif v_el is not None and v_el.text is not None:
                        val = v_el.text
                    val = re.sub(r"\s+", " ", val).strip()
                    if val and val not in ("0", "——", "☐"):
                        vals.append(val)
                if vals:
                    rows_out.append(" | ".join(vals))
        return "\n".join(rows_out)


def parse_character_sheet_file(
    raw_bytes: bytes,
    filename: str = "sheet.txt",
    content_type: str = "",
    ui_lang: str = "zh",
) -> dict[str, Any]:
    """Parse an uploaded character sheet file (.txt, .md, .json, .csv, .docx, .xlsx, .pdf, or image)."""
    ext = os.path.splitext(filename.lower())[1]
    if ext in (".docx", ".xlsx"):
        text = _extract_office_xml_text(raw_bytes, ext)
        return parse_character_sheet(text, ui_lang)

    if ext in (".pdf", ".png", ".jpg", ".jpeg", ".webp") or content_type.startswith(("image/", "application/pdf")):
        mime = content_type or ("application/pdf" if ext == ".pdf" else f"image/{ext.lstrip('.') or 'png'}")
        part_type = "document" if mime == "application/pdf" or ext == ".pdf" else "image"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        sys_msg = (
            "You extract a clean, structured RP character card from an uploaded character sheet file or screenshot "
            "(CoC, D&D, DiceQQ, etc.). Preserve the character's exact name, traits, backstory (concise, <= 120 chars), and speech style. "
            f"Write descriptions primarily in {'Chinese' if ui_lang == 'zh' else 'English'}, while filling both `name` and `name_zh`."
        )
        client = _get_genai_client()
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=sys_msg,
            input=[
                {"type": "text", "text": "Extract the character sheet into the JSON schema."},
                {"type": part_type, "data": b64, "mime_type": mime},
            ],
            generation_config={"thinking_level": "minimal", "max_output_tokens": 1200},
            response_format={"type": "text", "mime_type": "application/json", "schema": CARD_SCHEMA},
            store=False,
        )
        data = json.loads(interaction.output_text)
        return _card_dict_from_data(data)

    # Plain text / markdown / JSON / CSV (UTF-8 with GBK fallback)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("gbk", errors="ignore")
    return parse_character_sheet(text, ui_lang)
