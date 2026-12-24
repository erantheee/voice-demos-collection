from __future__ import annotations
import base64
import json
import os
import pathlib
import random
from typing import Any

import certifi
import httpx
from google import genai

LORE_BIBLE_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "lore" / "azeroth_rp_bible.md"
_LORE_BIBLE_CACHE: tuple[float, str] | None = None
_DS_CLIENT: httpx.Client | None = None


def _get_ds_client() -> httpx.Client:
    global _DS_CLIENT
    if _DS_CLIENT is None or _DS_CLIENT.is_closed:
        _DS_CLIENT = httpx.Client(
            base_url="https://api.deepseek.com",
            verify=certifi.where(),
            timeout=20.0,
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12),
        )
    return _DS_CLIENT


def _call_deepseek_json(system_instruction: str, user_text: str, schema_hint: str, max_tokens: int = 240) -> dict[str, Any]:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY_MISSING")
    r = _get_ds_client().post(
        "/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": f"{system_instruction}\n\n请严格只输出合法 JSON 对象，字段格式：\n{schema_hint}"},
                {"role": "user", "content": user_text},
            ],
            "response_format": {"type": "json_object"},
            "max_tokens": max_tokens,
            "temperature": 0.75,
        },
    )
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def _load_lore_bible() -> str:
    global _LORE_BIBLE_CACHE
    if not LORE_BIBLE_PATH.exists():
        return ""
    mtime = LORE_BIBLE_PATH.stat().st_mtime
    if _LORE_BIBLE_CACHE and _LORE_BIBLE_CACHE[0] == mtime:
        return _LORE_BIBLE_CACHE[1]
    text = LORE_BIBLE_PATH.read_text(encoding="utf-8")
    _LORE_BIBLE_CACHE = (mtime, text)
    return text


_GENAI_CLIENT: genai.Client | None = None
_GENAI_KEY_CACHED: str = ""


def _get_client() -> genai.Client:
    global _GENAI_CLIENT, _GENAI_KEY_CACHED
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")
    if _GENAI_CLIENT is None or _GENAI_KEY_CACHED != api_key:
        _GENAI_CLIENT = genai.Client(api_key=api_key)
        _GENAI_KEY_CACHED = api_key
    return _GENAI_CLIENT


CARD_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "title": {"type": "string"},
        "race": {"type": "string"},
        "race_key": {"type": "string", "description": "One of: troll, night_elf, undead, orc, dwarf, human, blood_elf, tauren, goblin, murloc, ooze, beast, other"},
        "class_name": {"type": "string"},
        "gender": {"type": "string"},
        "faction": {"type": "string"},
        "personality": {"type": "array", "items": {"type": "string"}},
        "at_a_glance": {"type": "array", "items": {"type": "string"}},
        "backstory": {"type": "string"},
        "rp_hook": {"type": "string"},
        "speech_traits": {
            "type": "object",
            "properties": {
                "accent_markers": {"type": "array", "items": {"type": "string"}},
                "sentence_ending": {"type": "string"},
                "interjections": {"type": "array", "items": {"type": "string"}},
                "forbidden_words": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["accent_markers", "sentence_ending", "interjections", "forbidden_words"],
        },
        "voice_suggestion_cn": {"type": "string", "description": "给用户的中文声线建议（1-2句话）"},
        "forms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "form_id": {"type": "string"},
                    "name": {"type": "string"},
                    "language_mode": {"type": "string", "enum": ["human_speech", "creature_tts", "klingon_speech", "non_human_strict", "telepathy_or_comedy"]},
                    "voice_description": {"type": "string", "description": "Detailed English voice design prompt (30-150 words) for ElevenLabs eleven_ttv_v3"},
                    "sfx_hint": {"type": ["string", "null"], "description": "English SFX style hint if non_human_strict"},
                    "audio_effect_env": {"type": ["string", "null"]},
                },
                "required": ["form_id", "name", "language_mode", "voice_description"],
            },
        },
    },
    "required": [
        "name", "title", "race", "race_key", "class_name", "gender", "faction",
        "personality", "at_a_glance", "backstory", "rp_hook", "speech_traits",
        "voice_suggestion_cn", "forms",
    ],
}


import random

RANDOM_ROLL_SEEDS = [
    "一只神经质但自封河岸之王的艾尔文森林鱼人斥候（纯鱼人语，不讲人话）",
    "一位在灰谷守林数百年的暗夜精灵德鲁伊（必须包含人形、猎豹猫德禁人话、巨熊禁人话三种形态）",
    "一团从幽暗城皇家药剂师协会试管里溜出来的贪吃荧光绿软泥怪（纯冒泡粘液声，不讲人话）",
    "一位爱拿邦桑迪开玩笑、讲义气的暗矛巨魔暗影猎手",
    "一位嘴硬心软、每天念叨啤酒和胡子的铁炉堡矮人火枪手",
    "一位冷幽默且总想找活人试药的被遗忘者亡灵药剂师",
    "一位极度臭美、看不起凡人的银月城血精灵奥术法师",
    "一位声音洪亮、热爱诗歌和自然却恐高的雷霆崖牛头人萨满",
    "一只混迹暴风城法师塔、高冷毒舌的橘猫魔宠（纯猫叫禁人话形态 + 整活毒舌形态）",
    "一位满脑子金币和爆炸物、语速飞快的科赞地精工程师",
]


def roll_trp3_card(idea: str = "", player_tier: str = "newbie", ideal_voice: str = "") -> dict[str, Any]:
    """Roll a random (or idea-guided) WoW TRP3 character card."""
    prompt_idea = idea.strip() if idea and idea.strip() else random.choice(RANDOM_ROLL_SEEDS)
    return generate_trp3_card(prompt_idea, player_tier, ideal_voice=ideal_voice)


def complete_partial_card(partial: dict[str, Any], player_tier: str = "newbie") -> dict[str, Any]:
    """Take user's hand-written partial TRP3 fields and let AI fill only missing details + voice prompt."""
    ideal_voice = str(partial.get("ideal_voice_cn") or "").strip()
    idea = (
        "请严格保留用户已经自己填写的所有设定字段，不要篡改用户写的内容，只帮用户补全空白字段、"
        "润色口癖/第一眼印象，并生成适合 ElevenLabs 的英文 voice_description 与形态列表：\n"
        f"{json.dumps(partial, ensure_ascii=False)}"
    )
    return generate_trp3_card(idea, player_tier, ideal_voice=ideal_voice)


def _match_minimax_voice_from_desc(ideal_voice: str, gender: str = "", race_key: str = "") -> str | None:
    """When user explicitly describes their ideal voice, auto-bind the closest MiniMax Chinese voice_id."""
    v = (ideal_voice or "").strip()
    if not v:
        return None
    is_female = any(k in (v + gender) for k in ("女", "御姐", "少女", "萝莉", "姐姐", "妹妹", "female"))
    if is_female:
        if any(k in v for k in ("少女", "可爱", "活泼", "俏皮", "清脆", "萝莉", "灵动")):
            return "mm:female-shaonv"
        return "mm:female-yujie"
    if any(k in v for k in ("低沉", "反派", "阴森", "沙哑", "邪恶", "亡灵", "老者", "沧桑")):
        return "mm:audiobook_male_2"
    if any(k in v for k in ("厚重", "国王", "领袖", "沉稳", "威严", "大叔", "磁性")):
        return "mm:Chinese (Mandarin)_Reliable_Executive"
    if any(k in v for k in ("霸道", "粗犷", "咆哮", "狂野", "豪迈", "暴躁", "战将")):
        return "mm:male-qn-badao"
    if any(k in v for k in ("嘴贫", "滑头", "尖细", "不羁", "地精", "痞", "神经质", "语速快")):
        return "mm:Chinese (Mandarin)_Unrestrained_Young_Man"
    if any(k in v for k in ("冷峻", "隐忍", "苦大仇深", "压抑", "忧郁", "疲惫", "冰冷")):
        return "mm:lengdan_xiongzhang"
    if any(k in v for k in ("清朗", "少年", "年轻", "阳光", "骑士")):
        return "mm:male-qn-jingying"
    return None


def generate_trp3_card(idea: str, player_tier: str = "newbie", ideal_voice: str = "") -> dict[str, Any]:
    """Generate a WoW TRP3-style character card from a brief user idea + optional ideal voice description."""
    client = _get_client()

    tier_rule = {
        "veteran": "用户是资深魔兽RP玩家：设定必须严谨考究、贴合艾泽拉斯正史与金色平原/Moon Guard RP服习惯；若为德鲁伊必须包含人形+动物形态，动物形态 language_mode 必须是 non_human_strict（禁人话）。",
        "experience": "用户是体验派玩家（兼顾新手代入与短剧整活乐趣）：请帮他自动补全地道、有画面感且带戏剧张力的魔兽种族部族、口癖、背景与At a Glance第一眼印象；德鲁伊动物形态设为 non_human_strict，鱼人/猫/软泥等非人生物可同时附带一个整活半人话形态(telepathy_or_comedy)供切换。",
    }.get(player_tier, "")

    lore_bible = _load_lore_bible()
    system_instruction = (
        "你是魔兽世界 RP 服（金色平原 / TRP3）资深角色卡架构师与声线导演。"
        "根据用户短短一句话想法，一次性生成完整、极具短剧张力和画面感的 TRP3 角色小卡 JSON。\n"
        f"=== 艾泽拉斯 RP 世界观与正史设定集 ===\n{lore_bible}\n=== 设定集结束 ===\n"
        f"{tier_rule}\n"
        "关键规则：\n"
        "1. 如果是德鲁伊，forms 必须包含人形(human_speech) + 至少猎豹/巨熊形态(non_human_strict)，还可附带翡翠心灵传音(telepathy_or_comedy, audio_effect_env='hall')。\n"
        "2. 如果是鱼人/猫/软泥等不讲人话的生物，主形态 language_mode 必须是 non_human_strict，并提供精准的英文 sfx_hint。\n"
        "3. voice_description 必须用英文写，详细描述音色、年龄、质地、口音、情绪质感，方便直接喂给 ElevenLabs Voice Design v3。\n"
        "4. at_a_glance 写 3 条极有画面感的“第一眼印象”（如腰间挂饰、眼神、气味、动作习惯），严禁出现任何现代地球用语。"
    )

    voice_req_line = f"\n用户明确期望的理想声音描述：{ideal_voice.strip()}（请严格按此声音气质设定 voice_suggestion_cn 与英文 voice_description，并让角色性格与说话节奏贴合该声音！）" if ideal_voice and ideal_voice.strip() else ""
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        system_instruction=system_instruction,
        input=f"玩家想法：{idea}{voice_req_line}",
        generation_config={"thinking_level": "minimal"},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": CARD_SCHEMA,
        },
        store=False,
    )
    data = json.loads(interaction.output_text)
    forms = data.get("forms") or []
    active_form_id = forms[0]["form_id"] if forms else "default"
    matched_mm_vid = _match_minimax_voice_from_desc(ideal_voice, gender=data.get("gender", ""), race_key=data.get("race_key", ""))

    return {
        "card_id": f"custom_{abs(hash(idea + '|' + (ideal_voice or ''))) % 100000}",
        "meta": {
            "name": data["name"],
            "title": data["title"],
            "race": data["race"],
            "race_key": data["race_key"],
            "class_name": data["class_name"],
            "gender": data["gender"],
            "faction": data["faction"],
            "personality": data["personality"],
            "at_a_glance": data["at_a_glance"],
            "backstory": data["backstory"],
            "rp_hook": data["rp_hook"],
            "speech_traits": data["speech_traits"],
        },
        "voice_suggestion_cn": data.get("voice_suggestion_cn", ""),
        "active_form_id": active_form_id,
        "forms": forms,
        "voice_profile": {
            "mode": "preset" if matched_mm_vid else "design",
            "voice_id": matched_mm_vid,
            "voice_name": f"{data['race']}·{data['name']}",
            "ideal_voice_cn": (ideal_voice or "").strip(),
            "reference_audio_path": None,
            "prompt_strength": 0.55,
        },
    }


RP_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "heard_text": {"type": "string", "description": "转写出的用户原话"},
        "detected_emotion": {"type": "string", "description": "从声音或文本识别出的情绪，如 angry/panicked/calm/playful/whispering/sad/excited/bitter/sneaky"},
        "acting_direction": {
            "type": "string",
            "description": "给配音演员的动态导演指令（中文1-2句），必须融合【角色卡的性格人设底色（如苦大仇深/乐观阳光/捏着嗓子阴险地精/狂妄暴烈等七情六欲）】+【此刻具体情绪与发声技巧（如捏嗓尖细、咬牙切齿、压抑低沉、轻快跳跃、阴笑喘息）】"
        },
        "audio_tag": {"type": "string", "description": "ElevenLabs eleven_v3 情绪标签，如 [shouts], [whispers], [cackles], [sneering], [laughs], [sighs], [excited], [growls], [sarcastic]"},
        "rp_line": {"type": "string", "description": "角色在游戏世界里真正发出的台词（非人严格模式下只写拟声词）"},
        "emote": {"type": "string", "description": "魔兽RP服 /e 动作描写"},
        "inner_meaning": {"type": "string", "description": "给队友看的简短心声/意译字幕"},
        "sfx_prompt": {"type": ["string", "null"], "description": "当 language_mode=non_human_strict 时，用英文写给 ElevenLabs Sound Generation 的精确拟声描述"},
        "lore_tip": {"type": ["string", "null"], "description": "可选一句不超过28字的世界观/词义彩蛋"},
    },
    "required": ["heard_text", "detected_emotion", "acting_direction", "audio_tag", "rp_line", "emote", "inner_meaning"],
}


RP_FAST_SCHEMA = {
    "type": "object",
    "properties": {
        "heard_text": {"type": "string", "description": "简短转写原话"},
        "detected_emotion": {"type": "string", "enum": ["angry", "happy", "sad", "fearful", "disgusted", "surprised", "calm"], "description": "原话的真实情绪（如生气/愤怒填angry，开心填happy，难过填sad，急迫求救填fearful，嘲讽厌恶填disgusted，惊讶填surprised，平静填calm）"},
        "audio_tag": {"type": "string", "description": "单个情绪标签如 [shouts]/[cackles]/[whispers]/[laughs]/[sighs]/[gasps]"},
        "acting_direction": {"type": "string", "description": "极短中文配音语气指令（<=14字，如：愤怒咆哮、急促大喊、低沉哀叹）"},
        "rp_line": {"type": "string", "description": "第一人称嘴替改写后的角色台词（<=18字，严禁回答原话！）"},
        "sfx_prompt": {"type": ["string", "null"], "description": "仅 non_human_strict 时填极短英文音效词"},
    },
    "required": ["heard_text", "detected_emotion", "audio_tag", "acting_direction", "rp_line"],
}


def run_rp_transform(
    card: dict[str, Any],
    player_tier: str,
    text_input: str | None = None,
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/webm",
    matched_quote: dict[str, Any] | None = None,
    fast_live: bool = False,
) -> dict[str, Any]:
    """Single-call multimodal RP engine: hears user audio (or reads text), detects emotion, outputs in-character line + /e emote + SFX prompt."""
    client = _get_client()
    meta = card["meta"]
    forms = card.get("forms", [])
    active_id = card.get("active_form_id")
    active_form = next((f for f in forms if f["form_id"] == active_id), forms[0] if forms else {
        "name": "本态", "language_mode": "human_speech", "sfx_hint": None
    })
    lang_mode = active_form.get("language_mode", "human_speech")

    mode_rules = {
        "human_speech": (
            "【语言规则：地道中文母语角色对白（严禁英译中翻译腔！）】\n"
            "- 必须写**地道、顺口、符合中文母语主谓宾习惯**的活人台词（像《黑神话：悟空》或国产精品奇幻广播剧的对白），**绝不要写成欧美译制片翻译腔**！\n"
            "- 【严禁翻译腔词汇与句式】：禁止「伙计」「我的朋友」「噢」「见鬼」「该死的」「这可真是」「……不是吗」以及欧式长定语倒装。\n"
            "- 【字数硬控】：只保留核心意思 + 角色性格底色，原话短（≤15字）时台词控制在 6~18 字、一句话干脆利落说出来，不要啰嗦凑字数。\n"
            "- 【纯净中文输出】：`rp_line` 里只写纯中文台词和中文标点（！、？、……、——），**不要在 rp_line 中夹杂任何英文方括号标签**；把情绪准确填到 `detected_emotion`（angry/happy/sad/fearful/disgusted/surprised/calm）和 `audio_tag` 里。\n"
            "- 绝对禁止现代网络用语；sfx_prompt 填 null。"
        ),
        "klingon_speech": (
            "【语言规则：克林贡语体系（tlhIngan Hol · 严格 OVS 语序 + 喉音正字法！）】\n"
            "- 必须将用户的话精准翻译为地道、符合语法（宾-动-主 OVS 语序）的克林贡语（tlhIngan Hol），绝对不要输出中文或英文普通话！\n"
            "- 【核心克林贡词汇与语法】：\n"
            "  * nuqneH（你好/想干嘛）、Qapla'（成功/胜利荣耀）、batlh（荣誉）、SuvwI'（战士）、jagh（敌人）、bortaS（复仇）、petaQ（蠢货/无耻之徒）、HIboQ（帮我/救我）、jIHeghlI'（我快死了）、Heghlu'meH QaQ jajvam（今天是个战死的好日子）、HIja'（是）、Qo'（不/拒绝）、jIyaj（我明白）、yIHub（防御）、yIHIv（进攻）、qavan（致敬）、tlhIngan（克林贡/战族）。\n"
            "  * 严格遵守大小写正字法（Q/q、H、D、I、S、tlh、gh、' 声门塞音）。\n"
            "- rp_line 只写精炼有力的克林贡语句子（2~6个词，如 'HIboQ! jagh yIHIv!' 或 'Qapla'! batlh maHegh!'）。\n"
            "- emote 写极具铁血威严的克林贡战士 /e 动作；inner_meaning 必须写出准确的中文意译，方便队友秒懂；lore_tip 可简短标注关键克林贡词义（如 'Qapla'=胜利荣耀，HIboQ=支援我'）；sfx_prompt 填 null。"
        ),
        "creature_tts": (
            "【语言规则：魔兽正史鱼人语（Nerglish）专业词汇演音！】\n"
            "- 必须优先使用魔兽官方与社区公认的鱼人语（Nerglish）词汇，绝不说正常人类句子！\n"
            "- 【核心鱼人语词典】：\n"
            "  * Mrgl / Mrglll = 你好；Mrglglrgl = 再见；Frgl = 鱼人的荣耀！；MRRRGGK! = 摩戈尔感叹词；\n"
            "  * Aaaaaughibbrgubugbugrguburgle! / RwlRwlRwl! = 冲锋战吼/惊恐大叫；\n"
            "  * Wr = 我；Ml = 你；Lr = 是；Ga = 好/棒；Lrgma = 冷；Lga = 泥巴；mrrlgwa = 装备。\n"
            "- rp_line 必须极度精简（2~5个鱼人词组，带情绪标点），例如打招呼用 'Mrgl! Ml lr ga!'，喊冲锋用 'Frgl! RwlRwlRwl!!'。\n"
            "- emote 写生动的 /e 鱼人肢体动作，inner_meaning 写简短意译心声，lore_tip 可简短注明用到的鱼人语词义（如：'Mrgl=你好，Frgl=鱼人的荣耀'）；sfx_prompt 填 null。"
        ),
        "non_human_strict": (
            "【语言规则：严格非人声带（禁止说人话！）】\n"
            "- 该角色当前处于野兽/鱼人/软泥等非人形态，声带物理上无法说人类语言！\n"
            "- rp_line 绝对不能出现正常人类句子，只能写符合生物特征的拟声（例如鱼人 'Mgrllgrlglr!!'、猫德 '哈——嘶！喵嗷！'、熊 '吼呜——！'、软泥 '咕噜……啵！滋滋！'）。\n"
            "- emote 必须写出极其传神的魔兽 RP 服 '/e ...' 肢体动作描写，让周围人靠动作看懂他的意图。\n"
            "- inner_meaning 写出供队友看懂的简短意译心声。\n"
            f"- sfx_prompt 必须用英文写出精确的 ElevenLabs 音效提示词（参考基础特征: {active_form.get('sfx_hint') or meta['race']}），根据用户情绪准确控制叫声的急促、愤怒、委屈或得意！"
        ),
        "telepathy_or_comedy": (
            "【语言规则：心灵传音 / 整活反差】\n"
            "- 如果是心灵传音形态，台词要空灵、简短、如林间低语，audio_tag 用 [whispers]；\n"
            "- 如果是整活动物/鱼人，可以用极富喜剧感和短剧张力的破碎毒舌短句夹杂生物拟声。\n"
            "- sfx_prompt 填 null。"
        ),
    }[lang_mode]

    quote_hint = ""
    if matched_quote:
        quote_hint = (
            f"\n【命中魔兽原生经典台词！】用户触发了该角色的经典台词：「{matched_quote['line']}」（原版: {matched_quote.get('original_en', '')}）。"
            "请直接沿用这句经典台词作为 rp_line（不要改写成别的句子），只根据用户原声的真实情绪挑选最贴切的 audio_tag 和 /e 动作描写！"
        )

    tier_note = {
        "veteran": "【模式：重度 RP 玩家】严守正史，lore_tip 必须为 null。",
        "shy": (
            "【模式：腼腆入戏（懂背景但不好意思放开演）】\n"
            "- 玩家已经懂世界观，请【尽量保留玩家原本的措辞与句子结构】，不要大幅篡改或替他瞎编台词！\n"
            "- 最多在句首/句尾自然点缀 1 个符合设定的口癖或感叹词，只替换明显的现代词；\n"
            "- 核心任务：仔细听取玩家原声里露出的那一点点情绪苗头，结合角色卡性格、口音与当前场景，推敲出极有画面感和戏剧张力的 acting_direction（配音语气指导）与 audio_tag，帮他把不好意思喊出来的戏感演足！lore_tip 为 null。"
        ),
        "newbie": (
            "【模式：萌新代演（没学过完整世界观，AI 全程帮飙戏）】\n"
            "- 大胆把玩家的大白话彻底翻译成地道、极具舞台张力和画面感的世界观台词，自动补全种族称呼与口癖，帮他直接飙戏！\n"
            "- 在 lore_tip 可选附带一句不超过 28 字的简短世界观/词义小贴士，帮萌新无痛入戏。"
        ),
        "experience": (
            "【模式：萌新代演】大胆把大白话润色成既有正史味道又有短剧爽感的角色台词，并在 lore_tip 可选附带一句不超过28字的世界观小贴士。"
        ),
    }.get(player_tier, "")

    stance_iron_rule = (
        "【最高铁律：你是玩家的“第一人称同声嘴替/风格改写器”，绝对不是和玩家对话的 AI/NPC！】\n"
        "- 你只能把玩家说的话【保留完全相同的意图、主语和句式】，换皮改写成该角色亲口说出的版本！\n"
        "- 严禁回答玩家的问题！严禁点评、附和或反问玩家刚刚说的话！\n"
        "  * 玩家问「今天星期几？」→ ✅「喂，今天到底是哪一天了？」（替玩家发问） | ❌「今天是星期五！」（严禁回答！）\n"
        "  * 玩家说「一、二、三、四」→ ✅「一、二、三、四……嘿嘿！」（替玩家数数） | ❌「你数得真棒！」（严禁回复！）\n"
        "  * 玩家说「测试一下麦克风」→ ✅「喂喂，听得见我的声音吗？」（替玩家试麦） | ❌「我听得很清楚！」（严禁回复！）\n"
        "  * 玩家说「奶妈快加血」→ ✅「治疗！快拉我一把！」（替玩家求救） | ❌「我来给你加血！」（严禁接话！）\n"
    )

    lore_bible = _load_lore_bible()
    if fast_live:
        st = meta.get("speech_traits") or {}
        markers = "、".join(st.get("accent_markers") or [])
        accent_style = st.get("sentence_ending") or ""
        pers = "、".join(meta.get("personality") or [])
        system_instruction = (
            f"{stance_iron_rule}"
            f"=== 艾泽拉斯 RP 世界观与 IC 禁现代词规范 ===\n{lore_bible}\n=== 结束 ===\n"
            f"角色：{meta['name']}（{meta['race']}·{meta['class_name']}，性格：{pers}，口音/语调：{accent_style}，口癖：{markers}），形态：{active_form['name']}（{lang_mode}）。\n"
            f"{tier_note}\n"
            f"{mode_rules}\n"
            f"{quote_hint}\n"
            "【绝对禁止现代用语与游戏黑话】把老板/奶妈/加血/Boss/OK/人间蒸发等全部转译为艾泽拉斯奇幻用语！\n"
            "只输出极短 JSON：rp_line 控制在 6~18 字，带强戏剧标点，保留玩家原意与句式！"
        )
    else:
        system_instruction = (
            "你是《魔兽世界》AI 实时角色扮演“语音嘴替”（第一人称翻译器）。\n"
            f"{stance_iron_rule}"
            f"=== 艾泽拉斯 RP 世界观与正史设定集（灰机Wiki / 金色平原规范） ===\n{lore_bible}\n=== 设定集结束 ===\n"
            "【绝对禁止现代用语】严格把所有现代词与游戏黑话（老板/奶妈/加血/Boss/OT/副本/人间蒸发/OK/牛逼等）转译为纯正艾泽拉斯奇幻语言；"
            "涉及洛阿神灵、邦桑迪、莱赞、贡克、艾露恩、圣光、幽暗城、藏宝海湾等设定时必须严格符合上述正史！\n"
            f"角色卡：{json.dumps(meta, ensure_ascii=False)}\n"
            f"当前形态：{active_form['name']}（language_mode={lang_mode}）\n"
            f"{mode_rules}\n"
            f"{tier_note}"
            f"{quote_hint}\n"
            "请仔细感知用户输入（如果是音频，务必听出说话人的真实语气、急迫感、平淡或笑意），输出严格符合 JSON schema 的结果。"
        )

    if audio_bytes:
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        user_payload: Any = [
            {"type": "text", "text": "听取这段语音，按【第一人称嘴替】把原话改写成角色台词（问句仍为问句、数数仍为数数，严禁回答或回复说话人！）。"},
            {"type": "audio", "data": b64, "mime_type": audio_mime},
        ]
    else:
        user_payload = f"请把下面这句话按【第一人称嘴替】改写成角色台词（严禁回答或回复）：{text_input or ''}"

    result: dict[str, Any] | None = None
    if not audio_bytes and os.getenv("DEEPSEEK_API_KEY", "").strip():
        schema_hint = (
            '{"heard_text":"原话","detected_emotion":"只能从 angry/happy/sad/fearful/disgusted/surprised/calm 中选一个","audio_tag":"[shouts]","acting_direction":"<=14字语气指令","rp_line":"6~18字角色台词","sfx_prompt":null}'
            if fast_live
            else '{"heard_text":"原话","detected_emotion":"只能从 angry/happy/sad/fearful/disgusted/surprised/calm 中选一个","acting_direction":"1-2句中文配音导演指令","audio_tag":"[shouts]","rp_line":"角色台词","emote":"/e 动作描写","inner_meaning":"简短心声","sfx_prompt":null,"lore_tip":null}'
        )
        try:
            result = _call_deepseek_json(
                system_instruction=system_instruction,
                user_text=user_payload,
                schema_hint=schema_hint,
                max_tokens=160 if fast_live else 320,
            )
        except Exception:
            result = None

    if result is None:
        interaction = client.interactions.create(
            model="gemini-3.5-flash-lite",
            system_instruction=system_instruction,
            input=user_payload,
            generation_config={
                "thinking_level": "minimal",
                "max_output_tokens": 180 if fast_live else 360,
            },
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RP_FAST_SCHEMA if fast_live else RP_OUTPUT_SCHEMA,
            },
            store=False,
        )
        result = json.loads(interaction.output_text)
    result.setdefault("detected_emotion", "live")
    result.setdefault("acting_direction", "")
    result.setdefault("audio_tag", "")
    result.setdefault("emote", f"/e {meta['name']} 开口说道。")
    result.setdefault("inner_meaning", "")
    result.setdefault("sfx_prompt", None)
    result.setdefault("lore_tip", None)
    result["language_mode"] = lang_mode
    result["active_form_name"] = active_form["name"]
    result["audio_effect_env"] = active_form.get("audio_effect_env")
    result["fast_path"] = bool(matched_quote)
    return result
