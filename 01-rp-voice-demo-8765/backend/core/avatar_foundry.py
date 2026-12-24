from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import re
from typing import Any

import certifi
import httpx
import resvg_py
from google import genai
from PIL import Image, ImageOps

ARK_IMAGE_URL = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
ARK_SEEDREAM_MODELS = (
    "doubao-seedream-5-0-flash-260915",
    "doubao-seedream-5-5-261028",
    "doubao-seedream-5-0-pro-260628",
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
AVATARS_DIR = ROOT_DIR / "backend" / "data" / "avatars"
PRESET_SHEETS_DIR = ROOT_DIR / "backend" / "data" / "preset_sheets"
AVATARS_DIR.mkdir(parents=True, exist_ok=True)
PRESET_SHEETS_DIR.mkdir(parents=True, exist_ok=True)

# Full-screen M5Stack CoreS3 320x240 landscape resolution
CORES3_AVATAR_W = 320
CORES3_AVATAR_H = 240


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env")
    return genai.Client(api_key=api_key)


def _card_cache_key(card: dict[str, Any], style: str = "cartoon_chibi") -> str:
    meta = card.get("meta") or {}
    forms = card.get("forms") or []
    active_form_id = card.get("active_form_id") or "default"
    active_form = next((f for f in forms if f.get("form_id") == active_form_id), forms[0] if forms else {})
    payload = {
        "v": 5,
        "w": CORES3_AVATAR_W,
        "h": CORES3_AVATAR_H,
        "card_id": card.get("card_id", ""),
        "name": meta.get("name", ""),
        "race": meta.get("race", ""),
        "race_key": meta.get("race_key", ""),
        "class_name": meta.get("class_name", ""),
        "gender": meta.get("gender", ""),
        "personality": meta.get("personality", []),
        "at_a_glance": meta.get("at_a_glance", []),
        "form_id": active_form.get("form_id", "default"),
        "form_name": active_form.get("name", ""),
        "style": style,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:12]
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(card.get("card_id", "custom")))[:24]
    return f"{safe_id}_{active_form_id}_{digest}"


def _find_preset_sheet(card: dict[str, Any]) -> pathlib.Path | None:
    """Match curated high-appeal 1x2 sprite sheets by card_id + form_id, race_key + gender, or gender fallback."""
    card_id = str(card.get("card_id", ""))
    active_form_id = str(card.get("active_form_id", "default"))
    meta = card.get("meta") or {}
    race_key = str(meta.get("race_key", "")).lower()
    race_text = str(meta.get("race", "")).lower()
    gender_text = str(meta.get("gender", "")).lower()
    is_female = any(k in gender_text for k in ("女", "female", "woman", "girl", "妹", "娘", "姐"))
    is_male = any(k in gender_text for k in ("男", "male", "man", "boy", "叔", "哥"))

    candidates: list[str] = [
        f"{card_id}__{active_form_id}",
        card_id,
    ]
    if "cat" in active_form_id or "猫" in race_text or "豹" in active_form_id:
        candidates.insert(0, "cat_form")

    # Race + gender smart matching for custom-created cards
    if race_key == "human" or "人类" in race_text:
        candidates.append("female_human_mage" if is_female else "male_human")
    elif race_key == "goblin" or "地精" in race_text:
        candidates.append("female_goblin" if is_female else "preset_goblin")
    elif race_key == "blood_elf" or "血精灵" in race_text or "高等精灵" in race_text:
        candidates.append("female_blood_elf" if not is_male else "male_human")
    elif race_key == "night_elf" or "暗夜" in race_text or "精灵" in race_text:
        candidates.append("preset_night_elf_druid" if not is_male else "male_human")
    elif race_key == "troll" or "巨魔" in race_text:
        candidates.append("preset_darkspear_troll")
    elif race_key == "murloc" or "鱼人" in race_text:
        candidates.append("preset_murloc")
    elif race_key == "ooze" or "软泥" in race_text or "史莱姆" in race_text:
        candidates.append("preset_ooze")
    elif race_key == "beast":
        candidates.append("cat_form")

    # High-appeal gender fallback so custom cards NEVER fall back to ugly crude SVG or wrong-race troll!
    if is_female:
        candidates.extend(["female_human_mage", "female_blood_elf", "preset_night_elf_druid", "female_goblin"])
    else:
        candidates.extend(["male_warrior", "male_human", "female_human_mage"])

    for stem in candidates:
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            p = PRESET_SHEETS_DIR / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def _image_to_rgb565_le(im: Image.Image) -> bytes:
    w, h = im.size
    px = im.tobytes()
    out = bytearray(w * h * 2)
    j = 0
    for i in range(0, len(px), 3):
        r, g, b = px[i], px[i + 1], px[i + 2]
        val = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
        out[j] = val & 0xFF
        out[j + 1] = (val >> 8) & 0xFF
        j += 2
    return bytes(out)


def _split_sheet_to_frames(
    sheet_bytes: bytes,
    width: int = CORES3_AVATAR_W,
    height: int = CORES3_AVATAR_H,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Split a 1x2 horizontal sprite sheet into aligned 320x240 idle/talk JPEG + RGB565."""
    img = Image.open(io.BytesIO(sheet_bytes)).convert("RGB")
    w, h = img.size
    half_w = w // 2
    seam = max(2, int(w * 0.01))

    left_crop = img.crop((0, 0, max(1, half_w - seam), h))
    right_crop = img.crop((min(w - 1, half_w + seam), 0, w, h))

    idle_im = ImageOps.fit(left_crop, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.42))
    talk_im = ImageOps.fit(right_crop, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.42))

    def _to_jpg(im: Image.Image) -> bytes:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92, optimize=True)
        return buf.getvalue()

    return _to_jpg(idle_im), _to_jpg(talk_im), _image_to_rgb565_le(idle_im), _image_to_rgb565_le(talk_im)


AVATAR_SVG_SCHEMA = {
    "type": "object",
    "properties": {
        "palette_accent": {"type": "string"},
        "base_svg_inner": {"type": "string"},
        "mouth_closed_svg": {"type": "string"},
        "mouth_open_svg": {"type": "string"},
    },
    "required": ["palette_accent", "base_svg_inner", "mouth_closed_svg", "mouth_open_svg"],
}


def _sanitize_svg_fragment(frag: str) -> str:
    frag = (frag or "").strip()
    frag = re.sub(r"<\?xml[^>]*\?>", "", frag)
    frag = re.sub(r"</?svg[^>]*>", "", frag)
    frag = re.sub(r"<script[\s\S]*?</script>", "", frag, flags=re.IGNORECASE)
    return frag


def _build_full_svg(base_inner: str, mouth_inner: str, accent: str = "#60A5FA", talking: bool = False) -> str:
    glow_opacity = "0.35" if talking else "0.18"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 240" width="320" height="240">'
        f"<defs>"
        f'<radialGradient id="bgGlow" cx="50%" cy="42%" r="60%">'
        f'<stop offset="0%" stop-color="{accent}" stop-opacity="{glow_opacity}"/>'
        f'<stop offset="100%" stop-color="#0B1018" stop-opacity="1"/>'
        f"</radialGradient>"
        f"</defs>"
        f'<rect width="320" height="240" fill="#0B1018"/>'
        f'<rect width="320" height="240" fill="url(#bgGlow)"/>'
        f'<g id="character-base">{_sanitize_svg_fragment(base_inner)}</g>'
        f'<g id="character-mouth">{_sanitize_svg_fragment(mouth_inner)}</g>'
        f"</svg>"
    )


def _rasterize_svg(svg_text: str, width: int = CORES3_AVATAR_W, height: int = CORES3_AVATAR_H) -> tuple[bytes, bytes]:
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, height=height)
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if im.size != (width, height):
        im = im.resize((width, height), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92, optimize=True)
    return buf.getvalue(), _image_to_rgb565_le(im)


def _generate_svg_layers(card: dict[str, Any], style: str = "cartoon_chibi") -> dict[str, str]:
    meta = card.get("meta") or {}
    forms = card.get("forms") or []
    active_form_id = card.get("active_form_id") or "default"
    active_form = next((f for f in forms if f.get("form_id") == active_form_id), forms[0] if forms else {})

    prompt = (
        f"You are an expert 2D game character illustrator crafting a polished flat-shaded vector bust portrait (viewBox 0 0 320 240).\n"
        f"Character: {meta.get('name')} | Race: {meta.get('race')} ({meta.get('gender')}) | Class: {meta.get('class_name')} | Form: {active_form.get('name')}\n"
        f"Personality: {', '.join(meta.get('personality') or [])}\n"
        f"Visual traits: {'; '.join(meta.get('at_a_glance') or [])}\n"
        f"Style: {style} (modern stylized cartoon game portrait like Hearthstone/Overwatch icons, layered shadows, highlights, expressive face, NOT stick-figure/geometric circles!).\n"
        f"Composition: Centered head-and-shoulders bust around x=160, y=118. Use rich organic <path> bezier curves for jawline, cheekbones, hair locks, ears, shoulders, armor/collar, eye shine, and brow expression.\n"
        f"Leave the mouth region clean in base_svg_inner. Put a charming resting closed mouth in mouth_closed_svg and a matching wide-open speaking mouth in mouth_open_svg at the exact same coordinates. No <svg> wrapper or <text> tags."
    )
    client = _get_client()
    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": AVATAR_SVG_SCHEMA,
        },
        store=False,
    )
    data = json.loads(interaction.output_text)
    accent = data.get("palette_accent") or "#60A5FA"
    if not re.match(r"^#[0-9a-fA-F]{6}$", accent):
        accent = "#60A5FA"
    return {
        "palette_accent": accent,
        "base_svg_inner": data["base_svg_inner"],
        "mouth_closed_svg": data["mouth_closed_svg"],
        "mouth_open_svg": data["mouth_open_svg"],
    }


def _generate_seedream_sheet(card: dict[str, Any], style: str = "cartoon_chibi") -> bytes | None:
    """Generate a 1x2 side-by-side (closed mouth + open mouth) character sheet via Volcengine Ark Seedream."""
    api_key = os.getenv("ARK_API_KEY", "").strip()
    if not api_key:
        return None

    meta = card.get("meta") or {}
    forms = card.get("forms") or []
    active_form_id = card.get("active_form_id") or "default"
    active_form = next((f for f in forms if f.get("form_id") == active_form_id), forms[0] if forms else {})

    style_desc = {
        "cartoon_chibi": "现代《炉石传说》《魔兽世界》Q版半写实2D厚涂游戏立绘风格，线条清晰，色彩饱满有质感",
        "anime": "精致二次元奇幻动漫游戏头像立绘风格，赛璐璐光影，线条利落",
        "pixel": "高精致度16-bit复古奇幻RPG像素游戏头像立绘风格",
        "cyber": "魔幻霓虹赛博奇幻2D游戏立绘风格，酷炫边缘光",
    }.get(style, "现代《炉石传说》《魔兽世界》2D卡通厚涂游戏立绘风格")

    traits = "；".join(meta.get("at_a_glance") or [])
    pers = "、".join(meta.get("personality") or [])
    prompt = (
        f"一张16:9横向左右并排的1x2角色半身立绘精灵表，纯深蓝黑色背景(#0B1018)，{style_desc}。"
        f"角色：{meta.get('name', '奇幻角色')}，种族：{meta.get('race', '')}，性别：{meta.get('gender', '')}，"
        f"职业：{meta.get('class_name', '')}，当前形态：{active_form.get('name', '')}，性格：{pers}。"
        f"外观特征：{traits}。"
        "左半边：居中头肩半身胸像，嘴巴自然闭合，神情贴合人设；"
        "右半边：与左半边完全相同的角色、头身比例、构图位置、视角与光影，唯一区别是张大嘴正在生动说话。"
        "严禁任何文字、标签、字幕、边框、中间分割线或水印。"
    )

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    preferred = os.getenv("ARK_SEEDREAM_MODEL", "").strip()
    models = ([preferred] if preferred else []) + [m for m in ARK_SEEDREAM_MODELS if m != preferred]

    with httpx.Client(verify=certifi.where(), timeout=45.0) as client:
        for model in models:
            try:
                r = client.post(
                    ARK_IMAGE_URL,
                    headers=headers,
                    json={
                        "model": model,
                        "prompt": prompt,
                        "size": "2K",
                        "response_format": "b64_json",
                        "watermark": False,
                    },
                )
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    if data and data[0].get("b64_json"):
                        return base64.b64decode(data[0]["b64_json"])
            except Exception:
                continue
    return None


def generate_avatar_for_card(
    card: dict[str, Any],
    style: str = "cartoon_chibi",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Generate (or load cached / curated) full-screen 320x240 idle + talking avatar frames."""
    cache_key = _card_cache_key(card, style=style)
    out_dir = AVATARS_DIR / cache_key
    idle_jpg_path = out_dir / "idle.jpg"
    talk_jpg_path = out_dir / "talk.jpg"
    idle_rgb_path = out_dir / "idle.rgb565"
    talk_rgb_path = out_dir / "talk.rgb565"
    meta_path = out_dir / "meta.json"

    if (
        not force_refresh
        and idle_jpg_path.exists()
        and talk_jpg_path.exists()
        and idle_rgb_path.exists()
        and talk_rgb_path.exists()
    ):
        idle_jpg = idle_jpg_path.read_bytes()
        talk_jpg = talk_jpg_path.read_bytes()
        accent = "#60A5FA"
        if meta_path.exists():
            try:
                accent = json.loads(meta_path.read_text(encoding="utf-8")).get("palette_accent", accent)
            except Exception:
                pass
        return {
            "cache_key": cache_key,
            "cached": True,
            "width": CORES3_AVATAR_W,
            "height": CORES3_AVATAR_H,
            "style": style,
            "palette_accent": accent,
            "idle_base64": base64.b64encode(idle_jpg).decode("ascii"),
            "talk_base64": base64.b64encode(talk_jpg).decode("ascii"),
            "idle_rgb565_path": str(idle_rgb_path),
            "talk_rgb565_path": str(talk_rgb_path),
        }

    # 1. For custom cards (or explicit force_refresh), try live Volcengine Seedream generation first!
    is_preset_card = str(card.get("card_id", "")).startswith("preset_")
    accent = "#38BDF8"
    sheet_bytes: bytes | None = None
    if (not is_preset_card or force_refresh) and os.getenv("ARK_API_KEY", "").strip():
        sheet_bytes = _generate_seedream_sheet(card, style=style)

    if sheet_bytes is not None:
        idle_jpg, talk_jpg, idle_rgb, talk_rgb = _split_sheet_to_frames(
            sheet_bytes, width=CORES3_AVATAR_W, height=CORES3_AVATAR_H
        )
    else:
        # 2. Fall back to high-appeal curated 1x2 illustration sheets when available
        preset_sheet = _find_preset_sheet(card)
        if preset_sheet is not None:
            idle_jpg, talk_jpg, idle_rgb, talk_rgb = _split_sheet_to_frames(
                preset_sheet.read_bytes(), width=CORES3_AVATAR_W, height=CORES3_AVATAR_H
            )
        else:
            # 3. Last resort: stylized vector portrait
            layers = _generate_svg_layers(card, style=style)
            accent = layers["palette_accent"]
            idle_svg = _build_full_svg(layers["base_svg_inner"], layers["mouth_closed_svg"], accent=accent, talking=False)
            talk_svg = _build_full_svg(layers["base_svg_inner"], layers["mouth_open_svg"], accent=accent, talking=True)
            idle_jpg, idle_rgb = _rasterize_svg(idle_svg, width=CORES3_AVATAR_W, height=CORES3_AVATAR_H)
            talk_jpg, talk_rgb = _rasterize_svg(talk_svg, width=CORES3_AVATAR_W, height=CORES3_AVATAR_H)

    out_dir.mkdir(parents=True, exist_ok=True)
    idle_jpg_path.write_bytes(idle_jpg)
    talk_jpg_path.write_bytes(talk_jpg)
    idle_rgb_path.write_bytes(idle_rgb)
    talk_rgb_path.write_bytes(talk_rgb)
    meta_path.write_text(json.dumps({"palette_accent": accent, "style": style}), encoding="utf-8")

    return {
        "cache_key": cache_key,
        "cached": False,
        "width": CORES3_AVATAR_W,
        "height": CORES3_AVATAR_H,
        "style": style,
        "palette_accent": accent,
        "idle_base64": base64.b64encode(idle_jpg).decode("ascii"),
        "talk_base64": base64.b64encode(talk_jpg).decode("ascii"),
        "idle_rgb565_path": str(idle_rgb_path),
        "talk_rgb565_path": str(talk_rgb_path),
    }


def load_avatar_rgb565(cache_key: str) -> tuple[bytes, bytes] | None:
    out_dir = AVATARS_DIR / cache_key
    idle_p = out_dir / "idle.rgb565"
    talk_p = out_dir / "talk.rgb565"
    if idle_p.exists() and talk_p.exists():
        return idle_p.read_bytes(), talk_p.read_bytes()
    return None
