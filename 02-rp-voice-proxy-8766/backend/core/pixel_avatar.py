from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
from typing import Any

import certifi
import httpx
from PIL import Image, ImageDraw, ImageOps

ARK_IMAGE_URL = "https://ark.cn-beijing.volces.com/api/v3/images/generations"
ARK_MODELS = (
    "doubao-seedream-5-0-flash-260915",
    "doubao-seedream-5-5-261028",
    "doubao-seedream-5-0-pro-260628",
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent.parent
AVATARS_DIR = ROOT_DIR / "backend" / "data" / "pixel_avatars"
AVATARS_DIR.mkdir(parents=True, exist_ok=True)

CORES3_W = 320
CORES3_H = 240


def card_avatar_key(card: dict[str, Any]) -> str:
    meta = card.get("meta") or {}
    forms = card.get("forms") or []
    fid = card.get("active_form_id") or (forms[0]["form_id"] if forms else "default")
    payload = {
        "v": "pixel_hd2d_sprite_v6",
        "card_id": card.get("card_id", ""),
        "name": meta.get("name_zh") or meta.get("name", ""),
        "title": meta.get("title", ""),
        "class_name": meta.get("class_name", ""),
        "gender": meta.get("gender", ""),
        "form_id": fid,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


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


def _split_1x2_to_frames(sheet_bytes: bytes) -> tuple[bytes, bytes, bytes, bytes]:
    """Split a 1x2 horizontal JRPG pixel sprite sheet into chunky 80x60 -> 4x NEAREST 320x240 idle/talk frames."""
    img = Image.open(io.BytesIO(sheet_bytes)).convert("RGB")
    w, h = img.size
    half_w = w // 2
    left = img.crop((0, 0, half_w, h))
    right = img.crop((half_w, 0, w, h))

    def _chunky_pixelize(crop: Image.Image) -> Image.Image:
        # 1. Detect foreground sprite bounding box against background color so sprite is ALWAYS dead-center
        cw, ch = crop.size
        bg = crop.getpixel((min(6, cw - 1), min(6, ch - 1)))
        # Downsample slightly for fast robust bbox detection
        probe_w, probe_h = 160, max(1, int(160 * ch / max(1, cw)))
        probe = crop.resize((probe_w, probe_h), Image.Resampling.BILINEAR)
        px = probe.load()
        min_x, min_y, max_x, max_y = probe_w, probe_h, -1, -1
        for y in range(2, probe_h - 2):
            for x in range(2, probe_w - 2):
                r, g, b = px[x, y]
                if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 36:
                    if x < min_x: min_x = x
                    if x > max_x: max_x = x
                    if y < min_y: min_y = y
                    if y > max_y: max_y = y

        canvas = Image.new("RGB", (64, 48), (14, 17, 23))
        if max_x > min_x + 4 and max_y > min_y + 4:
            sx0 = max(0, int(min_x * cw / probe_w) - 4)
            sy0 = max(0, int(min_y * ch / probe_h) - 4)
            sx1 = min(cw, int((max_x + 1) * cw / probe_w) + 4)
            sy1 = min(ch, int((max_y + 1) * ch / probe_h) + 4)
            sprite = crop.crop((sx0, sy0, sx1, sy1))
            sw, sh = sprite.size
            # Fit inside 52x40 centered box preserving aspect ratio
            scale = min(52.0 / max(1, sw), 40.0 / max(1, sh))
            tw = max(8, int(round(sw * scale)))
            th = max(8, int(round(sh * scale)))
            small_sprite = sprite.resize((tw, th), Image.Resampling.BOX)

            # Border BFS flood-fill to cleanly strip bright white background -> studio #0e1117
            # Because the sprite has a thick black outline on pure white, dark hair/outlines are 100% preserved!
            spx = small_sprite.load()
            from collections import deque
            q: deque[tuple[int, int]] = deque()
            visited = [[False] * tw for _ in range(th)]

            def _is_bg(rgb: tuple[int, int, int]) -> bool:
                return (
                    abs(rgb[0] - bg[0]) + abs(rgb[1] - bg[1]) + abs(rgb[2] - bg[2]) <= 60
                    and (rgb[0] + rgb[1] + rgb[2]) > 540
                )

            for x in range(tw):
                for y in (0, th - 1):
                    if not visited[y][x] and _is_bg(spx[x, y]):
                        visited[y][x] = True
                        q.append((x, y))
            for y in range(th):
                for x in (0, tw - 1):
                    if not visited[y][x] and _is_bg(spx[x, y]):
                        visited[y][x] = True
                        q.append((x, y))
            while q:
                cx, cy = q.popleft()
                spx[cx, cy] = (14, 17, 23)
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < tw and 0 <= ny < th and not visited[ny][nx] and _is_bg(spx[nx, ny]):
                        visited[ny][nx] = True
                        q.append((nx, ny))

            canvas.paste(small_sprite, ((64 - tw) // 2, (48 - th) // 2))
        else:
            canvas = ImageOps.fit(crop, (64, 48), method=Image.Resampling.BOX, centering=(0.5, 0.5))

        quant = canvas.quantize(colors=32, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
        return quant.resize((CORES3_W, CORES3_H), resample=Image.Resampling.NEAREST)

    idle_im = _chunky_pixelize(left)
    talk_im = _chunky_pixelize(right)

    buf_idle, buf_talk = io.BytesIO(), io.BytesIO()
    idle_im.save(buf_idle, format="JPEG", quality=94)
    talk_im.save(buf_talk, format="JPEG", quality=94)
    return (
        buf_idle.getvalue(),
        buf_talk.getvalue(),
        _image_to_rgb565_le(idle_im),
        _image_to_rgb565_le(talk_im),
    )


def _fallback_pixel_frames(card: dict[str, Any]) -> tuple[bytes, bytes, bytes, bytes]:
    """Zero-API deterministic crisp 16-bit chibi pixel portrait fallback."""
    meta = card.get("meta") or {}
    accent = meta.get("accent_color") or "#f97316"
    frames: list[Image.Image] = []
    for talking in (False, True):
        # Draw on 32x24 pixel grid, then nearest-neighbor scale x10 -> 320x240!
        g = Image.new("RGB", (32, 24), (14, 17, 23))
        d = ImageDraw.Draw(g)
        # Body/cloak
        d.rectangle([10, 15, 21, 23], fill=accent)
        d.rectangle([12, 16, 19, 23], fill=(30, 36, 48))
        # Chibi head
        d.rectangle([10, 4, 21, 14], fill=(242, 210, 184))
        # Hair
        d.rectangle([9, 3, 22, 6], fill=(38, 44, 58))
        d.rectangle([9, 6, 10, 11], fill=(38, 44, 58))
        d.rectangle([21, 6, 22, 11], fill=(38, 44, 58))
        # Eyes
        d.rectangle([12, 8, 13, 10], fill=(20, 24, 34))
        d.rectangle([18, 8, 19, 10], fill=(20, 24, 34))
        # Mouth (closed vs open)
        if talking:
            d.rectangle([14, 12, 17, 13], fill=(200, 60, 70))
        else:
            d.line([(14, 12), (17, 12)], fill=(120, 70, 65))
        frames.append(g.resize((CORES3_W, CORES3_H), resample=Image.Resampling.NEAREST))

    buf_i, buf_t = io.BytesIO(), io.BytesIO()
    frames[0].save(buf_i, format="JPEG", quality=92)
    frames[1].save(buf_t, format="JPEG", quality=92)
    return buf_i.getvalue(), buf_t.getvalue(), _image_to_rgb565_le(frames[0]), _image_to_rgb565_le(frames[1])


def load_cached_rgb565(cache_key: str) -> tuple[bytes, bytes] | None:
    p_idle = AVATARS_DIR / f"{cache_key}_idle.rgb565"
    p_talk = AVATARS_DIR / f"{cache_key}_talk.rgb565"
    if p_idle.exists() and p_talk.exists():
        return p_idle.read_bytes(), p_talk.read_bytes()
    return None


def cached_jpeg_path(cache_key: str, frame: str) -> pathlib.Path | None:
    f = "talk" if frame == "talk" else "idle"
    p = AVATARS_DIR / f"{cache_key}_{f}.jpg"
    return p if p.exists() else None


def generate_q_pixel_avatar(card: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Generate (or load cached) 16-bit Q-version chibi pixel art avatar (idle + talk) for web & CoreS3."""
    ck = card_avatar_key(card)
    p_idle_jpg = AVATARS_DIR / f"{ck}_idle.jpg"
    p_talk_jpg = AVATARS_DIR / f"{ck}_talk.jpg"
    p_idle_rgb = AVATARS_DIR / f"{ck}_idle.rgb565"
    p_talk_rgb = AVATARS_DIR / f"{ck}_talk.rgb565"

    if not force and p_idle_jpg.exists() and p_talk_jpg.exists() and p_idle_rgb.exists() and p_talk_rgb.exists():
        return {
            "cache_key": ck,
            "cached": True,
            "idle_url": f"/api/avatar/{ck}/idle",
            "talk_url": f"/api/avatar/{ck}/talk",
        }

    meta = card.get("meta") or {}
    forms = card.get("forms") or []
    active_form = next((f for f in forms if f.get("form_id") == card.get("active_form_id")), forms[0] if forms else {})
    name = meta.get("name") or meta.get("name_zh") or "Adventurer"
    title = meta.get("title") or meta.get("class_name") or "RPG Character"
    gender = meta.get("gender") or "male"
    traits = ", ".join((meta.get("at_a_glance") or meta.get("personality") or [])[:3])
    form_name = active_form.get("name") or "default"

    prompt = (
        f"Authentic Octopath Traveler HD-2D 16-bit JRPG overworld FULL-BODY character sprite, "
        f"1x2 horizontal sprite sheet on a COMPLETELY SOLID PURE WHITE (#FFFFFF) background. "
        f"Character: tiny 2-head-tall chibi full-body standing {gender} {title} ({name}), form: {form_name}, outfit details: {traits}. "
        f"Tiny 2-pixel vertical dot eyes (classic SNES/Octopath style, NO big anime eyes), thick 1-pixel solid dark black outline around the entire sprite, "
        f"standing in classic 3/4 JRPG overworld angle, centered with generous pure white padding. "
        f"Left half: idle standing pose with arms down. "
        f"Right half: IDENTICAL sprite in exact same spot and scale, lively talking/gesturing pose (arm slightly raised or slight cheerful hop). "
        f"Ultra-chunky low-res 32x32 sprite pixels, warm muted retro JRPG palette, flat pixel color blocks, "
        f"NO portrait bust, NO background scenery, NO floor texture, NO smooth gradients, NO anti-aliasing, NO text, NO borders, NO divider line."
    )

    sheet_bytes: bytes | None = None
    ark_key = os.getenv("ARK_API_KEY", "").strip()
    if ark_key:
        for model in ARK_MODELS:
            try:
                r = httpx.post(
                    ARK_IMAGE_URL,
                    headers={"Authorization": f"Bearer {ark_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "prompt": prompt,
                        "size": "2K",
                        "response_format": "b64_json",
                        "watermark": False,
                    },
                    timeout=45.0,
                    verify=certifi.where(),
                )
                if r.status_code == 200:
                    d = r.json()
                    b64 = ((d.get("data") or [{}])[0]).get("b64_json")
                    if b64:
                        sheet_bytes = base64.b64decode(b64)
                        break
            except Exception:
                continue

    if sheet_bytes:
        idle_jpg, talk_jpg, idle_rgb, talk_rgb = _split_1x2_to_frames(sheet_bytes)
        provider = "seedream_q_pixel"
    else:
        idle_jpg, talk_jpg, idle_rgb, talk_rgb = _fallback_pixel_frames(card)
        provider = "local_pixel_fallback"

    p_idle_jpg.write_bytes(idle_jpg)
    p_talk_jpg.write_bytes(talk_jpg)
    p_idle_rgb.write_bytes(idle_rgb)
    p_talk_rgb.write_bytes(talk_rgb)
    return {
        "cache_key": ck,
        "cached": False,
        "provider": provider,
        "idle_url": f"/api/avatar/{ck}/idle",
        "talk_url": f"/api/avatar/{ck}/talk",
    }
