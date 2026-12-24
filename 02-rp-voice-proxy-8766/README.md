# RP Voice Proxy

**Real-time character voice mask & fantasy dialect toolkit for tabletop RP, gaming, and voice chat.**  
*14-Day Experimental Preview — Open-Source, Local-First, Bring-Your-Own-Key (BYOK), Noncommercial.*

[中文文档 (README_ZH.md)](README_ZH.md) · [Virtual Mic Routing Guide (Discord / OBS)](docs/VIRTUAL_AUDIO.md)

---

## Why This Exists

Standard voice changers only shift pitch and formants — if you want to play a shapeshifting druid, a gruff space warrior, or a mischievous alchemist, you still have to improvise archaic phrasing or creature sounds yourself on the fly.

**RP Voice Proxy** sits between your standard microphone and your speaker / virtual audio cable:
- **You are still the actor.** Speak naturally into any USB/headset mic (macOS or Linux).
- **Two Modes**:
  - **Voice Mask Mode (Verbatim)**: Keeps your exact words and delivery; swaps only the vocal timbre (requires ElevenLabs STS).
  - **Dialect & Acting Mode**: Translates plain speech into in-character phrasing, tone, and `/e` emotes based on your character card — while staying strictly **first-person** (never replies to you as a bot).
- **Shape-Shift & Non-Human Rules**: Toggle your Shifter into **Panther Form** and human speech is strictly locked out — your words become feline growls/hisses + `/e` action text + inner-thought captions. Includes original Swamp Gobbler and guttural Star Vanguard tongues.
- **Zero-Hype, Copyright-Clean**:
  - **No scraped game voices or unauthorized voice clones** included.
  - **No generated-art portraits** — ships with clean animated geometric/pixel SVG avatars, and lets you upload your own OC artwork.
  - **Local-First & BYOK**: Runs locally on your machine; audio is sent only to the API provider(s) you configure. Zero telemetry, zero cloud storage on our side.

---

## Quick Start (macOS & Linux)

You only need **Python 3.10+** and **1 API key** to get started (`ffmpeg` is optional for reverb/conversion).

```bash
git clone https://github.com/<your-org>/rp-voice-proxy.git
cd rp-voice-proxy
chmod +x start.sh
./start.sh
```

The script creates a local `.venv`, installs dependencies, starts the console at `http://127.0.0.1:8766`, and opens your browser.

### Minimal Key Setup (Pick Any One)

| Setup | Key(s) Needed | Best For |
| :--- | :--- | :--- |
| **Simplest (1 Key)** | `GEMINI_API_KEY` | Full pipeline (listen + dialect rewrite + expressive TTS) in one key |
| **Best Chinese Voice** | `MINIMAX_API_KEY` + (`DEEPSEEK_API_KEY` or `GEMINI_API_KEY`) | Native zero-accent Chinese streaming HD TTS |
| **Voice Mask / SFX (Optional)** | `ELEVENLABS_API_KEY` | Verbatim Speech-to-Speech voice mask & creature SFX |

You can paste keys directly in the **Settings (⚙)** modal in the web UI — they are saved only to your local `.env` file.

---

## Routing Into Discord / OBS / Games

Select your microphone as **Input** and a virtual audio cable as **Output** inside the right panel:
- **macOS**: [BlackHole 2ch](https://existential.audio/blackhole/)
- **Linux**: Built-in `PipeWire` / `PulseAudio` null-sink (`pactl load-module module-null-sink`)

See [docs/VIRTUAL_AUDIO.md](docs/VIRTUAL_AUDIO.md) for 2-minute setup instructions.

---

## Community Co-Creation (Character Cards & Lore Packs)

- **Export / Import Character Cards** as plain `.json` directly from the sidebar.
- **Import Custom Lore Packs** (`.md` / `.txt`) so your group's own tabletop world, slang rules, and factions stay consistent.
- Want to share a fun character card or tell us what broke? Open a GitHub Discussion or click the **Feedback** button in the top bar.

---

## License

Released under [PolyForm Noncommercial License 1.0.0](LICENSE).  
This is a 14-day public experimental preview for personal use, testing, and community feedback. Commercial use is not permitted under this license.
