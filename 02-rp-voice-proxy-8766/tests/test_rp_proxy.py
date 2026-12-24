import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from backend import main as app_main
from backend.core.rp_engine import _preclean_sheet_text, map_state_to_acting


class TestRPProxy(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app_main.app)

    def test_status_exposes_hardware_ui_by_default_and_can_hide(self) -> None:
        r = self.client.get("/api/status")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("expose_hardware_ui", data)
        self.assertTrue(data["expose_hardware_ui"])
        with patch.object(app_main, "EXPOSE_HARDWARE_UI", False):
            r2 = self.client.get("/api/status")
            self.assertFalse(r2.json()["expose_hardware_ui"])

    def test_preclean_sheet_strips_coc_rulebook_bloat(self) -> None:
        sample = "\n".join([
            ",调查员信息,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
            ",姓名,,,黄礼林,,,,,,力量 STR,,65,,,,,",
            ",职业,,,医生,,,,,,医学,,76,,,,斗殴,,75,,,",
            ",骨科锤,大型棍状物,斗殴,75,1D8+DB,,,,,,,,,,,,,,",
            ",思想与信念,,,,这世上没有什么是科学和力学解决不了的！,,,,,",
            ".st 黄礼林-力量65敏捷60医学76斗殴75",
            ",快速参考规则,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
            "1890,梵高饮弹自尽,,,,,实用水电站,电报",
            ",现代物价参考表,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
            ",定制真丝正装,,,1000+,,,,,,,,,,,,,,,,,,,,",
        ])
        cleaned = _preclean_sheet_text(sample)
        self.assertIn("黄礼林", cleaned)
        self.assertIn("骨科锤", cleaned)
        self.assertIn("医学", cleaned)
        self.assertIn("DICE_ST: .st 黄礼林", cleaned)
        self.assertNotIn("快速参考规则", cleaned)
        self.assertNotIn("现代物价参考表", cleaned)
        self.assertNotIn("梵高饮弹自尽", cleaned)
        self.assertLessEqual(len(cleaned), 4000)

    def test_emotion_amplification_preserves_asr_emotion_at_high_state(self) -> None:
        res = map_state_to_acting(
            state_regime="coc_horror",
            state_level=70,
            state_tag="none",
            asr_emotion="angry",
            intensity=0.8,
        )
        self.assertEqual(res["detected_emotion"], "angry")
        self.assertEqual(res["audio_tag"], "[shouts]")
        self.assertGreater(res["speed_mult"], 1.06)

    def test_sts_params_scale_with_intensity(self) -> None:
        s_low, st_low = app_main._compute_sts_params(0, "none", 0.0)
        s_high, st_high = app_main._compute_sts_params(60, "burst", 0.9)
        self.assertLess(s_high, s_low)
        self.assertGreater(st_high, st_low)

    def test_sts_stream_and_telemetry_logging(self) -> None:
        async def fake_stream(**kwargs):
            yield b"ID3chunk1"
            yield b"chunk2"

        with tempfile.TemporaryDirectory() as tmp:
            tel_path = Path(tmp) / "telemetry.jsonl"
            with (
                patch.object(app_main, "TELEMETRY_PATH", tel_path),
                patch.object(app_main.voice_engine, "stream_voice_mask_sts", side_effect=fake_stream),
            ):
                r = self.client.post(
                    "/api/rp/sts_stream",
                    data={
                        "card_json": json.dumps({"card_id": "c1", "voice_profile": {"elevenlabs_voice_id": "v1"}}),
                        "state_regime": "coc_horror",
                        "state_level": "40",
                        "state_tag": "none",
                        "emotion_intensity": "0.75",
                    },
                    files={"audio": ("mic.webm", b"webmdata1234", "audio/webm")},
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.content, b"ID3chunk1chunk2")
                self.assertEqual(r.headers.get("X-RP-Provider"), "elevenlabs_sts_stream")

                r2 = self.client.post(
                    "/api/telemetry/event",
                    json={"event": "state_switch", "payload": {"from_slot": 1, "to_slot": 2}},
                )
                self.assertEqual(r2.status_code, 200)

                lines = tel_path.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 2)
                ev1 = json.loads(lines[0])
                ev2 = json.loads(lines[1])
                self.assertEqual(ev1["event"], "utterance")
                self.assertEqual(ev1["mode"], "verbatim_stream")
                self.assertEqual(ev2["event"], "state_switch")

    def test_extract_office_xml_text_xlsx_preserves_numbers(self):
        import io
        import zipfile
        from backend.core.rp_engine import _extract_office_xml_text

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "xl/sharedStrings.xml",
                '<?xml version="1.0"?><sst><si><t>STR</t></si><si><t>医学</t></si></sst>',
            )
            zf.writestr(
                "xl/worksheets/sheet2.xml",
                '<?xml version="1.0"?><worksheet><sheetData>'
                '<row><c t="s"><v>0</v></c><c><v>65</v></c><c t="s"><v>1</v></c><c><v>76</v></c></row>'
                '</sheetData></worksheet>',
            )
        out = _extract_office_xml_text(buf.getvalue(), ".xlsx")
        self.assertIn("STR | 65 | 医学 | 76", out)

    def test_is_silent_wav_rejects_room_noise(self) -> None:
        import io
        import wave
        from backend.core.rp_engine import _is_silent_wav

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 3200)
        self.assertTrue(_is_silent_wav(buf.getvalue()))

    def test_list_voices_endpoint(self) -> None:
        r = self.client.get("/api/voices")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("voices", data)
        self.assertTrue(all("voice_id" in v and "name" in v for v in data["voices"]))

    def test_pitch_shift_wav_preserves_valid_riff(self) -> None:
        import io
        import wave
        from backend.core.voice_engine import VoiceEngine

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x10\x00" * 48000)  # 1.0s @ 48kHz
        shifted = VoiceEngine._to_wav_bytes(buf.getvalue(), pitch_semitones=-4.5)
        self.assertTrue(shifted.startswith(b"RIFF"))
        with wave.open(io.BytesIO(shifted), "rb") as out_wf:
            self.assertEqual(out_wf.getframerate(), 16000)
            dur = out_wf.getnframes() / float(out_wf.getframerate())
            self.assertAlmostEqual(dur, 1.0, delta=0.15)

    def test_resolve_engine_respects_custom_voice_id(self) -> None:
        from backend.core.voice_engine import VoiceEngine

        ve = VoiceEngine()
        with patch.object(ve, "available_providers", return_value={"gemini": True, "minimax": True, "deepseek": True, "elevenlabs": True}):
            self.assertEqual(ve.resolve_engine("auto", "你好世界", "human_speech", "myCustomVoice123"), "elevenlabs")
            self.assertEqual(ve.resolve_engine("auto", "你好世界", "human_speech", "EXAVITQu4vr4xnSDxMaL"), "minimax_stream")
            self.assertEqual(ve.resolve_engine("auto", "你好世界", "human_speech", "mm:mix:u1:60,t1:40"), "minimax_stream")
            self.assertEqual(ve.resolve_engine("auto", "你好世界", "human_speech", "mm:female-yujie"), "minimax_stream")
            self.assertEqual(ve.resolve_engine("auto", "hello", "human_speech", "gem:Kore"), "gemini_tts")

    def test_semantic_and_acoustic_emotion_inference(self) -> None:
        from backend.core.rp_engine import infer_semantic_emotion

        self.assertEqual(infer_semantic_emotion("你敢说我头脑简单？！", asr_emotion="neutral", intensity=0.2), "angry")
        self.assertEqual(infer_semantic_emotion("门后面有怪物，快跑！", asr_emotion="neutral", intensity=0.3), "fearful")
        # Qwen ASR false 'sad' on calm speech is debiased to 'calm'
        self.assertEqual(infer_semantic_emotion("先让我看看伤口。", asr_emotion="sad", intensity=0.12), "calm")
        # Loud exclamation elevates neutral ASR to angry
        self.assertEqual(infer_semantic_emotion("别动！", asr_emotion="neutral", intensity=0.72), "angry")

    def test_minimax_expressive_text_converts_interjections_and_pauses(self) -> None:
        from backend.core.voice_engine import VoiceEngine

        out, vol, pitch = VoiceEngine._to_minimax_expressive_text("先别乱动……让我看看。", audio_tag="[sighs]")
        self.assertIn("(sighs)", out)
        self.assertIn("<#0.25#>", out)
        self.assertNotIn("[sighs]", out)
        self.assertLess(vol, 1.0)

        w_out, w_vol, w_pitch = VoiceEngine._to_minimax_expressive_text("小心，门外有人。", audio_tag="[whispers]")
        self.assertLessEqual(w_vol, 0.6)
        self.assertEqual(w_pitch, -1)

        b_out, b_vol, b_pitch = VoiceEngine._to_minimax_expressive_text("快跑。", audio_tag="[shouts]", emotion="angry")
        self.assertGreater(b_vol, 1.2)
        self.assertEqual(b_pitch, 1)
        self.assertTrue(b_out.endswith("！"))

        c_out, c_vol, _ = VoiceEngine._to_minimax_expressive_text("我真的什么都没看到。", audio_tag="[conceal]")
        self.assertIn("<#0.35#>", c_out)
        self.assertLess(c_vol, 1.0)

    def test_cores3_utterance_sends_only_to_latest_active_tab(self) -> None:
        import asyncio

        class FakeWS:
            def __init__(self) -> None:
                self.msgs: list[dict] = []

            async def send_json(self, payload: dict) -> None:
                self.msgs.append(payload)

        ws_old, ws_new = FakeWS(), FakeWS()
        orig = list(app_main._HW_CLIENTS)
        try:
            app_main._HW_CLIENTS.clear()
            app_main._HW_CLIENTS.extend([ws_old, ws_new])
            asyncio.run(app_main._on_cores3_utterance(b"RIFF" + b"\x00" * 1200, force=True))
            self.assertEqual(len(ws_old.msgs), 0)
            self.assertEqual(len(ws_new.msgs), 1)
            self.assertEqual(ws_new.msgs[0]["type"], "cores3_utterance")
        finally:
            app_main._HW_CLIENTS.clear()
            app_main._HW_CLIENTS.extend(orig)

    def test_sts_stream_honors_selected_voice_id(self) -> None:
        captured: dict[str, str] = {}

        async def fake_stream(voice_id, audio_bytes, mime_type="audio/webm", stability=0.45, style=0.35):
            captured["voice_id"] = voice_id
            yield b"ID3ok"

        with patch.object(app_main.voice_engine, "stream_voice_mask_sts", side_effect=fake_stream):
            r = self.client.post(
                "/api/rp/sts_stream",
                data={
                    "card_json": json.dumps({"card_id": "c1", "voice_profile": {"elevenlabs_voice_id": "old_vid"}}),
                    "voice_id": "selected_murloc_vid",
                },
                files={"audio": ("mic.webm", b"webmdata", "audio/webm")},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(captured.get("voice_id"), "selected_murloc_vid")

    def test_session_memory_lifecycle_ooc_and_reset(self) -> None:
        card = {
            "card_id": "coc_doc_test",
            "meta": {"name_zh": "黄礼林", "sheet_stats": "STR 65 | HP: 9, SAN: 99, MP: 12"},
            "forms": [{"form_id": "h", "language_mode": "human_speech"}],
        }
        sid = "test_sess_mem"
        # 1. Reset initializes HP 9 / SAN 99 from sheet_stats
        r0 = self.client.post("/api/session/reset", json={"session_id": sid, "card": card})
        self.assertEqual(r0.status_code, 200)
        m0 = r0.json()["memory"]
        self.assertEqual(m0["hp"]["max"], 9)
        self.assertEqual(m0["san"]["max"], 99)

        # 2. KP horror event + SC loss drops SAN and sets fearful baseline
        r1 = self.client.post(
            "/api/session/event",
            json={"session_id": sid, "card": card, "kp_note": "卧室里有大量猫狗尸体，SC失败扣了6点SAN"},
        )
        m1 = r1.json()["memory"]
        self.assertEqual(m1["san"]["current"], 93)
        self.assertEqual(m1["baseline_emotion"], "fearful")

        # 3. OOC banter does NOT erase fearful state; OOC passthrough speaks calmly
        r2 = self.client.post(
            "/api/rp/rewrite",
            data={
                "card_json": json.dumps(card),
                "mode": "acted_verbatim",
                "text_input": "哈哈哈哈这简直是喜剧片现场",
                "session_id": sid,
                "ooc_passthrough": "true",
            },
        )
        d2 = r2.json()
        self.assertEqual(d2["detected_emotion"], "calm")
        self.assertEqual(d2["session_memory"]["san"]["current"], 93)
        self.assertEqual(d2["session_memory"]["baseline_emotion"], "fearful")

        # 4. Next IC line automatically inherits fearful + gasps from memory (0ms)
        r3 = self.client.post(
            "/api/rp/rewrite",
            data={
                "card_json": json.dumps(card),
                "mode": "acted_verbatim",
                "text_input": "先别回头，顶住这扇门。",
                "session_id": sid,
                "ooc_passthrough": "false",
            },
        )
        d3 = r3.json()
        self.assertEqual(d3["detected_emotion"], "fearful")
        self.assertIn("[gasps]", d3["audio_tag"])

        # 5. Reset wipes all state cleanly
        r4 = self.client.post("/api/session/reset", json={"session_id": sid, "card": card})
        m4 = r4.json()["memory"]
        self.assertEqual(m4["san"]["current"], 99)
        self.assertEqual(m4["conditions"], [])
        self.assertEqual(m4["baseline_emotion"], "calm")

    def test_denoise_slider_levels_preserve_valid_wav(self) -> None:
        import io
        import wave
        from backend.core.rp_engine import _to_wav_16k

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x20\x00" * 3200)
        raw = buf.getvalue()
        for lvl in (0, 35, 80):
            out = _to_wav_16k(raw, "audio/wav", denoise_level=lvl)
            self.assertTrue(out.startswith(b"RIFF"))
            self.assertGreater(len(out), 1000)

    def test_neural_vad_rejects_keyboard_click_and_blocks_sts(self) -> None:
        import io
        import random
        import struct
        import wave
        from backend.core.vad_gate import analyze_human_speech

        rng = random.Random(42)
        samples = [rng.randint(-300, 300) for _ in range(16000)]
        for i in range(4000, 4120):
            samples[i] = rng.randint(-12000, 12000)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        click_wav = buf.getvalue()

        has_speech, prob, voiced_ms = analyze_human_speech(click_wav)
        self.assertFalse(has_speech)
        self.assertLess(prob, 0.35)
        self.assertEqual(voiced_ms, 0)

        # STS endpoint should return 204 and NOT call ElevenLabs on non-speech noise
        with patch.object(app_main.voice_engine, "stream_voice_mask_sts") as mocked_sts:
            r = self.client.post(
                "/api/rp/sts_stream",
                data={"card_json": json.dumps({"card_id": "c1"})},
                files={"audio": ("noise.wav", click_wav, "audio/wav")},
            )
            self.assertEqual(r.status_code, 204)
            mocked_sts.assert_not_called()


if __name__ == "__main__":
    unittest.main()
