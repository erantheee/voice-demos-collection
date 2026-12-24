from __future__ import annotations

import asyncio
import glob
import io
import json
import struct
import threading
import time
import wave
from typing import Any, Callable

import serial

MAGIC = b"\xAA\x55"

# CoreS3 -> Mac
PKT_HELLO = 0x01
PKT_TELEMETRY = 0x02
PKT_AUDIO_START = 0x03
PKT_AUDIO_PCM = 0x04
PKT_AUDIO_END = 0x05
PKT_TOUCH = 0x06

# Mac -> CoreS3
PKT_PING = 0x10
PKT_SET_META = 0x11
PKT_IMG_BEGIN = 0x12
PKT_IMG_CHUNK = 0x13
PKT_IMG_END = 0x14
PKT_SET_STATE = 0x15
PKT_SET_VAD = 0x16
PKT_SET_PTT = 0x17

STATE_IDLE = 0
STATE_USER_SPEAKING = 1
STATE_THINKING = 2
STATE_AVATAR_SPEAKING = 3


def pack_frame(pkt_type: int, payload: bytes = b"") -> bytes:
    return MAGIC + struct.pack("<BH", pkt_type, len(payload)) + payload


def pcm16_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def find_cores3_port() -> str | None:
    candidates = sorted(glob.glob("/dev/cu.usbmodem*"))
    return candidates[0] if candidates else None


class CoreS3Bridge:
    """Manages bidirectional USB Serial/JTAG link with M5Stack CoreS3."""

    def __init__(self) -> None:
        self._ser: serial.Serial | None = None
        self._port: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._write_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

        self.connected: bool = False
        self.fw_info: dict[str, Any] = {}
        self.last_seen_ts: float = 0.0
        self.telemetry: dict[str, Any] = {
            "vad_active": False,
            "mouth_open": False,
            "level": 0,
            "noise_floor": 0,
            "state": "idle",
        }
        self._pcm_buf = bytearray()
        self._recording = False
        self._hw_ptt_utterance = False
        self._last_pcm_ts: float = 0.0
        self._ptt_active: bool = False
        self._ptt_buf = bytearray()
        self._saved_vad_mode: int = 0
        self._last_pushed_avatar_key: str | None = None

        # Async callbacks set by main.py
        self.on_utterance: Callable[..., Any] | None = None
        self.on_event: Callable[[dict[str, Any]], Any] | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._loop = loop
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="cores3-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._close_serial()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _close_serial(self) -> None:
        with self._write_lock:
            if self._ser:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        self.connected = False

    def status_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "port": self._port,
            "fw_info": self.fw_info,
            "telemetry": self.telemetry,
            "avatar_key": self._last_pushed_avatar_key,
        }

    def send_frame(self, pkt_type: int, payload: bytes = b"") -> bool:
        frame = pack_frame(pkt_type, payload)
        with self._write_lock:
            if not self._ser or not self._ser.is_open:
                return False
            try:
                self._ser.write(frame)
                self._ser.flush()
                return True
            except Exception:
                return False

    def set_meta(self, name: str, form: str, status: str = "READY") -> bool:
        # Keep ASCII-safe short labels for built-in LVGL font; fall back gracefully
        payload = json.dumps(
            {
                "name": name[:24],
                "form": form[:20],
                "status": status[:16],
            },
            ensure_ascii=True,
        ).encode("ascii", errors="ignore")
        return self.send_frame(PKT_SET_META, payload)

    def set_state(self, state: int, mouth_level: int = 0) -> bool:
        state_names = {
            STATE_IDLE: "idle",
            STATE_USER_SPEAKING: "user_speaking",
            STATE_THINKING: "thinking",
            STATE_AVATAR_SPEAKING: "avatar_speaking",
        }
        self.telemetry["state"] = state_names.get(state, "idle")
        lvl = max(0, min(100, int(mouth_level)))
        return self.send_frame(PKT_SET_STATE, struct.pack("<BB", state, lvl))

    def set_vad_mode(self, mode: int) -> bool:
        """0 = strict anti-noise (default), 1 = balanced, 2 = sensitive"""
        m = max(0, min(2, int(mode)))
        self.telemetry["vad_mode"] = m
        return self.send_frame(PKT_SET_VAD, struct.pack("<B", m))

    def start_ptt(self) -> bool:
        """Start explicit Push-To-Talk capture from CoreS3 mic (accumulates all PCM until stop_ptt)."""
        if not self.connected:
            return False
        self._saved_vad_mode = int(self.telemetry.get("vad_mode", 0))
        self._ptt_buf.clear()
        self._ptt_active = True
        self.send_frame(PKT_SET_PTT, struct.pack("<B", 1))
        self.set_state(STATE_USER_SPEAKING, 50)
        return True

    def stop_ptt(self) -> bytes | None:
        """Stop Push-To-Talk capture and return WAV bytes if audio was captured."""
        if not self._ptt_active:
            return None
        self.send_frame(PKT_SET_PTT, struct.pack("<B", 0))
        time.sleep(0.18)  # allow trailing USB serial PCM frames to arrive
        self._ptt_active = False
        pcm = bytes(self._ptt_buf)
        self._ptt_buf.clear()
        self._pcm_buf.clear()
        self._recording = False
        self._hw_ptt_utterance = False
        if len(pcm) >= 6400:  # >= 0.2s @ 16kHz 16-bit
            return pcm16_to_wav(pcm, sample_rate=16000)
        self.set_state(STATE_IDLE, 0)
        return None

    def push_avatar_rgb565(
        self,
        cache_key: str,
        idle_rgb565: bytes,
        talk_rgb565: bytes,
        width: int = 320,
        height: int = 240,
    ) -> bool:
        if not self.connected:
            return False
        chunk_size = 2048
        for slot, data in ((0, idle_rgb565), (1, talk_rgb565)):
            if not self.send_frame(PKT_IMG_BEGIN, struct.pack("<BHH", slot, width, height)):
                return False
            time.sleep(0.006)
            for off in range(0, len(data), chunk_size):
                chunk = data[off : off + chunk_size]
                hdr = struct.pack("<BI", slot, off)
                if not self.send_frame(PKT_IMG_CHUNK, hdr + chunk):
                    return False
                if (off // chunk_size) % 8 == 7:
                    time.sleep(0.002)
            if not self.send_frame(PKT_IMG_END, struct.pack("<B", slot)):
                return False
            time.sleep(0.01)
        self._last_pushed_avatar_key = cache_key
        return True

    def _emit_event(self, evt: dict[str, Any]) -> None:
        if self.on_event and self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.on_event(evt), self._loop)

    def _emit_utterance(self, wav_bytes: bytes, force: bool = False) -> None:
        if self.on_utterance and self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.on_utterance(wav_bytes, force), self._loop)

    def _handle_packet(self, pkt_type: int, payload: bytes) -> None:
        self.last_seen_ts = time.time()
        if pkt_type == PKT_HELLO:
            try:
                self.fw_info = json.loads(payload.decode("utf-8", errors="ignore"))
            except Exception:
                self.fw_info = {"raw": payload.decode("utf-8", errors="ignore")}
            self.connected = True
            self._emit_event({"type": "cores3_status", **self.status_dict()})

        elif pkt_type == PKT_TELEMETRY and len(payload) >= 6:
            vad_active, mouth_open, level, noise_floor = struct.unpack("<BBHH", payload[:6])
            self.connected = True
            self.telemetry.update(
                {
                    "vad_active": bool(vad_active),
                    "mouth_open": bool(mouth_open),
                    "level": int(level),
                    "noise_floor": int(noise_floor),
                }
            )
            self._emit_event({"type": "cores3_telemetry", "telemetry": dict(self.telemetry)})

        elif pkt_type == PKT_AUDIO_START:
            if not self._ptt_active:
                self._pcm_buf.clear()
            self._hw_ptt_utterance = bool(len(payload) >= 1 and payload[0] == 1)
            self._recording = True
            self._last_pcm_ts = time.time()
            self.telemetry["vad_active"] = True
            self.telemetry["state"] = "user_speaking"
            self._emit_event({"type": "cores3_speech_start", "ptt": self._hw_ptt_utterance})

        elif pkt_type == PKT_AUDIO_PCM:
            self._last_pcm_ts = time.time()
            if self._ptt_active:
                # Up to 60 seconds @ 16kHz 16-bit (1.92MB) for long PTT monologues
                if len(self._ptt_buf) < 1_920_000:
                    self._ptt_buf.extend(payload)
            elif self._recording:
                # Up to 60 seconds @ 16kHz 16-bit (1.92MB) for long live recording
                if len(self._pcm_buf) < 1_920_000:
                    self._pcm_buf.extend(payload)

        elif pkt_type == PKT_AUDIO_END:
            self._recording = False
            self.telemetry["vad_active"] = False
            is_hw_ptt = self._hw_ptt_utterance or bool(len(payload) >= 1 and payload[0] == 1)
            self._hw_ptt_utterance = False
            if self._ptt_active:
                # Keep accumulating inside _ptt_buf until user releases web PTT button!
                return
            pcm = bytes(self._pcm_buf)
            self._pcm_buf.clear()
            self.telemetry["state"] = "idle"
            self._emit_event({"type": "cores3_speech_end", "pcm_bytes": len(pcm), "ptt": is_hw_ptt})
            # Explicit PTT allows >= 0.2s (6,400B); ambient VAD requires >= 0.3s (9,600B)
            min_bytes = 6400 if is_hw_ptt else 9600
            if len(pcm) >= min_bytes:
                wav_bytes = pcm16_to_wav(pcm, sample_rate=16000)
                self._emit_utterance(wav_bytes, force=is_hw_ptt)

        elif pkt_type == PKT_TOUCH and len(payload) >= 1:
            action = payload[0]
            self._emit_event({"type": "cores3_touch", "action": int(action)})

    def _run_loop(self) -> None:
        rx = bytearray()
        last_ping = 0.0
        while not self._stop_event.is_set():
            if not self._ser or not self._ser.is_open:
                port = find_cores3_port()
                if not port:
                    self.connected = False
                    self._port = None
                    time.sleep(1.0)
                    continue
                try:
                    ser = serial.Serial(
                        port=port,
                        baudrate=921600,
                        timeout=0.05,
                        write_timeout=1.0,
                        dsrdtr=False,
                        rtscts=False,
                    )
                    with self._write_lock:
                        self._ser = ser
                    self._port = port
                    rx.clear()
                    self.send_frame(PKT_PING)
                    last_ping = time.time()
                except Exception:
                    self.connected = False
                    time.sleep(1.2)
                    continue

            try:
                data = self._ser.read(2048)
                if data:
                    rx.extend(data)
                    # Parse frames from rx buffer
                    while True:
                        idx = rx.find(MAGIC)
                        if idx == -1:
                            # Keep last byte in case it's 0xAA
                            if len(rx) > 1:
                                del rx[:-1]
                            break
                        if idx > 0:
                            del rx[:idx]
                        if len(rx) < 5:
                            break
                        pkt_type = rx[2]
                        plen = rx[3] | (rx[4] << 8)
                        if plen > 4096:
                            # Invalid length; skip magic
                            del rx[:2]
                            continue
                        if len(rx) < 5 + plen:
                            break
                        payload = bytes(rx[5 : 5 + plen])
                        del rx[: 5 + plen]
                        self._handle_packet(pkt_type, payload)

                now = time.time()
                # Watchdog: if PKT_AUDIO_END was dropped over USB serial, flush after 1.3s of PCM silence
                if self._recording and not self._ptt_active and self._last_pcm_ts > 0 and (now - self._last_pcm_ts) > 1.3:
                    self._recording = False
                    is_hw_ptt = self._hw_ptt_utterance
                    self._hw_ptt_utterance = False
                    self.telemetry["vad_active"] = False
                    self.telemetry["state"] = "idle"
                    pcm = bytes(self._pcm_buf)
                    self._pcm_buf.clear()
                    self._emit_event({"type": "cores3_speech_end", "pcm_bytes": len(pcm), "watchdog": True})
                    min_bytes = 6400 if is_hw_ptt else 9600
                    if len(pcm) >= min_bytes:
                        wav_bytes = pcm16_to_wav(pcm, sample_rate=16000)
                        self._emit_utterance(wav_bytes, force=is_hw_ptt)

                if now - last_ping > 3.0 and (not self.connected or now - self.last_seen_ts > 4.0):
                    self.send_frame(PKT_PING)
                    last_ping = now
                    if self.connected and now - self.last_seen_ts > 8.0:
                        self.connected = False
                        self._emit_event({"type": "cores3_status", **self.status_dict()})
            except Exception:
                self._close_serial()
                self._emit_event({"type": "cores3_status", **self.status_dict()})
                time.sleep(1.0)
