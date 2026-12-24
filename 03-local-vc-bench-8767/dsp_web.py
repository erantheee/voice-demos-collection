#!/usr/bin/env python3
"""
Local Web UI controller for the 30ms CoreAudio + RNNoise AI Vocal Isolation + Pedalboard DSP voice changer.
Supports both macOS CoreAudio mics AND M5Stack CoreS3 USB serial PCM input (/dev/cu.usbmodem*).
Zero extra web dependencies (stdlib http.server).
"""

from __future__ import annotations

import glob
import json
import math
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Union

import numpy as np
import serial
import sounddevice as sd
from pyrnnoise import RNNoise

from dsp_live import PRESETS, PRESET_BY_NAME, build_chain

CORES3_MAGIC = b"\xAA\x55"
PKT_HELLO = 0x01
PKT_AUDIO_PCM = 0x04
PKT_PING = 0x10
PKT_SET_STATE = 0x15
PKT_SET_PTT = 0x17


def _pack_cores3(pkt_type: int, payload: bytes = b"") -> bytes:
    return CORES3_MAGIC + struct.pack("<BH", pkt_type, len(payload)) + payload


def find_cores3_ports() -> List[str]:
    return sorted(glob.glob("/dev/cu.usbmodem*"))


class CoreS3SerialSource:
    """
    Reads 16kHz int16 mono PCM from CoreS3 over USB serial and upsamples 3x to 48kHz float32.
    Includes a 45-second PTT keepalive pulse to prevent CoreS3 firmware's 60s kMaxPttFrames cutoff.
    """

    def __init__(self, port: str, max_buf_samples: int = 3840) -> None:
        self.port = port
        self.max_buf = max_buf_samples
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ser: Optional[serial.Serial] = None
        self._prev_sample: float = 0.0
        self.sample_rate: int = 48000  # Auto-detected from PKT_HELLO or frame size (960B=48kHz, 640B=16kHz)
        self.error: str = ""
        self.connected: bool = False
        self.pcm_packets_sec: int = 0
        self._pkt_counter: int = 0
        self._pkt_ts: float = time.time()

    def start(self) -> None:
        self._ser = serial.Serial(self.port, 921600, timeout=0.02)
        self._ser.write(_pack_cores3(PKT_PING))
        self._ser.write(_pack_cores3(PKT_SET_PTT, b"\x01"))
        self._ser.write(_pack_cores3(PKT_SET_STATE, struct.pack("<BB", 1, 50)))
        self._ser.flush()
        self.connected = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="cores3-pcm", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._ser:
            try:
                self._ser.write(_pack_cores3(PKT_SET_PTT, b"\x00"))
                self._ser.write(_pack_cores3(PKT_SET_STATE, struct.pack("<BB", 0, 0)))
                self._ser.flush()
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        self.connected = False
        self.pcm_packets_sec = 0

    def _upsample_3x(self, pcm16_f32: np.ndarray) -> np.ndarray:
        n = pcm16_f32.shape[0]
        if n == 0:
            return pcm16_f32
        prev = np.empty(n + 1, dtype=np.float32)
        prev[0] = self._prev_sample
        prev[1:] = pcm16_f32
        self._prev_sample = float(pcm16_f32[-1])

        s0 = prev[:-1]
        s1 = prev[1:]
        out = np.empty(n * 3, dtype=np.float32)
        out[0::3] = s0 + (s1 - s0) * (1.0 / 3.0)
        out[1::3] = s0 + (s1 - s0) * (2.0 / 3.0)
        out[2::3] = s1
        return out

    def _reader_loop(self) -> None:
        raw_buf = bytearray()
        ser = self._ser
        last_keepalive = time.time()
        self._pkt_ts = time.time()
        self._pkt_counter = 0

        while not self._stop.is_set() and ser is not None:
            now = time.time()
            # Reset CoreS3 60-second kMaxPttFrames counter every 45s seamlessly
            if now - last_keepalive >= 45.0:
                try:
                    ser.write(_pack_cores3(PKT_SET_PTT, b"\x00"))
                    ser.flush()
                    time.sleep(0.025)
                    ser.write(_pack_cores3(PKT_SET_PTT, b"\x01"))
                    ser.flush()
                    last_keepalive = time.time()
                except Exception as exc:
                    self.error = str(exc)
                    break

            if now - self._pkt_ts >= 1.0:
                self.pcm_packets_sec = self._pkt_counter
                self._pkt_counter = 0
                self._pkt_ts = now

            try:
                chunk = ser.read(4096)
            except Exception as exc:
                self.error = str(exc)
                break
            if not chunk:
                continue
            raw_buf.extend(chunk)
            while True:
                idx = raw_buf.find(CORES3_MAGIC)
                if idx < 0:
                    if len(raw_buf) > 1:
                        del raw_buf[:-1]
                    break
                if idx > 0:
                    del raw_buf[:idx]
                if len(raw_buf) < 5:
                    break
                pkt_type, plen = struct.unpack("<BH", raw_buf[2:5])
                if plen > 8192:
                    del raw_buf[:2]
                    continue
                if len(raw_buf) < 5 + plen:
                    break
                payload = bytes(raw_buf[5 : 5 + plen])
                del raw_buf[: 5 + plen]
                if pkt_type == PKT_HELLO:
                    try:
                        info = json.loads(payload.decode("utf-8", errors="ignore"))
                        if "sr" in info:
                            self.sample_rate = int(info["sr"])
                    except Exception:
                        pass
                elif pkt_type == PKT_AUDIO_PCM and len(payload) >= 2:
                    self._pkt_counter += 1
                    usable = (len(payload) // 2) * 2
                    samples = (
                        np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32) / 32768.0
                    )
                    # Native 48kHz (960B = 480 samples): zero resampling! Fallback 3x upsample for legacy 16kHz (640B)
                    if self.sample_rate == 16000 or usable == 640:
                        samples_48k = self._upsample_3x(samples)
                    else:
                        samples_48k = samples
                    with self._lock:
                        combined = np.concatenate((self._buf, samples_48k))
                        if combined.shape[0] > self.max_buf:
                            combined = combined[-self.max_buf :]
                        self._buf = combined

    def pop(self, frames: int) -> np.ndarray:
        with self._lock:
            avail = self._buf.shape[0]
            if avail >= frames:
                out = self._buf[:frames]
                self._buf = self._buf[frames:]
                return out
            if avail > 0:
                out = np.zeros(frames, dtype=np.float32)
                out[:avail] = self._buf
                self._buf = np.zeros(0, dtype=np.float32)
                return out
        return np.zeros(frames, dtype=np.float32)


class AudioEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stream: Optional[Union[sd.Stream, sd.OutputStream]] = None
        self.cores3_src: Optional[CoreS3SerialSource] = None
        self.running = False
        self.samplerate = 48000
        # Exact 10.0ms frame = 480 samples, matching RNNoise native frame size 1:1
        self.blocksize = 480

        ports = find_cores3_ports()
        self.in_dev: Optional[Union[int, str]] = f"cores3:{ports[0]}" if ports else None
        self.out_dev: Optional[int] = None

        self.preset = "female"
        self.semitones = PRESET_BY_NAME["female"].default_semitones
        self.ai_denoise = 90  # 0..100% RNNoise neural vocal isolation blend
        self.ai_gate = True  # Neural VAD vocal gate
        self.ai_gate_thresh = 0.35  # 0.05..0.85
        self.vocal_boost_db = 4.0  # 0..12 dB vocal lift after denoise
        self.bypass = False
        self.muted = False

        self.rnnoise = RNNoise(sample_rate=self.samplerate)
        self._gate_gain = 0.0
        self._hold_frames = 0
        self.vad_prob = 0.0

        # Do NOT add harsh amplitude NoiseGate in pre_board; RNNoise AI gate handles it cleanly
        self.pre_board, self.shifter, self.post_board = build_chain(
            self.preset, self.semitones, None
        )
        self.last_proc_ms = 0.0
        self.hw_latency_ms = 0.0
        self.peak_db = -90.0
        self.xruns = 0
        self.last_error = ""

    def list_devices(self) -> Dict[str, Any]:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []

        for port in find_cores3_ports():
            inputs.append(
                {
                    "id": f"cores3:{port}",
                    "name": f"CoreS3 硬件麦克风 ({port})",
                    "default": False,
                }
            )

        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                inputs.append(
                    {
                        "id": str(idx),
                        "name": dev["name"],
                        "default": idx == default_in,
                    }
                )
            if dev["max_output_channels"] > 0:
                outputs.append(
                    {
                        "id": str(idx),
                        "name": dev["name"],
                        "default": idx == default_out,
                    }
                )
        return {
            "inputs": inputs,
            "outputs": outputs,
            "default_in": int(default_in) if default_in is not None else None,
            "default_out": int(default_out) if default_out is not None else None,
        }

    def _rebuild_chain(self) -> None:
        pre, shifter, post = build_chain(self.preset, self.semitones, None)
        with self.lock:
            self.pre_board = pre
            self.shifter = shifter
            self.post_board = post

    def _apply_ai_vocal_isolation(self, mono: np.ndarray) -> np.ndarray:
        if mono.shape[0] != 480:
            return mono
        # Convert float32 [-1, 1] -> int16 (1, 480) for RNNoise
        pcm16 = np.clip(mono * 32767.0, -32768.0, 32767.0).astype(np.int16)[None, :]
        frames = list(self.rnnoise.denoise_chunk(pcm16))
        if not frames:
            return mono
        prob_arr, clean_i16 = frames[0]
        prob = float(np.asarray(prob_arr).reshape(-1)[0])
        self.vad_prob = prob
        clean_f32 = clean_i16[0].astype(np.float32) / 32768.0

        # Dry/wet blend of neural denoiser (0% = raw, 100% = full RNNoise vocal isolation)
        wet = self.ai_denoise / 100.0
        y = clean_f32 * wet + mono * (1.0 - wet)

        # Neural VAD vocal gate with 180ms hold + smooth attack/release
        if self.ai_gate:
            if prob >= self.ai_gate_thresh:
                self._hold_frames = 18  # 18 * 10ms = 180ms hold so word endings aren't chopped
                target = 1.0
            elif self._hold_frames > 0:
                self._hold_frames -= 1
                target = 1.0
            else:
                target = 0.015  # -36dB floor for non-speech noise
            alpha = 0.55 if target > self._gate_gain else 0.18
            new_gain = self._gate_gain + alpha * (target - self._gate_gain)
            # Linearly ramp gain across the 480 samples to prevent any step clicks
            ramp = np.linspace(self._gate_gain, new_gain, 480, dtype=np.float32)
            self._gate_gain = new_gain
            y = y * ramp
        else:
            self._gate_gain = 1.0

        # Vocal presence lift
        if self.vocal_boost_db > 0.05:
            y = y * float(10.0 ** (self.vocal_boost_db / 20.0))
        return y.astype(np.float32, copy=False)

    def _process_mono(self, mono: np.ndarray, outdata: np.ndarray) -> None:
        peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
        self.peak_db = 20.0 * math.log10(max(peak, 1e-5))

        if self.muted:
            outdata.fill(0.0)
            return
        if self.bypass:
            outdata[:, 0] = mono
            self.last_proc_ms = 0.0
            return

        t0 = time.perf_counter()
        if not self.lock.acquire(blocking=False):
            outdata.fill(0.0)
            return
        try:
            y = self._apply_ai_vocal_isolation(mono)
            y = self.pre_board(y, self.samplerate, reset=False)
            y = self.shifter.process(y)
            processed = self.post_board(y, self.samplerate, reset=False)
        finally:
            self.lock.release()
        self.last_proc_ms = (time.perf_counter() - t0) * 1000.0
        outdata[:, 0] = processed

    def _duplex_callback(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            self.xruns += 1
        self._process_mono(indata[:, 0], outdata)

    def _cores3_out_callback(self, outdata, frames, time_info, status) -> None:
        if status:
            self.xruns += 1
        src = self.cores3_src
        if src is None:
            outdata.fill(0.0)
            return
        mono = src.pop(frames)
        self._process_mono(mono, outdata)

    @staticmethod
    def _parse_in_dev(val: Any) -> Optional[Union[int, str]]:
        if val in (None, ""):
            return None
        if isinstance(val, str) and val.startswith("cores3:"):
            return val
        return int(val)

    @staticmethod
    def _parse_out_dev(val: Any) -> Optional[int]:
        if val in (None, ""):
            return None
        return int(val)

    def start(self, in_dev: Any = "__keep__", out_dev: Any = "__keep__") -> Dict[str, Any]:
        self.stop()
        if in_dev != "__keep__":
            self.in_dev = self._parse_in_dev(in_dev)
        if out_dev != "__keep__":
            self.out_dev = self._parse_out_dev(out_dev)
        self.muted = False  # Always unmute when explicitly starting
        self.xruns = 0
        self.last_error = ""
        self.rnnoise = RNNoise(sample_rate=self.samplerate)
        self._gate_gain = 0.0
        self._hold_frames = 0
        self._rebuild_chain()
        try:
            if isinstance(self.in_dev, str) and self.in_dev.startswith("cores3:"):
                port = self.in_dev.split("cores3:", 1)[1]
                self.cores3_src = CoreS3SerialSource(port)
                self.cores3_src.start()
                self.stream = sd.OutputStream(
                    device=self.out_dev,
                    samplerate=self.samplerate,
                    blocksize=self.blocksize,
                    dtype="float32",
                    channels=1,
                    latency="low",
                    callback=self._cores3_out_callback,
                )
                self.stream.start()
                self.hw_latency_ms = round(15.0 + float(self.stream.latency) * 1000.0, 1)
                self.running = True
            else:
                self.stream = sd.Stream(
                    device=(self.in_dev, self.out_dev),
                    samplerate=self.samplerate,
                    blocksize=self.blocksize,
                    dtype="float32",
                    channels=1,
                    latency="low",
                    callback=self._duplex_callback,
                )
                self.stream.start()
                in_lat, out_lat = self.stream.latency
                self.hw_latency_ms = round((in_lat + out_lat) * 1000.0, 1)
                self.running = True
        except Exception as exc:
            err_msg = str(exc)
            self.stop()
            self.last_error = err_msg
        return self.status()

    def stop(self) -> Dict[str, Any]:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        if self.cores3_src is not None:
            try:
                self.cores3_src.stop()
            except Exception:
                pass
            self.cores3_src = None
        self.running = False
        self.peak_db = -90.0
        self.vad_prob = 0.0
        self.last_proc_ms = 0.0
        return self.status()

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        need_rebuild = False
        need_restart = False

        if "preset" in payload and payload["preset"] in PRESET_BY_NAME:
            self.preset = payload["preset"]
            if "semitones" not in payload:
                self.semitones = PRESET_BY_NAME[self.preset].default_semitones
            need_rebuild = True
        if "semitones" in payload:
            self.semitones = max(-12.0, min(12.0, float(payload["semitones"])))
            need_rebuild = True
        if "ai_denoise" in payload:
            self.ai_denoise = max(0, min(100, int(payload["ai_denoise"])))
        if "ai_gate" in payload:
            self.ai_gate = bool(payload["ai_gate"])
        if "ai_gate_thresh" in payload:
            self.ai_gate_thresh = max(0.05, min(0.85, float(payload["ai_gate_thresh"])))
        if "vocal_boost_db" in payload:
            self.vocal_boost_db = max(0.0, min(12.0, float(payload["vocal_boost_db"])))
        if "bypass" in payload:
            self.bypass = bool(payload["bypass"])
        if "muted" in payload:
            self.muted = bool(payload["muted"])
        if "in_dev" in payload:
            new_in = self._parse_in_dev(payload["in_dev"])
            if new_in != self.in_dev:
                self.in_dev = new_in
                need_restart = self.running
        if "out_dev" in payload:
            new_out = self._parse_out_dev(payload["out_dev"])
            if new_out != self.out_dev:
                self.out_dev = new_out
                need_restart = self.running

        if need_restart:
            return self.start(self.in_dev, self.out_dev)
        if need_rebuild:
            self._rebuild_chain()
        return self.status()

    def status(self) -> Dict[str, Any]:
        err = self.last_error
        if not err and self.cores3_src and self.cores3_src.error:
            err = self.cores3_src.error
        return {
            "running": self.running,
            "preset": self.preset,
            "semitones": round(self.semitones, 1),
            "ai_denoise": self.ai_denoise,
            "ai_gate": self.ai_gate,
            "ai_gate_thresh": round(self.ai_gate_thresh, 2),
            "vocal_boost_db": round(self.vocal_boost_db, 1),
            "bypass": self.bypass,
            "muted": self.muted,
            "in_dev": None if self.in_dev is None else str(self.in_dev),
            "out_dev": None if self.out_dev is None else str(self.out_dev),
            "proc_ms": round(self.last_proc_ms, 2),
            "block_ms": round((self.blocksize / self.samplerate) * 1000.0, 1),
            "hw_latency_ms": self.hw_latency_ms,
            "peak_db": round(self.peak_db, 1),
            "vad_prob": round(self.vad_prob, 2),
            "cores3_pps": self.cores3_src.pcm_packets_sec if self.cores3_src else 0,
            "xruns": self.xruns,
            "error": err,
            "presets": [
                {
                    "name": p.name,
                    "label": p.label,
                    "default_semitones": p.default_semitones,
                }
                for p in PRESETS
            ],
        }


ENGINE = AudioEngine()

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Local DSP Voice Changer (AI 人声提取 + CoreS3)</title>
<style>
  :root {
    --bg: #0f131a; --card: #181e29; --card2: #202838; --border: #2c364b;
    --text: #e7ecf5; --muted: #8b98b2; --accent: #f97316; --green: #22c55e; --red: #ef4444; --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    background: var(--bg); color: var(--text); padding: 24px;
    display: flex; justify-content: center;
  }
  .wrap { width: 100%; max-width: 780px; display: flex; flex-direction: column; gap: 16px; }
  .header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 20px; font-weight: 600; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
  }
  .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .btn-main {
    border: none; border-radius: 10px; padding: 12px 22px; font-size: 15px; font-weight: 600;
    cursor: pointer; color: #fff; background: var(--green); min-width: 168px;
  }
  .btn-main.stop { background: var(--red); }
  .btn-sub {
    border: 1px solid var(--border); border-radius: 9px; padding: 9px 14px; font-size: 13px;
    cursor: pointer; color: var(--text); background: var(--card2);
  }
  .btn-sub.active { border-color: var(--accent); background: rgba(249,115,22,.18); color: #fdba74; }
  .btn-sub.danger { border-color: var(--red); background: rgba(239,68,68,.2); color: #fca5a5; }
  select {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px; flex: 1; min-width: 220px;
  }
  .presets { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr)); gap: 10px; }
  .preset {
    background: var(--card2); border: 1px solid var(--border); border-radius: 11px;
    padding: 12px; cursor: pointer; text-align: left; color: var(--text); transition: .12s;
  }
  .preset:hover { border-color: #4b5c7d; }
  .preset.active { border-color: var(--accent); background: rgba(249,115,22,.16); }
  .preset .name { font-weight: 600; font-size: 14px; margin-bottom: 4px; }
  .preset .desc { color: var(--muted); font-size: 12px; line-height: 1.35; }
  .slider-row { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
  .slider-row:last-child { margin-bottom: 0; }
  .slider-head { display: flex; justify-content: space-between; font-size: 13px; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .meter-track {
    height: 10px; background: #0c1017; border-radius: 99px; overflow: hidden; border: 1px solid var(--border);
  }
  .meter-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #eab308 75%, #ef4444); transition: width .08s; }
  .vad-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #38bdf8, #22c55e); transition: width .08s; }
  .stats { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 10px; }
  .stats b { color: var(--text); }
  .err { font-size: 12px; color: #f87171; margin-top: 8px; display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>本机实时 DSP 变声控制台</h1>
      <div class="sub">RNNoise AI 神经网络人声提取 + CoreS3 持续保活 + WSOLA 移调 · 约 25–40ms</div>
    </div>
    <button id="toggleBtn" class="btn-main" onclick="toggleRun()">▶ 启动实时变声</button>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:64px;">输入麦</label>
      <select id="inDev" onchange="updateParam({in_dev: this.value})"></select>
    </div>
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:64px;">输出耳机</label>
      <select id="outDev" onchange="updateParam({out_dev: this.value})"></select>
      <button class="btn-sub" onclick="loadDevices()">刷新设备</button>
    </div>
    <div class="row">
      <button id="bypassBtn" class="btn-sub" onclick="toggleBypass()">原声直通对比 (Bypass)</button>
      <button id="muteBtn" class="btn-sub" onclick="toggleMute()">静音输出</button>
      <button id="aiGateBtn" class="btn-sub active" onclick="toggleAiGate()">AI 人声门限: 开</button>
    </div>
    <div id="errBox" class="err"></div>
  </div>

  <div class="card">
    <div style="font-size:13px;color:var(--muted);margin-bottom:10px;">声音预设（点击即时切换，不中断音频）</div>
    <div id="presets" class="presets"></div>
  </div>

  <div class="card">
    <div class="slider-row">
      <div class="slider-head">
        <span>AI 神经网络人声提取强度（抑制键盘/风扇/环境声，保留人声；唱歌想留更多气声可调到 60–75%）</span>
        <b id="denoiseVal">90%</b>
      </div>
      <input id="denoiseRange" type="range" min="0" max="100" step="5" value="90"
             oninput="document.getElementById('denoiseVal').textContent=this.value+'%'"
             onchange="updateParam({ai_denoise: parseInt(this.value, 10)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>AI 人声门限灵敏度（越高越只放行清晰人声，越低越容易放行轻声/气声）</span>
        <b id="threshVal">35%</b>
      </div>
      <input id="threshRange" type="range" min="5" max="85" step="5" value="35"
             oninput="document.getElementById('threshVal').textContent=this.value+'%'"
             onchange="updateParam({ai_gate_thresh: parseInt(this.value, 10) / 100.0})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>人声增益拉升 (Vocal Boost)</span>
        <b id="boostVal">+4.0 dB</b>
      </div>
      <input id="boostRange" type="range" min="0" max="12" step="0.5" value="4.0"
             oninput="document.getElementById('boostVal').textContent='+'+this.value+' dB'"
             onchange="updateParam({vocal_boost_db: parseFloat(this.value)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>音高偏移 (Semitones)</span>
        <b id="semiVal">+5.0 半音</b>
      </div>
      <input id="semiRange" type="range" min="-12" max="12" step="0.5" value="5.0"
             oninput="document.getElementById('semiVal').textContent=(this.value>0?'+':'')+this.value+' 半音'"
             onchange="updateParam({semitones: parseFloat(this.value)})" />
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">麦克风输入电平</div>
    <div class="meter-track" style="margin-bottom:10px;"><div id="meterFill" class="meter-fill"></div></div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">AI 实时人声识别置信度（说话时变蓝绿，纯噪声保持低位）</div>
    <div class="meter-track"><div id="vadFill" class="vad-fill"></div></div>
    <div class="stats">
      <span>状态: <b id="stRun">已停止</b></span>
      <span>当前预设: <b id="stPreset">female</b></span>
      <span>DSP 耗时: <b id="stProc">0.00 / 10.0 ms</b></span>
      <span>链路延迟: <b id="stHw">-- ms</b></span>
      <span>CoreS3 包率: <b id="stPps">0 pkt/s</b></span>
      <span>AI 人声: <b id="stVad">0%</b></span>
      <span>丢帧: <b id="stXrun">0</b></span>
    </div>
  </div>
</div>

<script>
let state = null;

async function api(path, body) {
  const opts = body ? { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  return await r.json();
}

async function loadDevices() {
  const d = await api('/api/devices');
  const inSel = document.getElementById('inDev');
  const outSel = document.getElementById('outDev');
  inSel.innerHTML = '<option value="">系统默认输入</option>' +
    d.inputs.map(x => `<option value="${x.id}">${x.name}${x.default ? ' (默认)' : ''}</option>`).join('');
  outSel.innerHTML = '<option value="">系统默认输出</option>' +
    d.outputs.map(x => `<option value="${x.id}">${x.name}${x.default ? ' (默认)' : ''}</option>`).join('');
  if (state) {
    inSel.value = state.in_dev === null ? '' : String(state.in_dev);
    outSel.value = state.out_dev === null ? '' : String(state.out_dev);
  }
}

function render(s) {
  state = s;
  const btn = document.getElementById('toggleBtn');
  btn.textContent = s.running ? '■ 停止实时变声' : '▶ 启动实时变声';
  btn.className = 'btn-main' + (s.running ? ' stop' : '');

  document.getElementById('bypassBtn').classList.toggle('active', s.bypass);
  const mBtn = document.getElementById('muteBtn');
  mBtn.classList.toggle('danger', s.muted);
  mBtn.textContent = s.muted ? '已静音（点击恢复声音）' : '静音输出';

  const gBtn = document.getElementById('aiGateBtn');
  gBtn.classList.toggle('active', s.ai_gate);
  gBtn.textContent = 'AI 人声门限: ' + (s.ai_gate ? '开' : '关');

  const semi = document.getElementById('semiRange');
  if (document.activeElement !== semi) {
    semi.value = s.semitones;
    document.getElementById('semiVal').textContent = (s.semitones > 0 ? '+' : '') + s.semitones + ' 半音';
  }
  const dn = document.getElementById('denoiseRange');
  if (document.activeElement !== dn) {
    dn.value = s.ai_denoise;
    document.getElementById('denoiseVal').textContent = s.ai_denoise + '%';
  }
  const th = document.getElementById('threshRange');
  if (document.activeElement !== th) {
    const pct = Math.round(s.ai_gate_thresh * 100);
    th.value = pct;
    document.getElementById('threshVal').textContent = pct + '%';
  }
  const bs = document.getElementById('boostRange');
  if (document.activeElement !== bs) {
    bs.value = s.vocal_boost_db;
    document.getElementById('boostVal').textContent = '+' + s.vocal_boost_db.toFixed(1) + ' dB';
  }

  const box = document.getElementById('presets');
  if (!box.children.length) {
    box.innerHTML = s.presets.map(p => `
      <button class="preset" data-name="${p.name}" onclick="updateParam({preset:'${p.name}'})">
        <div class="name">${p.name}</div>
        <div class="desc">${p.label}</div>
      </button>
    `).join('');
  }
  for (const el of box.children) {
    el.classList.toggle('active', el.dataset.name === s.preset);
  }

  const pct = Math.max(0, Math.min(100, ((s.peak_db + 65) / 65) * 100));
  document.getElementById('meterFill').style.width = pct + '%';
  document.getElementById('vadFill').style.width = Math.round(s.vad_prob * 100) + '%';

  document.getElementById('stRun').textContent = s.running ? (s.muted ? '静音中' : (s.bypass ? '原声直通' : '实时变声中')) : '已停止';
  document.getElementById('stPreset').textContent = `${s.preset} (${s.semitones > 0 ? '+' : ''}${s.semitones}st)`;
  document.getElementById('stProc').textContent = `${s.proc_ms.toFixed(2)} / ${s.block_ms} ms`;
  document.getElementById('stHw').textContent = s.running ? `${s.hw_latency_ms} ms` : '-- ms';
  document.getElementById('stPps').textContent = `${s.cores3_pps} pkt/s`;
  document.getElementById('stVad').textContent = `${Math.round(s.vad_prob * 100)}%`;
  document.getElementById('stXrun').textContent = s.xruns;

  const err = document.getElementById('errBox');
  if (s.error) { err.style.display = 'block'; err.textContent = '音频错误: ' + s.error; }
  else { err.style.display = 'none'; }
}

async function toggleRun() {
  if (!state || !state.running) {
    const inVal = document.getElementById('inDev').value;
    const outVal = document.getElementById('outDev').value;
    render(await api('/api/start', {
      in_dev: inVal === '' ? null : inVal,
      out_dev: outVal === '' ? null : outVal,
    }));
  } else {
    render(await api('/api/stop', {}));
  }
}

async function updateParam(patch) { render(await api('/api/update', patch)); }
function toggleBypass() { if (state) updateParam({bypass: !state.bypass}); }
function toggleMute() { if (state) updateParam({muted: !state.muted}); }
function toggleAiGate() { if (state) updateParam({ai_gate: !state.ai_gate}); }

(async function init() {
  render(await api('/api/status'));
  await loadDevices();
  setInterval(async () => {
    try { render(await api('/api/status')); } catch (_) {}
  }, 150);
})();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, data: Dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/status":
            self._send_json(ENGINE.status())
        elif self.path == "/api/devices":
            self._send_json(ENGINE.list_devices())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            payload = {}

        if self.path == "/api/start":
            self._send_json(
                ENGINE.start(payload.get("in_dev", "__keep__"), payload.get("out_dev", "__keep__"))
            )
        elif self.path == "/api/stop":
            self._send_json(ENGINE.stop())
        elif self.path == "/api/update":
            self._send_json(ENGINE.update(payload))
        else:
            self.send_error(404)


def main() -> None:
    port = 8767
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"DSP 变声网页控制台已启动: {url}")
    print("按 Ctrl+C 停止服务。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
