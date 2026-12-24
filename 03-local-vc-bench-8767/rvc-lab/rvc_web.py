#!/usr/bin/env python3
"""
Local <100ms Real-Time RVC v2 Voice Changer Web UI (Apple Silicon MPS + 48kHz CoreS3 + RNNoise + Voicelab FX).
Uses Applio's real-time VoiceChanger (FCPE F0 + ContentVec + HiFi-GAN + Phase-Vocoder SOLA).
"""

from __future__ import annotations

import base64
import glob
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
APPLIO_DIR = os.path.join(LAB_DIR, "Applio")
MODELS_DIR = os.path.join(LAB_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Applio expects cwd == APPLIO_DIR for relative rvc/models/... paths
os.chdir(APPLIO_DIR)
sys.path.insert(0, APPLIO_DIR)

import numpy as np
import serial
import sounddevice as sd
import soxr
from pedalboard import (
    Chorus,
    Compressor,
    Distortion,
    Gain,
    HighpassFilter,
    Limiter,
    LowShelfFilter,
    LowpassFilter,
    Pedalboard,
    Reverb,
)
from pyrnnoise import RNNoise

from rvc.realtime.core import VoiceChanger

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


def build_post_fx(fx_name: str) -> Optional[Pedalboard]:
    if fx_name == "none":
        return Pedalboard([Limiter(threshold_db=-1.5, release_ms=40.0)])
    if fx_name == "bard":
        return Pedalboard(
            [
                Chorus(rate_hz=1.3, depth=0.32, centre_delay_ms=8.0, feedback=0.15, mix=0.38),
                Reverb(room_size=0.72, damping=0.38, wet_level=0.34, dry_level=0.85),
                Limiter(threshold_db=-1.5, release_ms=40.0),
            ]
        )
    if fx_name == "radio":
        return Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=450.0),
                LowpassFilter(cutoff_frequency_hz=2600.0),
                Distortion(drive_db=16.0),
                Compressor(threshold_db=-20.0, ratio=5.0, attack_ms=3.0, release_ms=50.0),
                Limiter(threshold_db=-1.5, release_ms=40.0),
            ]
        )
    if fx_name == "demon":
        return Pedalboard(
            [
                Distortion(drive_db=16.0),
                LowShelfFilter(cutoff_frequency_hz=180.0, gain_db=6.0),
                LowpassFilter(cutoff_frequency_hz=3600.0),
                Reverb(room_size=0.78, damping=0.30, wet_level=0.38, dry_level=0.80),
                Limiter(threshold_db=-1.5, release_ms=40.0),
            ]
        )
    return Pedalboard([Limiter(threshold_db=-1.5, release_ms=40.0)])


class CoreS3SerialReader:
    """Single-FD 48kHz CoreS3 USB serial reader with dynamic port auto-discovery & auto-reconnect."""

    def __init__(self, on_pcm) -> None:
        self.port: str = ""
        self.on_pcm = on_pcm
        self.sample_rate: int = 48000
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ser: Optional[serial.Serial] = None
        self.error: str = ""
        self.connected: bool = False
        self.pps: int = 0

    def _close_ser(self) -> None:
        ser = self._ser
        self._ser = None
        self.connected = False
        if ser is not None:
            try:
                ser.write(_pack_cores3(PKT_SET_PTT, b"\x00"))
                ser.write(_pack_cores3(PKT_SET_STATE, struct.pack("<BB", 0, 0)))
                ser.flush()
            except Exception:
                pass
            try:
                ser.close()
            except Exception:
                pass

    def start(self) -> None:
        self._close_ser()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cores3-rvc-in", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._close_ser()
        self.pps = 0

    def _loop(self) -> None:
        raw_buf = bytearray()
        pkt_ts = time.time()
        last_rx = time.time()
        pkt_cnt = 0
        while not self._stop.is_set():
            now = time.time()
            if self._ser is None or (now - last_rx > 3.0):
                self._close_ser()
                ports = find_cores3_ports()
                if not ports:
                    self.error = "等待 CoreS3 插入 USB（插上后自动重连）"
                    self.pps = 0
                    time.sleep(0.8)
                    continue
                try:
                    self.port = ports[0]
                    ser = serial.Serial(self.port, 921600, timeout=0.02)
                    self._ser = ser
                    ser.reset_input_buffer()
                    ser.write(_pack_cores3(PKT_PING))
                    ser.write(_pack_cores3(PKT_SET_PTT, b"\x01"))
                    ser.write(_pack_cores3(PKT_SET_STATE, struct.pack("<BB", 1, 50)))
                    ser.flush()
                    raw_buf.clear()
                    self.connected = True
                    self.error = ""
                    last_rx = time.time()
                except Exception as exc:
                    self.error = f"CoreS3 重连中 ({self.port}): {exc}"
                    self._close_ser()
                    time.sleep(0.8)
                    continue

            ser = self._ser
            if now - pkt_ts >= 1.0:
                self.pps = pkt_cnt
                pkt_cnt = 0
                pkt_ts = now
            try:
                chunk = ser.read(8192)
            except Exception as exc:
                self.error = f"CoreS3 串口断开，正在重连: {exc}"
                self._close_ser()
                time.sleep(0.2)
                continue
            if not chunk:
                continue
            last_rx = time.time()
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
                pt, plen = struct.unpack("<BH", raw_buf[2:5])
                if plen > 8192:
                    del raw_buf[:2]
                    continue
                if len(raw_buf) < 5 + plen:
                    break
                payload = bytes(raw_buf[5 : 5 + plen])
                del raw_buf[: 5 + plen]
                if pt == PKT_HELLO:
                    try:
                        info = json.loads(payload.decode("utf-8", errors="ignore"))
                        if "sr" in info:
                            self.sample_rate = int(info["sr"])
                    except Exception:
                        pass
                elif pt == PKT_AUDIO_PCM and len(payload) >= 2:
                    pkt_cnt += 1
                    usable = (len(payload) // 2) * 2
                    sr = 16000 if usable == 640 else self.sample_rate
                    samples = np.frombuffer(payload[:usable], dtype="<i2").astype(np.float32) / 32768.0
                    self.on_pcm(samples, sr)


class RVCRealtimeEngine:
    def __init__(self) -> None:
        self.sr = 48000
        self.out_block = 480  # 10ms CoreAudio callback
        self.block_ms = 160   # 160ms RVC block (earliest clean full-quality setting)
        self.block_frame = int(self.sr * self.block_ms / 1000)

        shure_in = self._find_shure_in()
        ports = find_cores3_ports()
        self.in_dev: Optional[Union[int, str]] = shure_in if shure_in is not None else ("cores3:auto" if ports else None)
        # Auto-select BlackHole 2ch as primary virtual-mic output if installed
        self.out_dev: Optional[int] = self._find_blackhole_out()
        self.mon_dev: Optional[int] = None  # System default headphones (e.g. AirPods Pro)
        self.mon_enabled: bool = False  # Keep single-stream by default; user can toggle on anytime
        self._auto_start_after_load: bool = "--auto-start" in sys.argv
        self._restarting: bool = False

        # RVC controls
        self.model_path: Optional[str] = None
        self.index_path: Optional[str] = None
        self.model_name: str = ""
        self.model_loading: bool = False
        self.model_status: str = "请先上传/导入 Colab 训好的 husband_voice_rvc.zip"
        self.vc: Optional[VoiceChanger] = None
        self.vc_lock = threading.Lock()

        self.pitch = -10        # -12..+12 semitones (default -10 for female->male; set 0 for same gender)
        self.index_rate = 0.0   # Default 0.0: avoids FAISS CPU stall & prevents Chinese consonant replacement!
        self.protect = 0.25     # Lower protect (0.15-0.33) preserves unvoiced Chinese initials (声母)
        self.volume_env = 0.5   # 0.0..1.0
        self.ai_denoise = False # Default OFF so s/sh/x/f high-freq consonants are not attenuated by RNNoise
        self.ai_gate = False    # Default OFF so quiet unvoiced initials (p/t/k/s/sh) are never chopped off!
        self.ai_gate_thresh = 0.25
        self.post_fx_name = "none"
        self.post_board = build_post_fx("none")
        self.gain_db = 4.0
        self.bypass = False
        # Sanitize stale device indices from unrefreshed browser tabs
        devs = sd.query_devices()
        if isinstance(self.out_dev, int) and (self.out_dev < 0 or self.out_dev >= len(devs) or devs[self.out_dev]["max_output_channels"] <= 0):
            self.out_dev = self._find_blackhole_out()
        if isinstance(self.mon_dev, int) and (self.mon_dev < 0 or self.mon_dev >= len(devs) or devs[self.mon_dev]["max_output_channels"] <= 0):
            self.mon_dev = None
        if isinstance(self.in_dev, int) and (self.in_dev < 0 or self.in_dev >= len(devs) or devs[self.in_dev]["max_input_channels"] <= 0):
            self.in_dev = "cores3:auto" if find_cores3_ports() else None

        self.muted = False

        # Streaming state
        self.running = False
        self._stop_worker = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._in_stream: Optional[sd.InputStream] = None
        self._out_stream: Optional[sd.OutputStream] = None
        self._mon_stream: Optional[sd.OutputStream] = None
        self._cores3: Optional[CoreS3SerialReader] = None

        self._rnnoise = RNNoise(sample_rate=48000)
        self._rn_in_buf = np.zeros(0, dtype=np.float32)
        self._raw_in_lock = threading.Lock()
        self._raw_in_48k = np.zeros(0, dtype=np.float32)
        self._pending_48k = np.zeros(0, dtype=np.float32)
        self._new_audio_evt = threading.Event()

        self._out_lock = threading.Lock()
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_lock = threading.Lock()
        self._mon_buf = np.zeros(0, dtype=np.float32)

        # Telemetry
        self.peak_db = -90.0
        self.out_peak_db = -90.0
        self.vad_prob = 0.0
        self.infer_ms = 0.0
        self.rtf = 0.0
        self.last_error = ""

        # Auto-load first available .pth in models/ if already present
        existing = self.list_models()
        if existing:
            self.load_model_async(existing[0]["pth"], existing[0].get("index"))

    @staticmethod
    def _find_shure_in() -> Optional[int]:
        try:
            for idx, dev in enumerate(sd.query_devices()):
                name = dev["name"].lower()
                if dev["max_input_channels"] > 0 and ("shure" in name or "mv7" in name or "mv88" in name):
                    return idx
        except Exception:
            pass
        return None

    @staticmethod
    def _find_blackhole_out() -> Optional[int]:
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev["max_output_channels"] > 0 and "blackhole" in dev["name"].lower():
                    return idx
        except Exception:
            pass
        return None

    def list_models(self) -> List[Dict[str, Optional[str]]]:
        pths = sorted(glob.glob(os.path.join(MODELS_DIR, "**", "*.pth"), recursive=True), key=os.path.getmtime, reverse=True)
        idxs = sorted(glob.glob(os.path.join(MODELS_DIR, "**", "*.index"), recursive=True), key=os.path.getmtime, reverse=True)
        items = []
        for p in pths:
            d = os.path.dirname(p)
            matching_idx = next((ix for ix in idxs if os.path.dirname(ix) == d), idxs[0] if idxs else None)
            items.append({"name": os.path.basename(p), "pth": p, "index": matching_idx})
        return items

    def import_from_downloads(self) -> Dict[str, Any]:
        dl_candidates = sorted(
            glob.glob(os.path.expanduser("~/Downloads/*rvc*.zip"))
            + glob.glob(os.path.expanduser("~/Downloads/husband_voice*.zip"))
            + glob.glob(os.path.expanduser("~/Downloads/*.pth")),
            key=os.path.getmtime,
            reverse=True,
        )
        if not dl_candidates:
            self.last_error = "在 ~/Downloads 里没找到 husband_voice_rvc.zip 或 .pth 文件，请确认 Colab 第 4 步已下载完成"
            return self.status()
        src = dl_candidates[0]
        with open(src, "rb") as f:
            raw = f.read()
        return self.save_uploaded_model(os.path.basename(src), raw)

    def save_uploaded_model(self, filename: str, raw: bytes) -> Dict[str, Any]:
        safe = "".join(c for c in os.path.basename(filename) if c.isalnum() or c in "._-（）() ")
        if not safe:
            safe = f"model_{int(time.time())}.zip"
        if safe.lower().endswith(".zip"):
            sub = os.path.join(MODELS_DIR, os.path.splitext(safe)[0])
            os.makedirs(sub, exist_ok=True)
            zpath = os.path.join(sub, safe)
            with open(zpath, "wb") as f:
                f.write(raw)
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(sub)
            os.remove(zpath)
            pths = glob.glob(os.path.join(sub, "**", "*.pth"), recursive=True)
            idxs = glob.glob(os.path.join(sub, "**", "*.index"), recursive=True)
            if not pths:
                self.last_error = "压缩包里没有找到 .pth 权重文件"
                return self.status()
            self.last_error = ""
            self.load_model_async(pths[0], idxs[0] if idxs else None)
        elif safe.lower().endswith(".pth"):
            dst = os.path.join(MODELS_DIR, safe)
            with open(dst, "wb") as f:
                f.write(raw)
            self.last_error = ""
            self.load_model_async(dst, self.index_path)
        elif safe.lower().endswith(".index"):
            dst = os.path.join(MODELS_DIR, safe)
            with open(dst, "wb") as f:
                f.write(raw)
            self.index_path = dst
            if self.model_path:
                self.load_model_async(self.model_path, dst)
        else:
            self.last_error = "请上传 .zip（Colab 下载的压缩包）或 .pth / .index 文件"
        return self.status()

    def load_model_async(self, pth_path: str, index_path: Optional[str]) -> None:
        if self.model_loading:
            return
        self.model_loading = True
        self.model_status = f"正在载入 RVC 模型到 M4 MPS: {os.path.basename(pth_path)}..."
        self.last_error = ""

        def _worker():
            try:
                t0 = time.time()
                vc = VoiceChanger(
                    block_frame=self.block_frame,
                    cross_fade_overlap_size=0.05,
                    extra_convert_size=0.80,
                    model_path=pth_path,
                    index_path=index_path or "",
                    f0_method="fcpe",
                    embedder_model="contentvec",
                    silent_threshold=-55,
                    vad_enabled=False,
                )
                # Warmup 1 silent block so MPS shaders compile before user speaks
                vc.process_audio(
                    np.zeros(self.block_frame, dtype=np.float32),
                    f0_up_key=int(self.pitch),
                    index_rate=float(self.index_rate),
                    protect=float(self.protect),
                    volume_envelope=float(self.volume_env),
                    use_phase_vocoder=True,
                )
                with self.vc_lock:
                    self.vc = vc
                    self.model_path = pth_path
                    self.index_path = index_path
                    self.model_name = os.path.basename(pth_path)
                self.model_status = f"RVC MPS 就绪: {self.model_name} ({time.time() - t0:.1f}s)"
                if self._auto_start_after_load:
                    self._auto_start_after_load = False
                    threading.Thread(target=self.start, daemon=True).start()
            except Exception as exc:
                self.last_error = f"RVC 模型加载失败: {exc}"
                self.model_status = "模型加载失败"
            finally:
                self.model_loading = False

        threading.Thread(target=_worker, name="rvc-loader", daemon=True).start()

    def list_devices(self) -> Dict[str, Any]:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        ports = find_cores3_ports()
        port_label = ports[0] if ports else "未插入，插入后自动连"
        inputs.append({"id": "cores3:auto", "name": f"CoreS3 硬件麦克风 (自动识别: {port_label})", "default": False})
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                inputs.append({"id": str(idx), "name": dev["name"], "default": idx == default_in})
            if dev["max_output_channels"] > 0:
                outputs.append({"id": str(idx), "name": dev["name"], "default": idx == default_out})
        return {"inputs": inputs, "outputs": outputs}

    def _push_input_pcm(self, pcm: np.ndarray, src_sr: int = 48000) -> None:
        if pcm.size == 0:
            return
        if src_sr != 48000:
            pcm = soxr.resample(pcm, src_sr, 48000, quality="MQ").astype(np.float32)
        with self._raw_in_lock:
            combined = np.concatenate((self._raw_in_48k, pcm))
            if combined.shape[0] > 19200:  # cap at 400ms
                combined = combined[-19200:]
            self._raw_in_48k = combined
        self._new_audio_evt.set()

    def _mic_in_callback(self, indata, frames, time_info, status) -> None:
        self._push_input_pcm(indata[:, 0].copy(), 48000)

    def _out_callback(self, outdata, frames, time_info, status) -> None:
        if self.muted:
            outdata.fill(0.0)
            return
        with self._out_lock:
            avail = self._out_buf.shape[0]
            if avail >= frames:
                outdata[:, 0] = self._out_buf[:frames]
                self._out_buf = self._out_buf[frames:]
                return
            if avail > 0:
                outdata[:avail, 0] = self._out_buf
                outdata[avail:, 0] = 0.0
                self._out_buf = np.zeros(0, dtype=np.float32)
                return
        outdata.fill(0.0)

    def _mon_callback(self, outdata, frames, time_info, status) -> None:
        if self.muted or not self.mon_enabled:
            outdata.fill(0.0)
            return
        with self._mon_lock:
            avail = self._mon_buf.shape[0]
            if avail >= frames:
                outdata[:, 0] = self._mon_buf[:frames]
                self._mon_buf = self._mon_buf[frames:]
                return
            if avail > 0:
                outdata[:avail, 0] = self._mon_buf
                outdata[avail:, 0] = 0.0
                self._mon_buf = np.zeros(0, dtype=np.float32)
                return
        outdata.fill(0.0)

    def _push_out(self, chunk_48k: np.ndarray) -> None:
        if chunk_48k.size == 0:
            return
        chunk_48k = np.nan_to_num(chunk_48k, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        board = self.post_board
        if board is not None and not self.bypass:
            chunk_48k = board(chunk_48k, self.sr, reset=False)
        gain = float(10.0 ** (self.gain_db / 20.0))
        chunk_48k = np.tanh(chunk_48k * gain * 0.9).astype(np.float32)
        self.out_peak_db = 20.0 * math.log10(max(float(np.max(np.abs(chunk_48k))), 1e-5))
        max_out = int(self.sr * 0.30)
        with self._out_lock:
            combined = np.concatenate((self._out_buf, chunk_48k))
            if combined.shape[0] > max_out:
                combined = combined[-max_out:]
            self._out_buf = combined
        if self._mon_stream is not None and self.mon_enabled:
            with self._mon_lock:
                mcomb = np.concatenate((self._mon_buf, chunk_48k))
                if mcomb.shape[0] > max_out:
                    mcomb = mcomb[-max_out:]
                self._mon_buf = mcomb

    def _worker_loop(self) -> None:
        while not self._stop_worker.is_set():
            self._new_audio_evt.wait(timeout=0.02)
            self._new_audio_evt.clear()

            with self._raw_in_lock:
                if self._raw_in_48k.size == 0:
                    continue
                raw48 = self._raw_in_48k
                self._raw_in_48k = np.zeros(0, dtype=np.float32)

            peak = float(np.max(np.abs(raw48)))
            self.peak_db = 20.0 * math.log10(max(peak, 1e-5))

            if self.ai_denoise:
                self._rn_in_buf = np.concatenate((self._rn_in_buf, raw48))
                clean_chunks = []
                while self._rn_in_buf.shape[0] >= 480:
                    frame = self._rn_in_buf[:480]
                    self._rn_in_buf = self._rn_in_buf[480:]
                    i16 = np.clip(frame * 32767.0, -32768.0, 32767.0).astype(np.int16)[None, :]
                    res = list(self._rnnoise.denoise_chunk(i16))
                    if res:
                        p_arr, out_i16 = res[0]
                        self.vad_prob = float(np.asarray(p_arr).reshape(-1)[0])
                        clean_chunks.append(out_i16[0].astype(np.float32) / 32768.0)
                if not clean_chunks:
                    continue
                proc48 = np.concatenate(clean_chunks)
            else:
                self.vad_prob = 1.0 if peak > 0.008 else 0.0
                proc48 = raw48

            if self.bypass:
                self._push_out(proc48)
                self.infer_ms = 0.0
                self.rtf = 0.0
                continue

            self._pending_48k = np.concatenate((self._pending_48k, proc48))
            bf = self.block_frame
            while self._pending_48k.shape[0] >= bf:
                block = self._pending_48k[:bf]
                self._pending_48k = self._pending_48k[bf:]

                # Only skip pure dead silence; NEVER drop quiet unvoiced consonants (p/t/k/s/sh/f/h)
                rms = float(np.sqrt(np.mean(block * block)))
                if self.ai_gate and self.vad_prob < self.ai_gate_thresh and rms < 0.0012:
                    self.infer_ms = 0.0
                    self.rtf = 0.0
                    continue

                # Gentle AGC for quiet CoreS3 mic
                b_peak = float(np.max(np.abs(block)))
                if 0.001 < b_peak < 0.20:
                    block = np.clip(block * min(3.5, 0.30 / b_peak), -0.95, 0.95)

                with self.vc_lock:
                    vc = self.vc
                    if vc is None:
                        continue
                    t0 = time.perf_counter()
                    try:
                        res = vc.process_audio(
                            block,
                            f0_up_key=int(self.pitch),
                            index_rate=float(self.index_rate),
                            protect=float(self.protect),
                            volume_envelope=float(self.volume_env),
                            use_phase_vocoder=True,
                        )
                        out_48k = res[0] if isinstance(res, tuple) else res
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        self.infer_ms = dt_ms
                        self.rtf = dt_ms / float(self.block_ms)
                        self._push_out(out_48k)
                    except Exception as exc:
                        self.last_error = f"RVC 推理异常: {exc}"

    def start(self, in_dev: Any = "__keep__", out_dev: Any = "__keep__", mon_dev: Any = "__keep__") -> Dict[str, Any]:
        if self.vc is None:
            self.last_error = "请先上传/导入训练好的 .pth 或 husband_voice_rvc.zip 模型"
            return self.status()
        self.stop()
        if in_dev != "__keep__":
            self.in_dev = None if in_dev in (None, "") else (in_dev if str(in_dev).startswith("cores3:") else int(in_dev))
        if out_dev != "__keep__":
            self.out_dev = None if out_dev in (None, "") else int(out_dev)
        if mon_dev != "__keep__":
            self.mon_dev = None if mon_dev in (None, "") else int(mon_dev)
        # Sanitize stale device indices from unrefreshed browser tabs
        devs = sd.query_devices()
        if isinstance(self.out_dev, int) and (self.out_dev < 0 or self.out_dev >= len(devs) or devs[self.out_dev]["max_output_channels"] <= 0):
            self.out_dev = self._find_blackhole_out()
        if isinstance(self.mon_dev, int) and (self.mon_dev < 0 or self.mon_dev >= len(devs) or devs[self.mon_dev]["max_output_channels"] <= 0):
            self.mon_dev = None
        if isinstance(self.in_dev, int) and (self.in_dev < 0 or self.in_dev >= len(devs) or devs[self.in_dev]["max_input_channels"] <= 0):
            self.in_dev = "cores3:auto" if find_cores3_ports() else None

        self.muted = False
        self.last_error = ""
        self._raw_in_48k = np.zeros(0, dtype=np.float32)
        self._pending_48k = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._mon_buf = np.zeros(0, dtype=np.float32)
        self._rnnoise = RNNoise(sample_rate=48000)
        self._rn_in_buf = np.zeros(0, dtype=np.float32)

        try:
            self._out_stream = sd.OutputStream(
                device=self.out_dev,
                samplerate=self.sr,
                blocksize=self.out_block,
                dtype="float32",
                channels=1,
                latency="low",
                callback=self._out_callback,
            )
            self._out_stream.start()

            # Open secondary headphone monitor stream ONLY when enabled and distinct from primary output
            if self.mon_enabled and self.mon_dev != self.out_dev:
                try:
                    self._mon_stream = sd.OutputStream(
                        device=self.mon_dev,
                        samplerate=self.sr,
                        blocksize=self.out_block,
                        dtype="float32",
                        channels=1,
                        latency="low",
                        callback=self._mon_callback,
                    )
                    self._mon_stream.start()
                except Exception as mon_exc:
                    msg = str(mon_exc)
                    if "-9986" in msg or "Invalid device" in msg or "Error querying device" in msg:
                        self.trigger_clean_restart(auto_start=True)
                        return self.status()
                    self.last_error = f"耳机监听通道打开失败（主输出正常）: {mon_exc}"
                    self._mon_stream = None

            if isinstance(self.in_dev, str) and self.in_dev.startswith("cores3:"):
                self._cores3 = CoreS3SerialReader(self._push_input_pcm)
                self._cores3.start()
            else:
                self._in_stream = sd.InputStream(
                    device=self.in_dev,
                    samplerate=self.sr,
                    blocksize=self.out_block,
                    dtype="float32",
                    channels=1,
                    latency="low",
                    callback=self._mic_in_callback,
                )
                self._in_stream.start()

            self._stop_worker.clear()
            self._worker_thread = threading.Thread(target=self._worker_loop, name="rvc-worker", daemon=True)
            self._worker_thread.start()
            self.running = True
        except Exception as exc:
            err = str(exc)
            self.stop()
            if "-9986" in err or "Invalid device" in err or "Error querying device" in err:
                self.trigger_clean_restart(auto_start=True)
                return self.status()
            self.last_error = err
        return self.status()

    def trigger_clean_restart(self, auto_start: bool = False) -> None:
        """Safely re-exec process to refresh macOS CoreAudio/PortAudio device table without SIGSEGV."""
        if self._restarting:
            return
        self._restarting = True
        self.last_error = "检测到蓝牙/音频设备变化，正在自动重扫设备（约 3 秒）..."

        def _do_exec():
            time.sleep(0.25)
            self.stop()
            if SERVER_REF is not None:
                try:
                    SERVER_REF.server_close()
                except Exception:
                    pass
            args = [sys.executable, os.path.join(LAB_DIR, "rvc_web.py")]
            if auto_start:
                args.append("--auto-start")
            os.execv(sys.executable, args)

        threading.Thread(target=_do_exec, daemon=True).start()

    def stop(self) -> Dict[str, Any]:
        self._stop_worker.set()
        self._new_audio_evt.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None
        if self._cores3 is not None:
            self._cores3.stop()
            self._cores3 = None
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None
        if self._out_stream is not None:
            try:
                self._out_stream.stop()
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None
        if self._mon_stream is not None:
            try:
                self._mon_stream.stop()
                self._mon_stream.close()
            except Exception:
                pass
            self._mon_stream = None
        self.running = False
        self.peak_db = -90.0
        self.out_peak_db = -90.0
        self.vad_prob = 0.0
        self.infer_ms = 0.0
        self.rtf = 0.0
        return self.status()

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        need_restart = False
        if "pitch" in payload:
            self.pitch = max(-16, min(16, int(payload["pitch"])))
        if "index_rate" in payload:
            self.index_rate = max(0.0, min(1.0, float(payload["index_rate"])))
        if "protect" in payload:
            self.protect = max(0.0, min(0.5, float(payload["protect"])))
        if "ai_denoise" in payload:
            self.ai_denoise = bool(payload["ai_denoise"])
        if "ai_gate" in payload:
            self.ai_gate = bool(payload["ai_gate"])
        if "gain_db" in payload:
            self.gain_db = max(-6.0, min(12.0, float(payload["gain_db"])))
        if "post_fx" in payload:
            self.post_fx_name = str(payload["post_fx"])
            self.post_board = build_post_fx(self.post_fx_name)
        if "bypass" in payload:
            self.bypass = bool(payload["bypass"])
        if "muted" in payload:
            self.muted = bool(payload["muted"])
        if "model_pth" in payload and payload["model_pth"]:
            self.load_model_async(payload["model_pth"], payload.get("model_index"))
        if "in_dev" in payload:
            new_in = None if payload["in_dev"] in (None, "") else (
                payload["in_dev"] if str(payload["in_dev"]).startswith("cores3:") else int(payload["in_dev"])
            )
            if new_in != self.in_dev:
                self.in_dev = new_in
                need_restart = self.running
        if "out_dev" in payload:
            new_out = None if payload["out_dev"] in (None, "") else int(payload["out_dev"])
            if new_out != self.out_dev:
                self.out_dev = new_out
                need_restart = self.running
        if "mon_dev" in payload:
            new_mon = None if payload["mon_dev"] in (None, "") else int(payload["mon_dev"])
            if new_mon != self.mon_dev:
                self.mon_dev = new_mon
                need_restart = self.running
        if "mon_enabled" in payload:
            new_en = bool(payload["mon_enabled"])
            if new_en != self.mon_enabled:
                self.mon_enabled = new_en
                need_restart = self.running
        if need_restart:
            return self.start(self.in_dev, self.out_dev, self.mon_dev)
        return self.status()

    def status(self) -> Dict[str, Any]:
        err = self.last_error
        if not err and self._cores3 and self._cores3.error:
            err = self._cores3.error
        return {
            "model_ready": self.vc is not None and not self.model_loading,
            "model_loading": self.model_loading,
            "model_status": self.model_status,
            "model_name": self.model_name,
            "models": self.list_models(),
            "running": self.running,
            "in_dev": None if self.in_dev is None else str(self.in_dev),
            "out_dev": None if self.out_dev is None else str(self.out_dev),
            "mon_dev": None if self.mon_dev is None else str(self.mon_dev),
            "mon_enabled": self.mon_enabled,
            "pitch": self.pitch,
            "index_rate": round(self.index_rate, 2),
            "protect": round(self.protect, 2),
            "ai_denoise": self.ai_denoise,
            "ai_gate": self.ai_gate,
            "post_fx": self.post_fx_name,
            "gain_db": round(self.gain_db, 1),
            "bypass": self.bypass,
            "muted": self.muted,
            "block_ms": self.block_ms,
            "peak_db": round(self.peak_db, 1),
            "out_peak_db": round(self.out_peak_db, 1),
            "vad_prob": round(self.vad_prob, 2),
            "infer_ms": round(self.infer_ms, 1),
            "rtf": round(self.rtf, 2),
            "cores3_pps": self._cores3.pps if self._cores3 else 0,
            "error": err,
        }


SERVER_REF: Optional[ThreadingHTTPServer] = None
ENGINE = RVCRealtimeEngine()

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RVC 本机实时变声 (F0 可唱歌 + 48kHz CoreS3)</title>
<style>
  :root {
    --bg: #0f131a; --card: #181e29; --card2: #202838; --border: #2c364b;
    --text: #e7ecf5; --muted: #8b98b2; --accent: #f97316; --green: #22c55e; --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    background: var(--bg); color: var(--text); padding: 24px; display: flex; justify-content: center;
  }
  .wrap { width: 100%; max-width: 780px; display: flex; flex-direction: column; gap: 16px; }
  .header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  h1 { margin: 0; font-size: 20px; font-weight: 600; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .btn-main {
    border: none; border-radius: 10px; padding: 12px 22px; font-size: 15px; font-weight: 600;
    cursor: pointer; color: #fff; background: var(--green); min-width: 175px;
  }
  .btn-main.stop { background: var(--red); }
  .btn-main:disabled { opacity: .5; cursor: not-allowed; }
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
  .upload-box {
    border: 1.5px dashed #475569; border-radius: 11px; padding: 14px; text-align: center;
    background: rgba(32,40,56,.6); cursor: pointer; margin-bottom: 10px;
  }
  .upload-box:hover { border-color: var(--accent); }
  .slider-row { display: flex; flex-direction: column; gap: 6px; margin-bottom: 14px; }
  .slider-row:last-child { margin-bottom: 0; }
  .slider-head { display: flex; justify-content: space-between; font-size: 13px; }
  input[type=range] { width: 100%; accent-color: var(--accent); }
  .meter-track { height: 10px; background: #0c1017; border-radius: 99px; overflow: hidden; border: 1px solid var(--border); }
  .meter-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #eab308 75%, #ef4444); transition: width .08s; }
  .stats { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-top: 10px; }
  .stats b { color: var(--text); }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 99px; font-size: 12px; background: var(--card2); border: 1px solid var(--border); }
  .badge.ok { border-color: var(--green); color: #86efac; }
  .err { font-size: 12px; color: #f87171; margin-top: 8px; display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>RVC 本机实时变声控制台（带实时 F0 · 可唱歌）</h1>
      <div class="sub">FCPE 音高追踪 + ContentVec + 单步 HiFi-GAN + 48kHz CoreS3 · 语气与旋律 100% 随本人</div>
    </div>
    <button id="toggleBtn" class="btn-main" disabled onclick="toggleRun()">等待载入模型</button>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:10px;">
      <span style="font-size:13px;color:var(--muted);">专属声线模型（Colab 第 4 步下载的 husband_voice_rvc.zip）</span>
      <span id="modelBadge" class="badge">等待模型</span>
    </div>
    <div class="upload-box" onclick="document.getElementById('modelFile').click()">
      <input id="modelFile" type="file" accept=".zip,.pth,.index" style="display:none" onchange="uploadModel(this)" />
      <div id="uploadText" style="font-size:14px;font-weight:600;">点击上传 husband_voice_rvc.zip（或单个 .pth / .index）</div>
      <div style="font-size:12px;color:var(--muted);margin-top:4px;">自动解压并载入 M4 MPS</div>
    </div>
    <div class="row">
      <button class="btn-sub active" onclick="importDownloads()">⚡ 一键从「下载」文件夹导入最新 RVC 模型</button>
      <select id="modelSel" onchange="selectModel(this.value)"></select>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:76px;">输入麦</label>
      <select id="inDev" onchange="updateParam({in_dev: this.value})"></select>
    </div>
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:76px;">主输出(虚拟麦)</label>
      <select id="outDev" onchange="updateParam({out_dev: this.value})"></select>
    </div>
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:76px;">耳机监听</label>
      <select id="monDev" onchange="updateParam({mon_dev: this.value})"></select>
      <button id="monBtn" class="btn-sub" onclick="toggleMon()">监听: 关</button>
      <button class="btn-sub" onclick="reinitDevices()">🔄 重扫蓝牙/USB设备</button>
    </div>
    <div style="font-size:12px;color:var(--muted);margin-bottom:10px;">
      全局接管所有软件：主输出选 <b>BlackHole 2ch</b> → Mac 系统设置/Discord 输入选 <b>BlackHole 2ch</b>；想自己听见就开「耳机监听」选耳机。
    </div>
    <div class="row">
      <button id="denoiseBtn" class="btn-sub active" onclick="toggleDenoise()">RNNoise 48k 人声提纯: 开</button>
      <button id="gateBtn" class="btn-sub active" onclick="toggleGate()">AI 噪声门限: 开</button>
      <button id="bypassBtn" class="btn-sub" onclick="toggleBypass()">原声直通对比</button>
      <button id="muteBtn" class="btn-sub" onclick="toggleMute()">静音输出</button>
    </div>
    <div id="errBox" class="err"></div>
  </div>

  <div class="card">
    <div class="slider-row">
      <div class="slider-head">
        <span>音高偏移 Pitch（女声转男声建议 -10 ~ -12 半音；同性别设 0；唱歌旋律完整保留）</span>
        <b id="pitchVal">-10 半音</b>
      </div>
      <input id="pitchRange" type="range" min="-16" max="16" step="1" value="-10"
             oninput="document.getElementById('pitchVal').textContent=(this.value>0?'+':'')+this.value+' 半音'"
             onchange="updateParam({pitch: parseInt(this.value, 10)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>音色检索权重 Index Rate（默认 0.0 最保中文声母清晰且最快；拉高会变慢并替换辅音）</span>
        <b id="idxVal">0.00</b>
      </div>
      <input id="idxRange" type="range" min="0" max="1" step="0.05" value="0.0"
             oninput="document.getElementById('idxVal').textContent=parseFloat(this.value).toFixed(2)"
             onchange="updateParam({index_rate: parseFloat(this.value)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>Voicelab 后级特效叠加（在 AI 声线之上实时叠空间/质感，零额外延迟）</span>
      </div>
      <div class="row" id="fxRow">
        <button class="btn-sub active" data-fx="none" onclick="updateParam({post_fx:'none'})">纯净人声</button>
        <button class="btn-sub" data-fx="bard" onclick="updateParam({post_fx:'bard'})">吟游诗人混响</button>
        <button class="btn-sub" data-fx="radio" onclick="updateParam({post_fx:'radio'})">对讲机电台</button>
        <button class="btn-sub" data-fx="demon" onclick="updateParam({post_fx:'demon'})">恶魔深渊</button>
      </div>
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">麦克风输入电平</div>
    <div class="meter-track"><div id="meterFill" class="meter-fill"></div></div>
    <div class="stats">
      <span>状态: <b id="stRun">已停止</b></span>
      <span>单块推理: <b id="stInfer">0.0 / 120 ms</b></span>
      <span>实时率 RTF (&lt;1 流畅): <b id="stRtf">0.00</b></span>
      <span>CoreS3 包率: <b id="stPps">0 pkt/s</b></span>
      <span>AI 人声: <b id="stVad">0%</b></span>
      <span>输出电平: <b id="stOut">-90 dB</b></span>
    </div>
  </div>
</div>

<script>
let state = null;
let modelSig = '';

async function api(path, body) {
  const opts = body ? { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  return await r.json();
}

async function loadDevices() {
  const d = await api('/api/devices');
  const inSel = document.getElementById('inDev');
  const outSel = document.getElementById('outDev');
  const monSel = document.getElementById('monDev');
  inSel.innerHTML = '<option value="">系统默认输入</option>' +
    d.inputs.map(x => `<option value="${x.id}">${x.name}${x.default ? ' (默认)' : ''}</option>`).join('');
  const outOpts = '<option value="">系统默认输出</option>' +
    d.outputs.map(x => `<option value="${x.id}">${x.name}${x.default ? ' (默认)' : ''}</option>`).join('');
  outSel.innerHTML = outOpts;
  monSel.innerHTML = outOpts;
  if (state) {
    inSel.value = state.in_dev === null ? '' : String(state.in_dev);
    outSel.value = state.out_dev === null ? '' : String(state.out_dev);
    monSel.value = state.mon_dev === null ? '' : String(state.mon_dev);
  }
}

async function importDownloads() {
  document.getElementById('uploadText').textContent = '正在从 ~/Downloads 导入...';
  render(await api('/api/import_downloads', {}));
}

async function uploadModel(input) {
  const file = input.files[0];
  if (!file) return;
  document.getElementById('uploadText').textContent = '正在上传并载入: ' + file.name + ' ...';
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  const s = await api('/api/upload_model', { filename: file.name, data_b64: btoa(bin) });
  render(s);
  input.value = '';
}

function selectModel(pth) {
  if (!state || !pth) return;
  const item = state.models.find(m => m.pth === pth);
  updateParam({ model_pth: pth, model_index: item ? item.index : null });
}

function render(s) {
  state = s;
  const badge = document.getElementById('modelBadge');
  badge.textContent = s.model_status;
  badge.className = 'badge' + (s.model_ready ? ' ok' : '');

  const btn = document.getElementById('toggleBtn');
  btn.disabled = !s.model_ready;
  btn.textContent = s.model_loading ? '载入模型中...' : (!s.model_ready ? '等待导入模型' : (s.running ? '■ 停止实时变声' : '▶ 启动实时变声'));
  btn.className = 'btn-main' + (s.running ? ' stop' : '');

  const sig = JSON.stringify(s.models);
  if (sig !== modelSig) {
    modelSig = sig;
    const sel = document.getElementById('modelSel');
    sel.innerHTML = s.models.length
      ? s.models.map(m => `<option value="${m.pth}">${m.name}</option>`).join('')
      : '<option value="">尚未导入 .pth 模型</option>';
  }

  const monBtn = document.getElementById('monBtn');
  monBtn.classList.toggle('active', s.mon_enabled);
  monBtn.textContent = '监听: ' + (s.mon_enabled ? '开' : '关');

  document.getElementById('denoiseBtn').classList.toggle('active', s.ai_denoise);
  document.getElementById('denoiseBtn').textContent = 'RNNoise 48k 人声提纯: ' + (s.ai_denoise ? '开' : '关');
  document.getElementById('gateBtn').classList.toggle('active', s.ai_gate);
  document.getElementById('gateBtn').textContent = 'AI 噪声门限: ' + (s.ai_gate ? '开' : '关');
  document.getElementById('bypassBtn').classList.toggle('active', s.bypass);
  const mBtn = document.getElementById('muteBtn');
  mBtn.classList.toggle('danger', s.muted);
  mBtn.textContent = s.muted ? '已静音（点击恢复）' : '静音输出';

  for (const el of document.querySelectorAll('#fxRow button')) {
    el.classList.toggle('active', el.dataset.fx === s.post_fx);
  }

  const pct = Math.max(0, Math.min(100, ((s.peak_db + 65) / 65) * 100));
  document.getElementById('meterFill').style.width = pct + '%';
  document.getElementById('stRun').textContent = s.running ? (s.muted ? '静音中' : (s.bypass ? '原声直通' : 'RVC 实时变声中')) : '已停止';
  document.getElementById('stInfer').textContent = `${s.infer_ms.toFixed(1)} / ${s.block_ms} ms`;
  document.getElementById('stRtf').textContent = s.rtf.toFixed(2);
  document.getElementById('stPps').textContent = `${s.cores3_pps} pkt/s`;
  document.getElementById('stVad').textContent = `${Math.round(s.vad_prob * 100)}%`;
  document.getElementById('stOut').textContent = `${s.out_peak_db.toFixed(1)} dB`;

  const err = document.getElementById('errBox');
  if (s.error) { err.style.display = 'block'; err.textContent = '提示/错误: ' + s.error; }
  else { err.style.display = 'none'; }
}

async function reinitDevices() {
  document.getElementById('errBox').style.display = 'block';
  document.getElementById('errBox').textContent = '正在重扫蓝牙耳机与 CoreS3 设备（约 3 秒）...';
  try { await api('/api/reinit_audio', { auto_start: !!(state && state.running) }); } catch (_) {}
  setTimeout(async () => {
    for (let i = 0; i < 15; i++) {
      try {
        const s = await api('/api/status');
        render(s);
        await loadDevices();
        return;
      } catch (_) {}
      await new Promise(r => setTimeout(r, 400));
    }
  }, 1200);
}

async function toggleRun() {
  if (!state || !state.running) {
    const inVal = document.getElementById('inDev').value;
    const outVal = document.getElementById('outDev').value;
    const monVal = document.getElementById('monDev').value;
    render(await api('/api/start', {
      in_dev: inVal === '' ? null : inVal,
      out_dev: outVal === '' ? null : outVal,
      mon_dev: monVal === '' ? null : monVal,
    }));
  } else {
    render(await api('/api/stop', {}));
  }
}

async function updateParam(patch) { render(await api('/api/update', patch)); }
function toggleMon() { if (state) updateParam({mon_enabled: !state.mon_enabled}); }
function toggleDenoise() { if (state) updateParam({ai_denoise: !state.ai_denoise}); }
function toggleGate() { if (state) updateParam({ai_gate: !state.ai_gate}); }
function toggleBypass() { if (state) updateParam({bypass: !state.bypass}); }
function toggleMute() { if (state) updateParam({muted: !state.muted}); }

(async function init() {
  render(await api('/api/status'));
  await loadDevices();
  setInterval(async () => {
    try { render(await api('/api/status')); } catch (_) {}
  }, 200);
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
                ENGINE.start(
                    payload.get("in_dev", "__keep__"),
                    payload.get("out_dev", "__keep__"),
                    payload.get("mon_dev", "__keep__"),
                )
            )
        elif self.path == "/api/stop":
            self._send_json(ENGINE.stop())
        elif self.path == "/api/update":
            self._send_json(ENGINE.update(payload))
        elif self.path == "/api/reinit_audio":
            ENGINE.trigger_clean_restart(auto_start=bool(payload.get("auto_start", False)))
            self._send_json(ENGINE.status())
        elif self.path == "/api/import_downloads":
            self._send_json(ENGINE.import_from_downloads())
        elif self.path == "/api/upload_model":
            try:
                raw = base64.b64decode(payload.get("data_b64", ""))
                self._send_json(ENGINE.save_uploaded_model(payload.get("filename", "model.zip"), raw))
            except Exception as exc:
                ENGINE.last_error = f"上传失败: {exc}"
                self._send_json(ENGINE.status(), code=400)
        else:
            self.send_error(404)


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    global SERVER_REF
    port = 8769
    server = ReusableHTTPServer(("127.0.0.1", port), Handler)
    SERVER_REF = server
    print(f"RVC 本机实时变声控制台已启动: http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
