#!/usr/bin/env python3
"""
Local Zero-Shot Real-Time AI Voice Conversion Web UI (Seed-VC on Apple Silicon MPS).
- Upload ANY 3-15s reference voice (WAV/MP3/M4A/FLAC) -> real-time timbre conversion, zero training, zero ASR.
- Supports CoreS3 USB serial mic (/dev/cu.usbmodem*) + macOS CoreAudio mics.
- Includes RNNoise neural vocal isolation before VC so background noise never corrupts the AI output.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Union

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import librosa
import numpy as np
import serial
import sounddevice as sd
import soxr
import torch
import torchaudio
import yaml
from pyrnnoise import RNNoise

SEEDVC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SEEDVC_DIR)

from hf_utils import load_custom_model_from_hf
from modules.audio import mel_spectrogram
from modules.campplus.DTDNN import CAMPPlus
from modules.commons import build_model, load_checkpoint, recursive_munch

CORES3_MAGIC = b"\xAA\x55"
PKT_HELLO = 0x01
PKT_AUDIO_PCM = 0x04
PKT_PING = 0x10
PKT_SET_STATE = 0x15
PKT_SET_PTT = 0x17

UPLOAD_DIR = os.path.join(SEEDVC_DIR, "user_references")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _pack_cores3(pkt_type: int, payload: bytes = b"") -> bytes:
    return CORES3_MAGIC + struct.pack("<BH", pkt_type, len(payload)) + payload


def find_cores3_ports() -> List[str]:
    return sorted(glob.glob("/dev/cu.usbmodem*"))


def load_audio_mono(path: str, target_sr: int) -> np.ndarray:
    """Decode WAV/MP3/M4A/FLAC/OGG reliably using PyAV or librosa."""
    try:
        import av

        container = av.open(path)
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        chunks = []
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray()[0])
        container.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass
    wav, _ = librosa.load(path, sr=target_sr, mono=True)
    return wav.astype(np.float32)


class CoreS3SerialReader:
    """Streams native 48kHz (or legacy 16kHz) float32 mono PCM from CoreS3 with auto-reconnect."""

    def __init__(self, port: str, on_pcm) -> None:
        self.port = port
        self.on_pcm = on_pcm  # callback(samples_f32, sample_rate)
        self.sample_rate: int = 48000
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._ser: Optional[serial.Serial] = None
        self.error: str = ""
        self.pps: int = 0

    def start(self) -> None:
        self._close_ser()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="cores3-vc-in", daemon=True)
        self._thread.start()

    def _close_ser(self) -> None:
        ser = self._ser
        self._ser = None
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

    def stop(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._close_ser()
        self.pps = 0

    def _loop(self) -> None:
        raw_buf = bytearray()
        last_ka = time.time()
        pkt_ts = time.time()
        last_rx = time.time()
        pkt_cnt = 0
        while not self._stop.is_set():
            now = time.time()
            # Open or reconnect cleanly (always closing any prior handle first so FDs never leak!)
            if self._ser is None or (now - last_rx > 3.5):
                self._close_ser()
                try:
                    ports = find_cores3_ports()
                    if not ports:
                        self.error = "未检测到 CoreS3 USB 串口，请重新插拔"
                        time.sleep(0.5)
                        continue
                    self.port = ports[0]
                    ser = serial.Serial(self.port, 921600, timeout=0.02)
                    self._ser = ser
                    ser.reset_input_buffer()
                    ser.write(_pack_cores3(PKT_PING))
                    ser.write(_pack_cores3(PKT_SET_PTT, b"\x01"))
                    ser.write(_pack_cores3(PKT_SET_STATE, struct.pack("<BB", 1, 50)))
                    ser.flush()
                    raw_buf.clear()
                    self.error = ""
                    last_ka = time.time()
                    last_rx = time.time()
                except Exception as exc:
                    self.error = f"CoreS3 串口打开失败: {exc}"
                    self._close_ser()
                    time.sleep(0.5)
                    continue

            ser = self._ser
            if now - pkt_ts >= 1.0:
                self.pps = pkt_cnt
                pkt_cnt = 0
                pkt_ts = now
            try:
                chunk = ser.read(8192)
            except Exception as exc:
                self.error = f"CoreS3 串口读取异常，正在重连: {exc}"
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


class SeedVCEngine:
    def __init__(self) -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model_ready = False
        self.model_status = "正在加载 Seed-VC MPS 模型..."
        self.model_error = ""

        # Model handles
        self.model = None
        self.campplus = None
        self.vocoder_fn = None
        self.w2v = None
        self.fe = None
        self.to_mel = None
        self.sr = 22050
        self.hop_length = 256

        # Reference voice conditioning cache
        self.ref_lock = threading.Lock()
        self.ref_path: Optional[str] = None
        self.ref_name: str = ""
        self.prompt_cond = None
        self.mel2 = None
        self.style2 = None

        # Audio / VC parameters
        ports = find_cores3_ports()
        self.in_dev: Optional[Union[int, str]] = f"cores3:{ports[0]}" if ports else None
        self.out_dev: Optional[int] = None
        # Native 48000Hz CoreAudio output (AirPods Pro native rate) fed by stateful ResampleStream(22050->48000)
        self.out_sr = 48000
        self.out_block = 480  # 10ms

        self.diffusion_steps = 6  # 6 steps @ 280ms block ~= 180-210ms on M4 MPS (smooth & real-time)
        self.cfg_rate = 0.7
        self.block_sec = 0.28  # 280ms VC block
        self.ai_denoise = False  # Off by default to keep voice natural; toggle on if room is noisy
        self.vad_gate = True
        self.vad_thresh = 0.20
        self.bypass = False
        self.muted = False
        self.gain_db = 3.0

        # Streaming state
        self.running = False
        self._stop_worker = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._in_stream: Optional[sd.InputStream] = None
        self._out_stream: Optional[sd.OutputStream] = None
        self._cores3: Optional[CoreS3SerialReader] = None

        # RNNoise 48kHz denoiser + stateful resamplers (never stateless per chunk!)
        self._rnnoise = RNNoise(sample_rate=48000)
        self._rn_in_buf = np.zeros(0, dtype=np.float32)
        self._down_48_16 = soxr.ResampleStream(48000, 16000, num_channels=1, dtype="float32", quality="MQ")
        self._up_22_48 = soxr.ResampleStream(22050, 48000, num_channels=1, dtype="float32", quality="MQ")
        self._raw_in_lock = threading.Lock()
        self._raw_in_48k = np.zeros(0, dtype=np.float32)
        self.gain_db = 0.0  # Default 0 dB to prevent clipping/喷麦
        self.out_peak_db = -90.0

        # 16kHz rolling context (2.0s) + new-audio accumulator
        self._ctx_len = int(16000 * 2.0)
        self._ctx_16k = np.zeros(self._ctx_len, dtype=np.float32)
        self._in_lock = threading.Lock()
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._new_audio_evt = threading.Event()

        # 22050Hz output ring buffer + true SOLA overlap-add buffer
        self._out_lock = threading.Lock()
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._sola_buf_len = int(22050 * 0.04)     # 40ms = 882 samples
        self._sola_search_len = int(22050 * 0.015)  # 15ms = 330 samples
        self._sola_buf = np.zeros(self._sola_buf_len, dtype=np.float32)
        t_fade = np.linspace(0.0, 0.5 * np.pi, self._sola_buf_len, dtype=np.float32)
        self._fade_in = np.sin(t_fade) ** 2
        self._fade_out = np.cos(t_fade) ** 2

        # Telemetry
        self.peak_db = -90.0
        self.vad_prob = 0.0
        self.last_infer_ms = 0.0
        self.rtf = 0.0
        self.last_error = ""

        # Start async model loading immediately
        threading.Thread(target=self._load_models, name="seedvc-loader", daemon=True).start()

    def _load_models(self) -> None:
        try:
            t0 = time.time()
            self.model_status = "正在加载 DiT 声学转换模型..."
            dit_ckpt, dit_cfg = load_custom_model_from_hf(
                "Plachta/Seed-VC",
                "DiT_uvit_tat_xlsr_ema.pth",
                "config_dit_mel_seed_uvit_xlsr_tiny.yml",
            )
            config = yaml.safe_load(open(dit_cfg, "r"))
            model_params = recursive_munch(config["model_params"])
            model_params.dit_type = "DiT"
            self.sr = config["preprocess_params"]["sr"]
            self.hop_length = config["preprocess_params"]["spect_params"]["hop_length"]

            model = build_model(model_params, stage="DiT")
            model, _, _, _ = load_checkpoint(
                model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
            )
            for k in model:
                model[k].eval().to(self.device)
            model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            self.model = model

            self.model_status = "正在加载中文声纹编码器 (CAMPPlus)..."
            local_camp = os.path.join(SEEDVC_DIR, "campplus_cn_common.bin")
            camp_path = local_camp if os.path.exists(local_camp) else load_custom_model_from_hf(
                "funasr/campplus", "campplus_cn_common.bin", config_filename=None
            )
            camp = CAMPPlus(feat_dim=80, embedding_size=192)
            camp.load_state_dict(torch.load(camp_path, map_location="cpu"))
            self.campplus = camp.eval().to(self.device)

            self.model_status = "正在加载声码器 (HiFT)..."
            from modules.hifigan.f0_predictor import ConvRNNF0Predictor
            from modules.hifigan.generator import HiFTGenerator

            hift_cfg = yaml.safe_load(open(os.path.join(SEEDVC_DIR, "configs/hifigan.yml"), "r"))
            hift_gen = HiFTGenerator(
                **hift_cfg["hift"], f0_predictor=ConvRNNF0Predictor(**hift_cfg["f0_predictor"])
            )
            hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", "hift.pt", None)
            hift_gen.load_state_dict(torch.load(hift_path, map_location="cpu"))
            self.vocoder_fn = hift_gen.eval().to(self.device)

            self.model_status = "正在加载 XLSR 语义特征编码器..."
            from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

            tok_name = config["model_params"]["speech_tokenizer"]["name"]
            out_layer = config["model_params"]["speech_tokenizer"]["output_layer"]
            self.fe = Wav2Vec2FeatureExtractor.from_pretrained(tok_name)
            w2v = Wav2Vec2Model.from_pretrained(tok_name)
            w2v.encoder.layers = w2v.encoder.layers[:out_layer]
            self.w2v = w2v.to(self.device).eval().half()

            mel_fn_args = {
                "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
                "win_size": config["preprocess_params"]["spect_params"]["win_length"],
                "hop_size": self.hop_length,
                "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
                "sampling_rate": self.sr,
                "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
                "fmax": None,
                "center": False,
            }
            self.to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

            # Preload first available reference voice
            refs = self.list_references()
            if refs:
                self.set_reference(refs[0]["path"])

            self.model_ready = True
            self.model_status = f"Seed-VC MPS 就绪 ({time.time() - t0:.1f}s)"
        except Exception as exc:
            self.model_error = str(exc)
            self.model_status = f"模型加载失败: {exc}"

    @torch.no_grad()
    def _semantic_fn(self, waves_16k: torch.Tensor) -> torch.Tensor:
        inp = self.fe(
            [waves_16k[0].cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
            padding=True,
            sampling_rate=16000,
        ).to(self.device)
        return self.w2v(inp.input_values.half()).last_hidden_state.float()

    def list_references(self) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        # User uploaded references first
        for p in sorted(glob.glob(os.path.join(UPLOAD_DIR, "*")), key=os.path.getmtime, reverse=True):
            if os.path.isfile(p):
                items.append({"name": f"[已上传] {os.path.basename(p)}", "path": p})
        # Built-in example references
        for p in sorted(glob.glob(os.path.join(SEEDVC_DIR, "examples/reference/*"))):
            if os.path.isfile(p) and p.lower().endswith((".wav", ".mp3", ".flac", ".m4a")):
                items.append({"name": f"[示例] {os.path.basename(p)}", "path": p})
        return items

    @torch.no_grad()
    def set_reference(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"参考音频不存在: {path}")
        wav = load_audio_mono(path, self.sr)
        # Trim silence and select the loudest 2.5-second window for fast, crisp DiT conditioning
        wav_trim, _ = librosa.effects.trim(wav, top_db=25)
        if wav_trim.size >= int(self.sr * 1.0):
            wav = wav_trim
        win_len = int(self.sr * 2.5)
        if wav.size > win_len:
            hop = int(self.sr * 0.25)
            best_start = 0
            best_rms = -1.0
            for start in range(0, wav.size - win_len + 1, hop):
                seg = wav[start : start + win_len]
                rms = float(np.sqrt(np.mean(seg * seg)))
                if rms > best_rms:
                    best_rms = rms
                    best_start = start
            wav = wav[best_start : best_start + win_len]
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 1e-4:
            wav = wav / peak * 0.85

        ref_t = torch.from_numpy(wav).to(self.device)
        ref_16k = torchaudio.functional.resample(ref_t, self.sr, 16000)

        S_ori = self._semantic_fn(ref_16k.unsqueeze(0))
        feat2 = torchaudio.compliance.kaldi.fbank(
            ref_16k.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = self.campplus(feat2.unsqueeze(0))
        mel2 = self.to_mel(ref_t.unsqueeze(0))
        t2_len = torch.LongTensor([mel2.size(2)]).to(self.device)
        prompt_cond = self.model.length_regulator(S_ori, ylens=t2_len, n_quantizers=3, f0=None)[0]

        with self.ref_lock:
            self.ref_path = path
            self.ref_name = os.path.basename(path)
            self.prompt_cond = prompt_cond
            self.mel2 = mel2
            self.style2 = style2
        return self.status()

    def save_uploaded_reference(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        safe = "".join(c for c in os.path.basename(filename) if c.isalnum() or c in "._-（）() ")
        if not safe:
            safe = f"ref_{int(time.time())}.wav"
        dst = os.path.join(UPLOAD_DIR, safe)
        with open(dst, "wb") as f:
            f.write(raw_bytes)
        if self.model_ready:
            return self.set_reference(dst)
        return self.status()

    def list_devices(self, refresh: bool = False) -> Dict[str, Any]:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        inputs: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []
        for port in find_cores3_ports():
            inputs.append({"id": f"cores3:{port}", "name": f"CoreS3 硬件麦克风 ({port})", "default": False})
        for idx, dev in enumerate(devices):
            if dev["max_input_channels"] > 0:
                inputs.append({"id": str(idx), "name": dev["name"], "default": idx == default_in})
            if dev["max_output_channels"] > 0:
                outputs.append({"id": str(idx), "name": dev["name"], "default": idx == default_out})
        return {"inputs": inputs, "outputs": outputs}

    def _push_input_pcm(self, pcm: np.ndarray, src_sr: int = 48000) -> None:
        """Fast, lock-minimal ingestion (safe to call from CoreAudio callback or CoreS3 thread)."""
        if pcm.size == 0:
            return
        if src_sr != 48000:
            pcm = soxr.resample(pcm, src_sr, 48000, quality="MQ").astype(np.float32)
        with self._raw_in_lock:
            combined = np.concatenate((self._raw_in_48k, pcm))
            # Cap raw 48k backlog to 0.5s
            if combined.shape[0] > 24000:
                combined = combined[-24000:]
            self._raw_in_48k = combined
        self._new_audio_evt.set()

    def _drain_raw_to_16k(self) -> None:
        """Runs in worker thread (never blocks audio callback). Uses stateful ResampleStream."""
        with self._raw_in_lock:
            if self._raw_in_48k.size == 0:
                return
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
                return
            proc48 = np.concatenate(clean_chunks)
        else:
            self.vad_prob = 1.0 if peak > 0.008 else 0.0
            proc48 = raw48

        if self.bypass:
            self._push_raw_48k(proc48)
            self.last_infer_ms = 0.0
            self.rtf = 0.0
            return

        pcm_16k = self._down_48_16.resample_chunk(proc48).astype(np.float32)
        with self._in_lock:
            self._pending_16k = np.concatenate((self._pending_16k, pcm_16k))
            max_pend = int(16000 * self.block_sec * 1.6)
            if self._pending_16k.shape[0] > max_pend:
                self._pending_16k = self._pending_16k[-max_pend:]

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

    def _sola_stitch_and_push(self, seg_22k: np.ndarray, block_samples: int) -> None:
        """
        True SOLA (Synchronized Overlap-Add) at native 22050Hz:
        Expects seg_22k of length >= block_samples + sola_buf_len + sola_search_len.
        Finds best phase alignment offset in [0..sola_search_len], crossfades ONLY the
        40ms overlap region with _sola_buf, saves the next 40ms tail, and emits exact block_samples.
        """
        sb = self._sola_buf_len
        ss = self._sola_search_len
        need = block_samples + sb + ss
        if seg_22k.shape[0] < need:
            seg_22k = np.pad(seg_22k, (0, need - seg_22k.shape[0]))

        # Guard against any NaN/Inf before SOLA so _sola_buf can never be poisoned
        seg_22k = np.nan_to_num(seg_22k, nan=0.0, posinf=0.0, neginf=0.0)
        ref = np.nan_to_num(self._sola_buf, nan=0.0, posinf=0.0, neginf=0.0)
        ref_norm = float(np.dot(ref, ref))
        best_off = 0
        if ref_norm > 1e-6:
            best_score = -1e18
            for off in range(0, ss + 1, 2):
                cand = seg_22k[off : off + sb]
                denom = math.sqrt(float(np.dot(cand, cand)) * ref_norm) + 1e-8
                score = float(np.dot(cand, ref)) / denom
                if score > best_score:
                    best_score = score
                    best_off = off

        aligned = seg_22k[best_off : best_off + block_samples + sb].copy()
        aligned[:sb] = aligned[:sb] * self._fade_in + ref * self._fade_out
        self._sola_buf = aligned[block_samples : block_samples + sb].copy()
        out_block_22k = aligned[:block_samples]

        # Stateful continuous 22050 -> 48000 upsampling (zero chunk boundary clicks, AirPods native 48kHz!)
        out_block_48k = self._up_22_48.resample_chunk(out_block_22k).astype(np.float32)
        out_block_48k = np.nan_to_num(out_block_48k, nan=0.0, posinf=0.0, neginf=0.0)
        gain = float(10.0 ** (self.gain_db / 20.0))
        out_block_48k = np.tanh(out_block_48k * gain * 0.85).astype(np.float32)
        if out_block_48k.size > 0:
            self.out_peak_db = 20.0 * math.log10(max(float(np.max(np.abs(out_block_48k))), 1e-5))

        with self._out_lock:
            combined = np.concatenate((self._out_buf, out_block_48k))
            max_out = int(self.out_sr * 0.55)
            if combined.shape[0] > max_out:
                combined = combined[-max_out:]
            self._out_buf = combined

    def _push_raw_48k(self, chunk_48k: np.ndarray) -> None:
        gain = float(10.0 ** (self.gain_db / 20.0))
        chunk_48k = np.tanh(chunk_48k * gain * 0.85).astype(np.float32)
        if chunk_48k.size > 0:
            self.out_peak_db = 20.0 * math.log10(max(float(np.max(np.abs(chunk_48k))), 1e-5))
        with self._out_lock:
            combined = np.concatenate((self._out_buf, chunk_48k))
            max_out = int(self.out_sr * 0.55)
            if combined.shape[0] > max_out:
                combined = combined[-max_out:]
            self._out_buf = combined

    @torch.no_grad()
    def _vc_worker_loop(self) -> None:
        ce_dit_diff = 1.35  # leaves ~0.65s DiT context
        skip_tail = 3       # 60ms future lookahead
        while not self._stop_worker.is_set():
            self._new_audio_evt.wait(timeout=0.02)
            self._new_audio_evt.clear()
            self._drain_raw_to_16k()
            if self.bypass:
                continue
            block_n = int(16000 * self.block_sec)
            with self._in_lock:
                if self._pending_16k.shape[0] < block_n:
                    continue
                new_block = self._pending_16k[:block_n]
                self._pending_16k = self._pending_16k[block_n:]

            # Shift rolling 2.0s 16kHz context
            self._ctx_16k = np.roll(self._ctx_16k, -block_n)
            self._ctx_16k[-block_n:] = new_block

            # Skip GPU inference ONLY on true silence (use -66dB floor so quiet CoreS3 -28dB speech never gets dropped!)
            block_rms = float(np.sqrt(np.mean(new_block ** 2)))
            if block_rms < 0.0005 or (self.vad_gate and self.vad_prob < self.vad_thresh and block_rms < 0.003):
                self._sola_buf.fill(0.0)
                self.last_infer_ms = 0.0
                self.rtf = 0.0
                continue

            # Gentle input AGC for quiet mics (CoreS3 often sits at -25..-35 dB)
            ctx_in = self._ctx_16k
            ctx_peak = float(np.max(np.abs(ctx_in)))
            if 0.001 < ctx_peak < 0.25:
                ctx_in = np.clip(ctx_in * min(4.0, 0.35 / ctx_peak), -0.95, 0.95)

            with self.ref_lock:
                prompt_cond = self.prompt_cond
                mel2 = self.mel2
                style2 = self.style2
            if prompt_cond is None or mel2 is None or style2 is None:
                continue

            t0 = time.perf_counter()
            try:
                in_t = torch.from_numpy(ctx_in).to(self.device)
                S_alt = self._semantic_fn(in_t.unsqueeze(0))
                S_alt = S_alt[:, int(ce_dit_diff * 50) :]

                total_frames = S_alt.size(1)
                t_len = torch.LongTensor([int(total_frames / 50.0 * self.sr // self.hop_length)]).to(self.device)
                cond = self.model.length_regulator(S_alt, ylens=t_len, n_quantizers=3, f0=None)[0]
                cat_cond = torch.cat([prompt_cond, cond], dim=1)

                with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                    vc_target = self.model.cfm.inference(
                        cat_cond,
                        torch.LongTensor([cat_cond.size(1)]).to(self.device),
                        mel2,
                        style2,
                        None,
                        n_timesteps=int(self.diffusion_steps),
                        inference_cfg_rate=float(self.cfg_rate),
                    )
                    vc_target = vc_target[:, :, mel2.size(-1) :]
                # Run HiFT vocoder in float32 outside autocast to prevent MPS float16 NaN overflow!
                vc_wave = self.vocoder_fn(vc_target.float()).squeeze()

                if self.device.type == "mps":
                    torch.mps.synchronize()

                block_samples = int(round(self.block_sec * self.sr))
                extra = self._sola_buf_len + self._sola_search_len
                tail_samples = int(skip_tail * self.sr // 50)
                need = block_samples + extra
                if vc_wave.numel() > need + tail_samples:
                    seg = vc_wave[-need - tail_samples : -tail_samples]
                elif vc_wave.numel() >= need:
                    seg = vc_wave[-need:]
                else:
                    seg = vc_wave
                seg_np = seg.float().cpu().numpy()
                self._sola_stitch_and_push(seg_np, block_samples)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.last_infer_ms = dt_ms
                self.rtf = dt_ms / (self.block_sec * 1000.0)
            except Exception as exc:
                self.last_error = str(exc)

    def start(self, in_dev: Any = "__keep__", out_dev: Any = "__keep__") -> Dict[str, Any]:
        if not self.model_ready:
            self.last_error = "模型仍在加载中，请稍等几秒"
            return self.status()
        self.stop()
        if in_dev != "__keep__":
            self.in_dev = None if in_dev in (None, "") else (in_dev if str(in_dev).startswith("cores3:") else int(in_dev))
        if out_dev != "__keep__":
            self.out_dev = None if out_dev in (None, "") else int(out_dev)
        self.muted = False
        self.last_error = ""
        self._ctx_16k.fill(0.0)
        self._pending_16k = np.zeros(0, dtype=np.float32)
        self._out_buf = np.zeros(0, dtype=np.float32)
        self._sola_buf.fill(0.0)
        self._raw_in_48k = np.zeros(0, dtype=np.float32)
        self._rnnoise = RNNoise(sample_rate=48000)
        self._rn_in_buf = np.zeros(0, dtype=np.float32)
        self._down_48_16 = soxr.ResampleStream(48000, 16000, num_channels=1, dtype="float32", quality="MQ")
        self._up_22_48 = soxr.ResampleStream(22050, 48000, num_channels=1, dtype="float32", quality="MQ")
        self.out_peak_db = -90.0

        try:
            self._out_stream = sd.OutputStream(
                device=self.out_dev,
                samplerate=self.out_sr,
                blocksize=self.out_block,
                dtype="float32",
                channels=1,
                latency="low",
                callback=self._out_callback,
            )
            self._out_stream.start()

            if isinstance(self.in_dev, str) and self.in_dev.startswith("cores3:"):
                port = self.in_dev.split("cores3:", 1)[1]
                self._cores3 = CoreS3SerialReader(port, self._push_input_pcm)
                self._cores3.start()
            else:
                self._in_stream = sd.InputStream(
                    device=self.in_dev,
                    samplerate=48000,
                    blocksize=480,
                    dtype="float32",
                    channels=1,
                    latency="low",
                    callback=self._mic_in_callback,
                )
                self._in_stream.start()

            self._stop_worker.clear()
            self._worker_thread = threading.Thread(target=self._vc_worker_loop, name="seedvc-worker", daemon=True)
            self._worker_thread.start()
            self.running = True
        except Exception as exc:
            err = str(exc)
            self.stop()
            self.last_error = err
        return self.status()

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
        self.running = False
        self.peak_db = -90.0
        self.vad_prob = 0.0
        self.last_infer_ms = 0.0
        self.rtf = 0.0
        return self.status()

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        need_restart = False
        if "diffusion_steps" in payload:
            self.diffusion_steps = max(3, min(10, int(payload["diffusion_steps"])))
        if "cfg_rate" in payload:
            self.cfg_rate = max(0.0, min(1.0, float(payload["cfg_rate"])))
        if "ai_denoise" in payload:
            self.ai_denoise = bool(payload["ai_denoise"])
        if "vad_gate" in payload:
            self.vad_gate = bool(payload["vad_gate"])
        if "vad_thresh" in payload:
            self.vad_thresh = max(0.05, min(0.85, float(payload["vad_thresh"])))
        if "gain_db" in payload:
            self.gain_db = max(-6.0, min(12.0, float(payload["gain_db"])))
        if "bypass" in payload:
            self.bypass = bool(payload["bypass"])
        if "muted" in payload:
            self.muted = bool(payload["muted"])
        if "ref_path" in payload and payload["ref_path"]:
            try:
                self.set_reference(payload["ref_path"])
            except Exception as exc:
                self.last_error = str(exc)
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
        if need_restart:
            return self.start(self.in_dev, self.out_dev)
        return self.status()

    def status(self) -> Dict[str, Any]:
        err = self.last_error or self.model_error
        if not err and self._cores3 and self._cores3.error:
            err = self._cores3.error
        return {
            "model_ready": self.model_ready,
            "model_status": self.model_status,
            "running": self.running,
            "ref_path": self.ref_path,
            "ref_name": self.ref_name,
            "references": self.list_references(),
            "in_dev": None if self.in_dev is None else str(self.in_dev),
            "out_dev": None if self.out_dev is None else str(self.out_dev),
            "diffusion_steps": self.diffusion_steps,
            "cfg_rate": round(self.cfg_rate, 2),
            "ai_denoise": self.ai_denoise,
            "vad_gate": self.vad_gate,
            "vad_thresh": round(self.vad_thresh, 2),
            "gain_db": round(self.gain_db, 1),
            "bypass": self.bypass,
            "muted": self.muted,
            "peak_db": round(self.peak_db, 1),
            "out_peak_db": round(self.out_peak_db, 1),
            "vad_prob": round(self.vad_prob, 2),
            "infer_ms": round(self.last_infer_ms, 1),
            "rtf": round(self.rtf, 2),
            "cores3_pps": self._cores3.pps if self._cores3 else 0,
            "error": err,
        }


ENGINE = SeedVCEngine()

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Seed-VC 本机零样本实时换声线 (M4 MPS + CoreS3)</title>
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
    background: rgba(32,40,56,.6); cursor: pointer; margin-bottom: 12px;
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
      <h1>Seed-VC 本机零样本实时换声线</h1>
      <div class="sub">上传任意 3–15 秒角色音频 → 实时换成该声线（不经 ASR，保留语气/唱歌，M4 MPS 本地跑）</div>
    </div>
    <button id="toggleBtn" class="btn-main" disabled onclick="toggleRun()">模型加载中...</button>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:10px;">
      <span style="font-size:13px;color:var(--muted);">目标参考声线（上传你找的声音文件：WAV / MP3 / M4A / FLAC）</span>
      <span id="modelBadge" class="badge">加载中...</span>
    </div>
    <div class="upload-box" onclick="document.getElementById('refFile').click()">
      <input id="refFile" type="file" accept="audio/*,.wav,.mp3,.m4a,.flac,.ogg" style="display:none" onchange="uploadRef(this)" />
      <div id="uploadText" style="font-size:14px;font-weight:600;">点击上传你找的角色声音（建议 5–15 秒干净人声）</div>
      <div style="font-size:12px;color:var(--muted);margin-top:4px;">上传后自动提取声纹并立即切换，无需训练</div>
    </div>
    <div class="row">
      <label style="font-size:13px;color:var(--muted);width:68px;">已载声线</label>
      <select id="refSel" onchange="updateParam({ref_path: this.value})"></select>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:68px;">输入麦</label>
      <select id="inDev" onchange="updateParam({in_dev: this.value})"></select>
    </div>
    <div class="row" style="margin-bottom:10px;">
      <label style="font-size:13px;color:var(--muted);width:68px;">输出耳机</label>
      <select id="outDev" onchange="updateParam({out_dev: this.value})"></select>
      <button class="btn-sub" onclick="loadDevices()">刷新设备</button>
    </div>
    <div class="row">
      <button id="denoiseBtn" class="btn-sub active" onclick="toggleDenoise()">RNNoise 人声提纯: 开</button>
      <button id="vadBtn" class="btn-sub active" onclick="toggleVad()">静默/噪声自动跳过: 开</button>
      <button id="bypassBtn" class="btn-sub" onclick="toggleBypass()">原声直通对比</button>
      <button id="muteBtn" class="btn-sub" onclick="toggleMute()">静音输出</button>
    </div>
    <div id="errBox" class="err"></div>
  </div>

  <div class="card">
    <div class="slider-row">
      <div class="slider-head">
        <span>扩散步数（默认 6 步 + SOLA 顺滑拼接；想更细腻可拉到 7–8 步）</span>
        <b id="stepsVal">6 步</b>
      </div>
      <input id="stepsRange" type="range" min="3" max="10" step="1" value="6"
             oninput="document.getElementById('stepsVal').textContent=this.value+' 步'"
             onchange="updateParam({diffusion_steps: parseInt(this.value, 10)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>音色贴合度 CFG（越高越像目标参考音色，越低越保留原发音自然度）</span>
        <b id="cfgVal">0.70</b>
      </div>
      <input id="cfgRange" type="range" min="0" max="1" step="0.05" value="0.7"
             oninput="document.getElementById('cfgVal').textContent=parseFloat(this.value).toFixed(2)"
             onchange="updateParam({cfg_rate: parseFloat(this.value)})" />
    </div>
    <div class="slider-row">
      <div class="slider-head">
        <span>输出音量增益</span>
        <b id="gainVal">+3.0 dB</b>
      </div>
      <input id="gainRange" type="range" min="-6" max="12" step="0.5" value="3.0"
             oninput="document.getElementById('gainVal').textContent=(this.value>=0?'+':'')+this.value+' dB'"
             onchange="updateParam({gain_db: parseFloat(this.value)})" />
    </div>
  </div>

  <div class="card">
    <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">麦克风输入电平</div>
    <div class="meter-track"><div id="meterFill" class="meter-fill"></div></div>
    <div class="stats">
      <span>状态: <b id="stRun">已停止</b></span>
      <span>单块推理: <b id="stInfer">0.0 ms</b></span>
      <span>实时率 RTF (&lt;1 流畅): <b id="stRtf">0.00</b></span>
      <span>CoreS3 包率: <b id="stPps">0 pkt/s</b></span>
      <span>AI 人声: <b id="stVad">0%</b></span>
    </div>
  </div>
</div>

<script>
let state = null;
let refSig = '';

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

async function uploadRef(input) {
  const file = input.files[0];
  if (!file) return;
  document.getElementById('uploadText').textContent = '正在上传并提取声纹: ' + file.name + ' ...';
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  const b64 = btoa(bin);
  const s = await api('/api/upload_ref', { filename: file.name, data_b64: b64 });
  render(s);
  if (s.error) {
    document.getElementById('uploadText').textContent = '上传失败，请看下方报错（点击重试）';
  } else {
    document.getElementById('uploadText').textContent = '已切换目标声线: ' + s.ref_name + '（自动截取最清晰 2.5s）';
  }
  input.value = '';
}

function render(s) {
  state = s;
  const badge = document.getElementById('modelBadge');
  badge.textContent = s.model_status;
  badge.className = 'badge' + (s.model_ready ? ' ok' : '');

  const btn = document.getElementById('toggleBtn');
  btn.disabled = !s.model_ready;
  btn.textContent = !s.model_ready ? '模型加载中...' : (s.running ? '■ 停止实时换声' : '▶ 启动实时换声');
  btn.className = 'btn-main' + (s.running ? ' stop' : '');

  const sig = JSON.stringify(s.references);
  if (sig !== refSig) {
    refSig = sig;
    const sel = document.getElementById('refSel');
    sel.innerHTML = s.references.map(r => `<option value="${r.path}">${r.name}</option>`).join('');
  }
  if (s.ref_path) document.getElementById('refSel').value = s.ref_path;

  document.getElementById('denoiseBtn').classList.toggle('active', s.ai_denoise);
  document.getElementById('denoiseBtn').textContent = 'RNNoise 人声提纯: ' + (s.ai_denoise ? '开' : '关');
  document.getElementById('vadBtn').classList.toggle('active', s.vad_gate);
  document.getElementById('vadBtn').textContent = '静默/噪声自动跳过: ' + (s.vad_gate ? '开' : '关');
  document.getElementById('bypassBtn').classList.toggle('active', s.bypass);
  const mBtn = document.getElementById('muteBtn');
  mBtn.classList.toggle('danger', s.muted);
  mBtn.textContent = s.muted ? '已静音（点击恢复）' : '静音输出';

  const pct = Math.max(0, Math.min(100, ((s.peak_db + 65) / 65) * 100));
  document.getElementById('meterFill').style.width = pct + '%';
  document.getElementById('stRun').textContent = s.running ? (s.muted ? '静音中' : (s.bypass ? '原声直通' : 'AI 换声中')) : '已停止';
  document.getElementById('stInfer').textContent = `${s.infer_ms.toFixed(1)} ms`;
  document.getElementById('stRtf').textContent = s.rtf.toFixed(2);
  document.getElementById('stPps').textContent = `${s.cores3_pps} pkt/s`;
  document.getElementById('stVad').textContent = `${Math.round(s.vad_prob * 100)}%`;

  const err = document.getElementById('errBox');
  if (s.error) { err.style.display = 'block'; err.textContent = '提示/错误: ' + s.error; }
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
function toggleDenoise() { if (state) updateParam({ai_denoise: !state.ai_denoise}); }
function toggleVad() { if (state) updateParam({vad_gate: !state.vad_gate}); }
function toggleBypass() { if (state) updateParam({bypass: !state.bypass}); }
function toggleMute() { if (state) updateParam({muted: !state.muted}); }

(async function init() {
  render(await api('/api/status'));
  await loadDevices();
  setInterval(async () => {
    try { render(await api('/api/status')); } catch (_) {}
  }, 250);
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
        elif self.path.startswith("/api/devices"):
            self._send_json(ENGINE.list_devices(refresh=True))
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
        elif self.path == "/api/upload_ref":
            try:
                raw = base64.b64decode(payload.get("data_b64", ""))
                self._send_json(ENGINE.save_uploaded_reference(payload.get("filename", "ref.wav"), raw))
            except Exception as exc:
                ENGINE.last_error = f"上传失败: {exc}"
                self._send_json(ENGINE.status(), code=400)
        else:
            self.send_error(404)


def main() -> None:
    port = 8768
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Seed-VC 零样本实时换声控制台已启动: http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ENGINE.stop()
        server.server_close()


if __name__ == "__main__":
    main()
