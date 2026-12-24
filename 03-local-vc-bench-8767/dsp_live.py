#!/usr/bin/env python3
"""
Local low-latency (~25-40ms) real-time DSP voice changer prototype.
Uses Spotify's C++ pedalboard (JUCE) + sounddevice (CoreAudio on macOS).
Preserves singing/humming F0, breath, and articulation with zero ASR/cloud latency.
"""

from __future__ import annotations

import argparse
import math
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd
from pedalboard import (
    Chorus,
    Compressor,
    Distortion,
    Gain,
    HighShelfFilter,
    HighpassFilter,
    Limiter,
    LowShelfFilter,
    LowpassFilter,
    NoiseGate,
    Pedalboard,
    Reverb,
)


class RealtimePitchShifter:
    """
    Ultra-low-latency streaming phase-locked WSOLA pitch shifter.
    - Strict 1:1 streaming (len(out) == len(in) on every callback block)
    - Group delay ~= window_samples / 2 (~16ms @ 48kHz with window=1536)
    - Aligns tap wraps via cross-correlation to avoid phase cancellation/metallic flutter
    - Preserves singing F0 & melody continuously
    """

    def __init__(self, semitones: float = 0.0, window_samples: int = 1536, max_search: int = 480):
        self.semitones = float(semitones)
        self.window = int(window_samples)
        self.max_search = int(max_search)  # 10ms @ 48kHz covers F0 >= 100Hz
        self.buf_len = 16384
        self.mask = self.buf_len - 1
        self.buf = np.zeros(self.buf_len, dtype=np.float32)
        self.write_pos = 0
        self.phase = 0.0
        self.offset = [0, 0]
        self.prev_p = [0.0, 0.5]

    def reset(self) -> None:
        self.buf.fill(0.0)
        self.write_pos = 0
        self.phase = 0.0
        self.offset = [0, 0]
        self.prev_p = [0.0, 0.5]

    def _find_best_offset(self, ref_pos: float, cand_pos: float) -> int:
        snippet_len = 128
        ref_idx = (np.arange(-snippet_len, 0, dtype=np.int64) + int(ref_pos)) & self.mask
        ref = self.buf[ref_idx]
        if float(np.dot(ref, ref)) < 1e-6:
            return 0
        best_lag = 0
        best_corr = -1e18
        base_cand = np.arange(-snippet_len, 0, dtype=np.int64) + int(cand_pos)
        for lag in range(0, self.max_search, 4):
            c = float(np.dot(ref, self.buf[(base_cand - lag) & self.mask]))
            if c > best_corr:
                best_corr = c
                best_lag = lag
        return best_lag

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        if n == 0 or abs(self.semitones) <= 0.05:
            return x

        w_idx = (self.write_pos + np.arange(n, dtype=np.int64)) & self.mask
        self.buf[w_idx] = x

        ratio = 2.0 ** (self.semitones / 12.0)
        step = (1.0 - ratio) / float(self.window)
        steps = np.arange(n, dtype=np.float64)
        p1 = (self.phase + steps * step) % 1.0
        p2 = (p1 + 0.5) % 1.0

        # Align silent wrapping tap to active tap via correlation (WSOLA)
        if step < 0:
            w1_wrap = (p1[-1] > self.prev_p[0]) or (abs(n * step) >= 1.0)
            w2_wrap = (p2[-1] > self.prev_p[1]) or (abs(n * step) >= 1.0)
        else:
            w1_wrap = (p1[-1] < self.prev_p[0]) or (abs(n * step) >= 1.0)
            w2_wrap = (p2[-1] < self.prev_p[1]) or (abs(n * step) >= 1.0)

        if w1_wrap:
            ref_pos = self.write_pos - 0.5 * self.window - self.offset[1]
            cand_pos = self.write_pos - (self.window if step < 0 else 0.0)
            self.offset[0] = self._find_best_offset(ref_pos, cand_pos)
        if w2_wrap:
            ref_pos = self.write_pos - 0.5 * self.window - self.offset[0]
            cand_pos = self.write_pos - (self.window if step < 0 else 0.0)
            self.offset[1] = self._find_best_offset(ref_pos, cand_pos)

        self.prev_p = [float(p1[-1]), float(p2[-1])]
        self.phase = float((self.phase + n * step) % 1.0)

        base_pos = self.write_pos + steps
        r1 = base_pos - p1 * self.window - self.offset[0]
        r2 = base_pos - p2 * self.window - self.offset[1]

        def _interp(r: np.ndarray) -> np.ndarray:
            i0 = np.floor(r).astype(np.int64)
            frac = (r - i0).astype(np.float32)
            return self.buf[i0 & self.mask] * (1.0 - frac) + self.buf[(i0 + 1) & self.mask] * frac

        w1 = np.sin(np.pi * p1).astype(np.float32) ** 2
        w2 = 1.0 - w1
        out = w1 * _interp(r1) + w2 * _interp(r2)
        self.write_pos = (self.write_pos + n) & self.mask
        return out.astype(np.float32, copy=False)


@dataclass
class PresetSpec:
    key: str
    name: str
    label: str
    default_semitones: float


PRESETS: List[PresetSpec] = [
    PresetSpec("1", "clean", "原声保底 (AI人声提取+温暖广播感)", 0.0),
    PresetSpec("2", "female", "女声 / 高音角色 (+5.0 半音, 可唱歌)", 5.0),
    PresetSpec("3", "male", "男声 / 低沉角色 (-5.0 半音, 可唱歌)", -5.0),
    PresetSpec("4", "bard", "吟游诗人 / 大厅合唱混响 (唱歌专用)", 0.0),
    PresetSpec("5", "demon", "恶魔 / 克苏鲁深渊 (-8.0 半音+失真+洞穴)", -8.0),
    PresetSpec("6", "goblin", "鱼人 / 尖细非人 (+8.0 半音+尖锐共振)", 8.0),
    PresetSpec("7", "radio", "对讲机 / 老式电台 (450-2600Hz+过载)", 0.0),
]

PRESET_BY_NAME: Dict[str, PresetSpec] = {p.name: p for p in PRESETS}
PRESET_BY_KEY: Dict[str, PresetSpec] = {p.key: p for p in PRESETS}


def build_chain(
    preset_name: str,
    semitones: float,
    gate_db: Optional[float],
) -> Tuple[Pedalboard, RealtimePitchShifter, Pedalboard]:
    pre_plugins = []

    # 1. Pre-cleaning: remove sub-bass rumble
    if preset_name == "radio":
        pre_plugins.append(HighpassFilter(cutoff_frequency_hz=450.0))
    elif preset_name == "goblin":
        pre_plugins.append(HighpassFilter(cutoff_frequency_hz=300.0))
    else:
        pre_plugins.append(HighpassFilter(cutoff_frequency_hz=90.0))

    if gate_db is not None:
        pre_plugins.append(
            NoiseGate(
                threshold_db=gate_db,
                ratio=6.0,
                attack_ms=2.0,
                release_ms=90.0,
            )
        )

    # 2. Ultra-low-latency streaming pitch shifter (preserves singing F0 & melody)
    shifter = RealtimePitchShifter(semitones=semitones, window_samples=1536)

    # 3. Character color / spatial effects (tuned for clear A/B distinction)
    post_plugins = []
    if preset_name == "clean":
        post_plugins.append(HighShelfFilter(cutoff_frequency_hz=2500.0, gain_db=2.5))
        post_plugins.append(Compressor(threshold_db=-20.0, ratio=2.8, attack_ms=6.0, release_ms=80.0))
        post_plugins.append(Gain(gain_db=3.0))
    elif preset_name == "female":
        post_plugins.append(HighShelfFilter(cutoff_frequency_hz=2800.0, gain_db=5.0))
        post_plugins.append(LowShelfFilter(cutoff_frequency_hz=260.0, gain_db=-4.5))
        post_plugins.append(Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=6.0, release_ms=70.0))
        post_plugins.append(Reverb(room_size=0.22, damping=0.6, wet_level=0.10, dry_level=0.95))
        post_plugins.append(Gain(gain_db=3.0))
    elif preset_name == "male":
        post_plugins.append(LowShelfFilter(cutoff_frequency_hz=220.0, gain_db=6.0))
        post_plugins.append(HighShelfFilter(cutoff_frequency_hz=4000.0, gain_db=-3.0))
        post_plugins.append(Compressor(threshold_db=-18.0, ratio=3.5, attack_ms=6.0, release_ms=80.0))
        post_plugins.append(Gain(gain_db=3.0))
    elif preset_name == "bard":
        post_plugins.append(Chorus(rate_hz=1.4, depth=0.38, centre_delay_ms=9.0, feedback=0.18, mix=0.45))
        post_plugins.append(Reverb(room_size=0.78, damping=0.35, wet_level=0.42, dry_level=0.80))
        post_plugins.append(Compressor(threshold_db=-18.0, ratio=2.5, attack_ms=8.0, release_ms=90.0))
        post_plugins.append(Gain(gain_db=3.0))
    elif preset_name == "demon":
        post_plugins.append(Distortion(drive_db=22.0))
        post_plugins.append(LowpassFilter(cutoff_frequency_hz=3200.0))
        post_plugins.append(LowShelfFilter(cutoff_frequency_hz=180.0, gain_db=7.0))
        post_plugins.append(Reverb(room_size=0.82, damping=0.28, wet_level=0.45, dry_level=0.75))
        post_plugins.append(Gain(gain_db=-1.0))
    elif preset_name == "goblin":
        post_plugins.append(Distortion(drive_db=10.5))
        post_plugins.append(HighShelfFilter(cutoff_frequency_hz=2200.0, gain_db=6.0))
        post_plugins.append(LowpassFilter(cutoff_frequency_hz=5200.0))
        post_plugins.append(Compressor(threshold_db=-18.0, ratio=4.0, attack_ms=4.0, release_ms=60.0))
        post_plugins.append(Gain(gain_db=2.5))
    elif preset_name == "radio":
        post_plugins.append(LowpassFilter(cutoff_frequency_hz=2600.0))
        post_plugins.append(Distortion(drive_db=18.0))
        post_plugins.append(Compressor(threshold_db=-22.0, ratio=6.0, attack_ms=3.0, release_ms=50.0))
        post_plugins.append(Gain(gain_db=0.0))

    # 4. Safety limiter to prevent ear-blasting clipping
    post_plugins.append(Limiter(threshold_db=-1.5, release_ms=40.0))
    return Pedalboard(pre_plugins), shifter, Pedalboard(post_plugins)


def list_devices() -> None:
    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    print("\n=== 可用音频设备 (CoreAudio) ===")
    for idx, dev in enumerate(devices):
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        if in_ch == 0 and out_ch == 0:
            continue
        tags = []
        if idx == default_in:
            tags.append("默认输入")
        if idx == default_out:
            tags.append("默认输出")
        tag_str = f" [{' / '.join(tags)}]" if tags else ""
        print(
            f"  [{idx:2d}] {dev['name']}  "
            f"(in={in_ch}, out={out_ch}, {int(dev['default_samplerate'])}Hz){tag_str}"
        )
    print()


def resolve_device(spec: Optional[str], kind: str) -> Optional[int]:
    if spec is None:
        return None
    try:
        return int(spec)
    except ValueError:
        pass
    needle = spec.lower()
    devices = sd.query_devices()
    for idx, dev in enumerate(devices):
        ch_key = "max_input_channels" if kind == "in" else "max_output_channels"
        if dev[ch_key] <= 0:
            continue
        if needle in dev["name"].lower():
            return idx
    raise ValueError(f"找不到匹配 '{spec}' 的{('输入' if kind == 'in' else '输出')}设备")


def run_benchmark(sample_rate: int, blocksize: int) -> None:
    block_ms = (blocksize / sample_rate) * 1000.0
    print(f"\n=== DSP 实时性基准测试 ({sample_rate}Hz, blocksize={blocksize} = {block_ms:.2f}ms/帧) ===")
    rng = np.random.default_rng(42)
    t = np.arange(blocksize, dtype=np.float32) / sample_rate
    # Synthetic vocal-like harmonic tone + slight noise
    base_block = (
        0.25 * np.sin(2 * np.pi * 220.0 * t)
        + 0.12 * np.sin(2 * np.pi * 440.0 * t)
        + 0.06 * np.sin(2 * np.pi * 660.0 * t)
        + 0.01 * rng.standard_normal(blocksize)
    ).astype(np.float32)

    iterations = 120
    all_ok = True
    for spec in PRESETS:
        pre, shifter, post = build_chain(spec.name, spec.default_semitones, -45.0)
        # Warmup
        for _ in range(10):
            y = pre(base_block, sample_rate, reset=False)
            y = shifter.process(y)
            post(y, sample_rate, reset=False)

        times_ms = []
        peak = 0.0
        finite = True
        shape_ok = True
        for _ in range(iterations):
            t0 = time.perf_counter()
            y = pre(base_block, sample_rate, reset=False)
            y = shifter.process(y)
            out = post(y, sample_rate, reset=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            if out.shape != base_block.shape:
                shape_ok = False
            if not np.all(np.isfinite(out)):
                finite = False
            if out.size > 0:
                peak = max(peak, float(np.max(np.abs(out))))

        avg_ms = float(np.mean(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        cpu_pct = (avg_ms / block_ms) * 100.0
        ok = finite and shape_ok and p95_ms < block_ms * 0.8
        all_ok = all_ok and ok
        status = "PASS" if ok else "SLOW"
        print(
            f"  [{status}] {spec.name:7s} (semi={spec.default_semitones:+4.1f}) | "
            f"avg={avg_ms:5.2f}ms  p95={p95_ms:5.2f}ms  CPU={cpu_pct:4.1f}%  peak={peak:.3f}"
        )

    # Verify actual pitch shift accuracy (+12 semitones: 220Hz -> 440Hz)
    shifter_test = RealtimePitchShifter(semitones=12.0, window_samples=1536)
    total_n = sample_rate  # 1 second
    t_full = np.arange(total_n, dtype=np.float32) / sample_rate
    sine_220 = (0.4 * np.sin(2 * np.pi * 220.0 * t_full)).astype(np.float32)
    chunks = [shifter_test.process(sine_220[i : i + blocksize]) for i in range(0, total_n, blocksize)]
    shifted = np.concatenate(chunks)[4096:]  # skip initial warmup
    freqs = np.fft.rfftfreq(len(shifted), d=1.0 / sample_rate)
    mag = np.abs(np.fft.rfft(shifted * np.hanning(len(shifted))))
    peak_hz = float(freqs[int(np.argmax(mag))])
    pitch_ok = abs(peak_hz - 440.0) < 10.0
    print(f"  [{'PASS' if pitch_ok else 'FAIL'}] PitchShift 校验: 220Hz +12st -> {peak_hz:.1f}Hz (目标 440Hz)")
    print(f"结果: {'全部满足实时要求' if (all_ok and pitch_ok) else '存在异常'}\n")


class LiveDSPState:
    def __init__(self, preset_name: str, semitones: float, gate_db: Optional[float]):
        self.lock = threading.Lock()
        self.preset_name = preset_name
        self.semitones = semitones
        self.gate_db = gate_db
        self.gate_enabled = gate_db is not None
        self.bypass = False
        self.muted = False
        self.pre_board, self.shifter, self.post_board = build_chain(
            preset_name, semitones, gate_db if self.gate_enabled else None
        )
        self.last_proc_ms = 0.0
        self.peak_db = -90.0
        self.xruns = 0

    def rebuild(self) -> None:
        pre, shifter, post = build_chain(
            self.preset_name,
            self.semitones,
            self.gate_db if self.gate_enabled else None,
        )
        with self.lock:
            self.pre_board = pre
            self.shifter = shifter
            self.post_board = post

    def status_line(self, block_ms: float) -> str:
        spec = PRESET_BY_NAME[self.preset_name]
        gate_str = f"{self.gate_db:.0f}dB" if self.gate_enabled else "OFF"
        mode_str = "MUTED" if self.muted else ("BYPASS" if self.bypass else "LIVE")
        bar_len = max(0, min(16, int((self.peak_db + 60.0) / 3.75)))
        bar = "#" * bar_len + "-" * (16 - bar_len)
        return (
            f"\r[{mode_str:6s}] {spec.key}:{spec.name:6s} | "
            f"音高:{self.semitones:+4.1f}st | 降噪门:{gate_str:5s} | "
            f"DSP:{self.last_proc_ms:4.2f}/{block_ms:.1f}ms | "
            f"电平:[{bar}] {self.peak_db:5.1f}dB | xrun:{self.xruns}   "
        )


def run_live(args: argparse.Namespace) -> None:
    in_dev = resolve_device(args.input, "in")
    out_dev = resolve_device(args.output, "out")
    spec = PRESET_BY_NAME[args.preset]
    semitones = args.semitones if args.semitones is not None else spec.default_semitones
    gate_db = None if args.gate_db <= -99.0 else args.gate_db
    state = LiveDSPState(spec.name, semitones, gate_db if gate_db is not None else -45.0)
    if gate_db is None:
        state.gate_enabled = False
        state.rebuild()

    sr = args.samplerate
    bs = args.blocksize
    block_ms = (bs / sr) * 1000.0

    def callback(indata, outdata, frames, time_info, status):
        if status:
            state.xruns += 1
        mono = indata[:, 0]
        peak = float(np.max(np.abs(mono))) if frames > 0 else 0.0
        state.peak_db = 20.0 * math.log10(max(peak, 1e-5))

        if state.muted:
            outdata.fill(0.0)
            return
        if state.bypass:
            outdata[:, 0] = mono
            state.last_proc_ms = 0.0
            return

        t0 = time.perf_counter()
        acquired = state.lock.acquire(blocking=False)
        if not acquired:
            outdata.fill(0.0)
            return
        try:
            y = state.pre_board(mono, sr, reset=False)
            y = state.shifter.process(y)
            processed = state.post_board(y, sr, reset=False)
        finally:
            state.lock.release()
        state.last_proc_ms = (time.perf_counter() - t0) * 1000.0
        outdata[:, 0] = processed

    print("\n============================================================")
    print("  Local Real-Time DSP Voice Changer (Pedalboard + CoreAudio)")
    print("============================================================")
    print("  ⚠️  请佩戴耳机测试，避免扬声器外放导致啸叫")
    print("  快捷键 (直接按键，无需回车):")
    for p in PRESETS:
        print(f"    [{p.key}] {p.name:7s} - {p.label}")
    print("    [ / ]  音高 -0.5 / +0.5 半音")
    print("    - / =  降噪门阈值 -3dB / +3dB   |  0  开关降噪门")
    print("    b      直通/变声 A/B 对比       |  m  静音  |  q  退出")
    print("============================================================\n")

    stream = sd.Stream(
        device=(in_dev, out_dev),
        samplerate=sr,
        blocksize=bs,
        dtype="float32",
        channels=1,
        latency="low",
        callback=callback,
    )

    is_tty = sys.stdin.isatty()
    old_tty = termios.tcgetattr(sys.stdin) if is_tty else None
    try:
        with stream:
            in_lat, out_lat = stream.latency
            print(
                f"音频流已启动: {sr}Hz, block={bs} ({block_ms:.1f}ms), "
                f"硬件往返延迟≈{(in_lat + out_lat) * 1000.0:.1f}ms\n"
            )
            if is_tty:
                tty.setcbreak(sys.stdin.fileno())
            while True:
                sys.stdout.write(state.status_line(block_ms))
                sys.stdout.flush()
                if is_tty:
                    r, _, _ = select.select([sys.stdin], [], [], 0.1)
                    if r:
                        ch = sys.stdin.read(1)
                        if ch in ("q", "\x03"):
                            break
                        elif ch in PRESET_BY_KEY:
                            p = PRESET_BY_KEY[ch]
                            state.preset_name = p.name
                            state.semitones = p.default_semitones
                            state.rebuild()
                        elif ch == "[":
                            state.semitones = max(-12.0, round(state.semitones - 0.5, 1))
                            state.rebuild()
                        elif ch == "]":
                            state.semitones = min(12.0, round(state.semitones + 0.5, 1))
                            state.rebuild()
                        elif ch == "-":
                            state.gate_db = max(-80.0, (state.gate_db or -45.0) - 3.0)
                            state.gate_enabled = True
                            state.rebuild()
                        elif ch == "=":
                            state.gate_db = min(-10.0, (state.gate_db or -45.0) + 3.0)
                            state.gate_enabled = True
                            state.rebuild()
                        elif ch == "0":
                            state.gate_enabled = not state.gate_enabled
                            state.rebuild()
                        elif ch == "b":
                            state.bypass = not state.bypass
                        elif ch == "m":
                            state.muted = not state.muted
                else:
                    time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if is_tty and old_tty is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        print("\n已停止实时变声。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local 30ms real-time DSP voice changer")
    parser.add_argument("--list", action="store_true", help="列出可用音频设备并退出")
    parser.add_argument("--benchmark", action="store_true", help="离线测试所有预设的实时延迟并退出")
    parser.add_argument("--in", dest="input", default=None, help="输入设备编号或名称子串")
    parser.add_argument("--out", dest="output", default=None, help="输出设备编号或名称子串")
    parser.add_argument(
        "--preset",
        choices=list(PRESET_BY_NAME.keys()),
        default="female",
        help="初始预设 (默认 female)",
    )
    parser.add_argument("--semitones", type=float, default=None, help="覆盖初始半音偏移 (-12 ~ +12)")
    parser.add_argument("--gate-db", type=float, default=-45.0, help="噪声门阈值 dB (<= -99 关闭)")
    parser.add_argument("--samplerate", type=int, default=48000, help="采样率 (默认 48000)")
    parser.add_argument("--blocksize", type=int, default=512, help="单帧采样数 (512≈10.7ms, 1024≈21.3ms)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        list_devices()
        return
    if args.benchmark:
        run_benchmark(args.samplerate, args.blocksize)
        return
    run_live(args)


if __name__ == "__main__":
    main()
