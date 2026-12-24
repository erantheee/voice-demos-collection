#!/usr/bin/env python3
"""
Slice Demucs-separated vocals into clean 3-8s speech chunks (48kHz mono WAV),
filter out silence/noisy fragments, select the cleanest ~4.5 minutes, and zip for Colab RVC training.
"""

from __future__ import annotations

import os
import zipfile
import numpy as np
import soundfile as sf
import librosa

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
VOCALS_WAV = os.path.join(LAB_DIR, "separated/htdemucs/source/vocals.wav")
OUT_DIR = os.path.join(LAB_DIR, "dataset/husband_voice")
ZIP_PATH = os.path.join(LAB_DIR, "husband_rvc_dataset.zip")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Clear old slices
    for fn in os.listdir(OUT_DIR):
        if fn.endswith(".wav"):
            os.remove(os.path.join(OUT_DIR, fn))

    wav, sr = sf.read(VOCALS_WAV, dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != 48000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=48000).astype(np.float32)
        sr = 48000

    # Split on non-silent intervals (top_db=28 cleanly separates sentences)
    intervals = librosa.effects.split(wav, top_db=28, frame_length=2048, hop_length=512)
    # Merge adjacent short intervals into 3.0s - 8.0s segments
    merged = []
    cur_s, cur_e = None, None
    max_gap = int(0.45 * sr)
    max_len = int(8.0 * sr)
    min_len = int(2.2 * sr)

    for s, e in intervals:
        if cur_s is None:
            cur_s, cur_e = int(s), int(e)
        elif (s - cur_e) <= max_gap and (e - cur_s) <= max_len:
            cur_e = int(e)
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = int(s), int(e)
    if cur_s is not None:
        merged.append((cur_s, cur_e))

    # Filter & normalize clean segments (target ~4.5-6.0 min of best speech)
    candidates = []
    for s, e in merged:
        seg = wav[s:e]
        dur = seg.shape[0] / sr
        if dur < 2.2:
            continue
        # Sub-slice any long >8.5s chunk
        if dur > 8.5:
            step = int(6.5 * sr)
            for off in range(0, seg.shape[0] - min_len, step):
                sub = seg[off : off + step]
                rms = float(np.sqrt(np.mean(sub * sub)))
                if rms > 0.015:
                    candidates.append((rms, sub))
        else:
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > 0.015:
                candidates.append((rms, seg))

    # Sort by cleanest vocal energy and keep up to ~5 minutes (300s) for fast, high-quality RVC training
    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    total_sec = 0.0
    for rms, seg in candidates:
        dur = seg.shape[0] / sr
        if total_sec + dur > 320.0:
            continue
        peak = float(np.max(np.abs(seg)))
        if peak > 1e-4:
            seg = seg / peak * 0.88
        selected.append(seg)
        total_sec += dur

    for idx, seg in enumerate(selected):
        out_path = os.path.join(OUT_DIR, f"clip_{idx:03d}.wav")
        sf.write(out_path, seg, sr, subtype="PCM_16")

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx in range(len(selected)):
            fn = f"clip_{idx:03d}.wav"
            zf.write(os.path.join(OUT_DIR, fn), arcname=fn)

    size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print(f"DONE: {len(selected)} clean clips, total={total_sec:.1f}s ({total_sec/60:.2f} min), zip={size_mb:.1f} MB -> {ZIP_PATH}")


if __name__ == "__main__":
    main()
