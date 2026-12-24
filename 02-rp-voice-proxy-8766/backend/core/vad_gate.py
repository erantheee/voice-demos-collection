from __future__ import annotations

import io
import pathlib
import threading
import wave
from typing import Any

_MODEL_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "models" / "silero_vad.onnx"
_SESS_LOCK = threading.Lock()
_ORT_SESS: Any = None
_ORT_FAILED = False


def _get_silero_session() -> Any:
    global _ORT_SESS, _ORT_FAILED
    if _ORT_SESS is not None or _ORT_FAILED:
        return _ORT_SESS
    with _SESS_LOCK:
        if _ORT_SESS is not None or _ORT_FAILED:
            return _ORT_SESS
        if not _MODEL_PATH.exists():
            _ORT_FAILED = True
            return None
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            _ORT_SESS = ort.InferenceSession(
                str(_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        except Exception:
            _ORT_FAILED = True
            _ORT_SESS = None
        return _ORT_SESS


def _read_pcm16_16k(wav_bytes: bytes) -> bytes | None:
    if not wav_bytes or wav_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getframerate() != 16000 or wf.getnchannels() != 1:
                return None
            return wf.readframes(wf.getnframes())
    except Exception:
        return None


def analyze_human_speech(
    wav_bytes: bytes,
    threshold: float = 0.32,
    min_voiced_ms: int = 96,
) -> tuple[bool, float, int]:
    """Run local Silero Neural VAD (ONNX, <5ms) with WebRTC VAD fallback.

    Returns (has_human_speech, max_speech_prob, voiced_ms).
    Rejects silence, fan hum, keyboard clicks, and desk bumps before ASR/STS.
    """
    pcm = _read_pcm16_16k(wav_bytes)
    if pcm is None:
        # Non-16k WAV: do not falsely block if caller didn't convert
        return True, 1.0, min_voiced_ms
    if len(pcm) < 1024:  # <32ms
        return False, 0.0, 0

    sess = _get_silero_session()
    if sess is not None:
        try:
            import numpy as np

            audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            state = np.zeros((2, 1, 128), dtype=np.float32)
            sr = np.array(16000, dtype=np.int64)
            context = np.zeros((1, 64), dtype=np.float32)

            chunk_size = 512  # 32ms @ 16kHz (Silero VAD v5)
            max_prob = 0.0
            voiced_chunks = 0
            n_chunks = len(audio) // chunk_size
            for i in range(n_chunks):
                seg = audio[i * chunk_size : (i + 1) * chunk_size].reshape(1, chunk_size)
                inp = np.concatenate([context, seg], axis=1)
                out, state = sess.run(None, {"input": inp, "state": state, "sr": sr})
                prob = float(out[0][0])
                context = seg[:, -64:]
                if prob > max_prob:
                    max_prob = prob
                if prob >= threshold:
                    voiced_chunks += 1

            voiced_ms = voiced_chunks * 32
            has_speech = (voiced_ms >= min_voiced_ms) or (max_prob >= 0.65 and voiced_ms >= 32)
            return has_speech, round(max_prob, 3), voiced_ms
        except Exception:
            pass

    # Fallback: WebRTC VAD (30ms frames @ 16kHz = 960 bytes)
    try:
        import webrtcvad

        vad = webrtcvad.Vad(2)
        frame_bytes = 960
        voiced = 0
        for off in range(0, len(pcm) - frame_bytes + 1, frame_bytes):
            if vad.is_speech(pcm[off : off + frame_bytes], 16000):
                voiced += 1
        voiced_ms = voiced * 30
        return voiced_ms >= min_voiced_ms, (1.0 if voiced > 0 else 0.0), voiced_ms
    except Exception:
        return True, 1.0, min_voiced_ms
