#!/usr/bin/env python3
"""Benchmark Seed-VC tiny real-time model on Apple Silicon MPS."""

import os
import sys
import time
import glob

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import numpy as np
import librosa
import torch
import torchaudio
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_utils import load_custom_model_from_hf
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.audio import mel_spectrogram
from modules.campplus.DTDNN import CAMPPlus


def main() -> None:
    print("PyTorch:", torch.__version__, "MPS available:", torch.backends.mps.is_available())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.time()
    dit_ckpt, dit_cfg = load_custom_model_from_hf(
        "Plachta/Seed-VC",
        "DiT_uvit_tat_xlsr_ema.pth",
        "config_dit_mel_seed_uvit_xlsr_tiny.yml",
    )
    config = yaml.safe_load(open(dit_cfg, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    sr = config["preprocess_params"]["sr"]
    model, _, _, _ = load_checkpoint(
        model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
    )
    for k in model:
        model[k].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    # Local campplus_cn_common.bin if present
    local_camp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "campplus_cn_common.bin")
    camp_path = local_camp if os.path.exists(local_camp) else load_custom_model_from_hf(
        "funasr/campplus", "campplus_cn_common.bin", config_filename=None
    )
    campplus = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus.load_state_dict(torch.load(camp_path, map_location="cpu"))
    campplus.eval().to(device)

    vocoder_type = model_params.vocoder.type
    print(f"SR={sr}, hop={hop_length}, vocoder={vocoder_type}, tokenizer={model_params.speech_tokenizer.type}")
    if vocoder_type == "hifigan":
        from modules.hifigan.generator import HiFTGenerator
        from modules.hifigan.f0_predictor import ConvRNNF0Predictor
        hift_cfg = yaml.safe_load(open("configs/hifigan.yml", "r"))
        hift_gen = HiFTGenerator(**hift_cfg["hift"], f0_predictor=ConvRNNF0Predictor(**hift_cfg["f0_predictor"]))
        hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", "hift.pt", None)
        hift_gen.load_state_dict(torch.load(hift_path, map_location="cpu"))
        vocoder_fn = hift_gen.eval().to(device)
    else:
        from modules.bigvgan import bigvgan
        bv = bigvgan.BigVGAN.from_pretrained(model_params.vocoder.name, use_cuda_kernel=False)
        bv.remove_weight_norm()
        vocoder_fn = bv.eval().to(device)

    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    tok_name = config["model_params"]["speech_tokenizer"]["name"]
    out_layer = config["model_params"]["speech_tokenizer"]["output_layer"]
    fe = Wav2Vec2FeatureExtractor.from_pretrained(tok_name)
    w2v = Wav2Vec2Model.from_pretrained(tok_name)
    w2v.encoder.layers = w2v.encoder.layers[:out_layer]
    w2v = w2v.to(device).eval().half()

    mel_fn_args = {
        "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": config["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": hop_length,
        "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr,
        "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None,
        "center": False,
    }
    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)
    print(f"Models loaded in {time.time() - t0:.1f}s")

    # Pick a reference wav from examples
    refs = sorted(glob.glob("examples/reference/*.wav"))
    ref_wav, _ = librosa.load(refs[0], sr=sr)
    ref_wav = ref_wav[: int(sr * 3.0)]
    ref_t = torch.from_numpy(ref_wav).to(device)
    ref_16k = torchaudio.functional.resample(ref_t, sr, 16000)

    @torch.no_grad()
    def semantic_fn(waves_16k):
        inp = fe([waves_16k[0].cpu().numpy()], return_tensors="pt", return_attention_mask=True, padding=True, sampling_rate=16000).to(device)
        return w2v(inp.input_values.half()).last_hidden_state.float()

    with torch.no_grad():
        S_ori = semantic_fn(ref_16k.unsqueeze(0))
        feat2 = torchaudio.compliance.kaldi.fbank(ref_16k.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus(feat2.unsqueeze(0))
        mel2 = to_mel(ref_t.unsqueeze(0))
        t2_len = torch.LongTensor([mel2.size(2)]).to(device)
        prompt_cond = model.length_regulator(S_ori, ylens=t2_len, n_quantizers=3, f0=None)[0]

    # Benchmark streaming chunks (1.5s context window -> 0.25s block output)
    # skip_head=50 (1.0s), return_length=13 (0.26s), skip_tail=5 (0.10s)
    total_sec = 2.4
    in_16k = torch.randn(int(16000 * total_sec), device=device) * 0.05
    ce_dit_diff = 1.5
    skip_head = 95
    return_length = 13  # 260ms
    skip_tail = 5       # 100ms

    for steps in (4, 6, 10):
        times = []
        for it in range(7):
            if device.type == "mps":
                torch.mps.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                S_alt = semantic_fn(in_16k.unsqueeze(0))
                S_alt = S_alt[:, int(ce_dit_diff * 50) :]
                t_len = torch.LongTensor([int((skip_head + return_length + skip_tail - int(ce_dit_diff * 50)) / 50 * sr // hop_length)]).to(device)
                cond = model.length_regulator(S_alt, ylens=t_len, n_quantizers=3, f0=None)[0]
                cat_cond = torch.cat([prompt_cond, cond], dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    vc_target = model.cfm.inference(
                        cat_cond,
                        torch.LongTensor([cat_cond.size(1)]).to(device),
                        mel2,
                        style2,
                        None,
                        n_timesteps=steps,
                        inference_cfg_rate=0.7,
                    )
                    vc_target = vc_target[:, :, mel2.size(-1) :]
                    vc_wave = vocoder_fn(vc_target).squeeze()
            if device.type == "mps":
                torch.mps.synchronize()
            dt_ms = (time.perf_counter() - ts) * 1000.0
            if it >= 2:
                times.append(dt_ms)
        avg = float(np.mean(times))
        print(f"steps={steps:2d} | block=260ms | avg_infer={avg:6.1f}ms | RTF={avg/260.0:.2f} | {'REALTIME OK' if avg < 240 else 'TOO SLOW'}")


if __name__ == "__main__":
    main()
