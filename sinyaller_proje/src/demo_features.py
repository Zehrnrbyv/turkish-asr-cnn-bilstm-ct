# -*- coding: utf-8 -*-
"""Boru hatti demosu: sentetik konusma-benzeri ses -> wav yaz -> geri oku ->
on isle -> log-Mel -> grafik. Boylece ses isleme hattinin dogrulugu kanitlanir."""
import os
import numpy as np
from scipy.io import wavfile

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

sr = F.SR
dur = 2.0
t = np.arange(int(sr * dur)) / sr

# --- sentetik, hece benzeri ses (temel frekans degisimi + harmonikler + hece zarfi)
rng = np.random.default_rng(1)
f0 = 120 + 20 * np.sin(2 * np.pi * 1.5 * t)
phase = 2 * np.pi * np.cumsum(f0) / sr
sig = np.zeros_like(t)
for k, gain in [(1, 1.0), (2, 0.5), (3, 0.33), (4, 0.2), (5, 0.12)]:
    sig += gain * np.sin(k * phase)
env = np.zeros_like(t)
for c in (0.35, 1.0, 1.65):
    env += np.exp(-((t - c) ** 2) / (2 * 0.12 ** 2))
env = np.clip(env, 0, 1)
sig = sig * env + 0.03 * rng.standard_normal(t.size)
sig = (sig / np.max(np.abs(sig)) * 0.9).astype(np.float32)

# --- wav yaz (16-bit PCM) ve geri oku (dosya G/C dogrulamasi)
wav_path = os.path.join(RES, "demo_synthetic.wav")
wavfile.write(wav_path, sr, (sig * 32767).astype(np.int16))
y, fs = F.load_wav(wav_path, sr)
print("yazildi/okundu:", wav_path, "| fs =", fs, "| ornek =", len(y))

# --- on isleme
y = F.trim_silence(y, fs)
y = F.normalize_peak(y)
print("kirpma sonrasi sure: %.3f s" % (len(y) / fs))

# --- log-Mel + grafik
L = F.log_mel(y, fs)
out_png = os.path.join(RES, "demo_ses_analizi.png")
F.plot_analysis(y, fs, out_png, title="Sentetik ornek")
print("log-Mel boyutu:", L.shape, "(n_mels x zaman karesi)")
print("grafik:", out_png)
