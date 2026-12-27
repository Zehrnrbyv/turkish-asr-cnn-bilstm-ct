# -*- coding: utf-8 -*-
"""Ses on-isleme ve log-Mel oznitelik cikarimi.

Rapor parametreleri: 16 kHz, pencere 25 ms (400), hop 10 ms (160),
n_fft 512, n_mels 64, f_min 20 Hz, f_max 8000 Hz.
"""
import math
import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR = 16000


def load_wav(path, sr=SR):
    """WAV dosyasini okur -> mono, float32 [-1, 1], hedef ornekleme frekansi."""
    fs, data = wavfile.read(path)
    if data.dtype.kind in "iu":
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)
    if data.ndim > 1:                       # cok kanalli -> mono
        data = data.mean(axis=1)
    if fs != sr:
        g = gcd(fs, sr)
        data = resample_poly(data, sr // g, fs // g).astype(np.float32)
    return data, sr


def trim_silence(y, sr=SR, top_db=30, frame_length=400, hop_length=160):
    """Bastaki/sondaki sessizligi enerji tabanli kirpar."""
    if len(y) < frame_length:
        return y
    n = 1 + (len(y) - frame_length) // hop_length
    rms = np.array([np.sqrt(np.mean(y[i*hop_length:i*hop_length+frame_length] ** 2))
                    for i in range(n)])
    ref = np.max(rms) + 1e-10
    db = 20 * np.log10(rms / ref + 1e-10)
    keep = np.where(db > -top_db)[0]
    if len(keep) == 0:
        return y
    start = keep[0] * hop_length
    end = min(len(y), keep[-1] * hop_length + frame_length)
    return y[start:end]


def normalize_peak(y, peak=0.95):
    m = np.max(np.abs(y)) + 1e-9
    return (y / m * peak).astype(np.float32)


def add_noise(y, snr_db, seed=0):
    """Belirli SNR'de beyaz gurultu ekler (Deney C)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(y)).astype(np.float32)
    ps = float(np.mean(y ** 2)) + 1e-12
    pn = float(np.mean(noise ** 2)) + 1e-12
    snr = 10.0 ** (snr_db / 10.0)
    noise = noise * math.sqrt(ps / (snr * pn))
    out = y + noise
    m = np.max(np.abs(out)) + 1e-9
    if m > 1.0:
        out = out / m
    return out.astype(np.float32)


def log_mel(y, sr=SR, n_fft=512, win_length=400, hop_length=160,
            n_mels=64, f_min=20, f_max=8000, top_db=80, normalize=True):
    """Dalga formu -> log-Mel spektrogram (n_mels, T)."""
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_fft=n_fft, win_length=win_length,
        hop_length=hop_length, n_mels=n_mels, f_min=f_min, f_max=f_max,
        power=2.0)
    to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=top_db)
    t = torch.as_tensor(np.ascontiguousarray(y), dtype=torch.float32).unsqueeze(0)
    db = to_db(mel(t)).squeeze(0).numpy()
    if normalize:                           # cümle bazinda standardizasyon
        db = (db - db.mean()) / (db.std() + 1e-5)
    return db.astype(np.float32)


def plot_analysis(y, sr, savepath, title="Ses analizi"):
    """Dalga formu + log-Mel spektrogram grafigi kaydeder."""
    L = log_mel(y, sr)
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.6))
    t = np.arange(len(y)) / sr
    ax[0].plot(t, y, lw=0.6, color="#1f4e79")
    ax[0].set_title(title + " - Dalga formu", fontsize=10)
    ax[0].set_xlabel("Zaman (s)"); ax[0].set_ylabel("Genlik")
    ax[0].grid(alpha=0.25)
    ax[1].imshow(L, origin="lower", aspect="auto", cmap="magma",
                 extent=[0, len(y) / sr, 0, L.shape[0]])
    ax[1].set_title("Log-Mel spektrogram (n_mels=%d, T=%d)" % (L.shape[0], L.shape[1]),
                    fontsize=10)
    ax[1].set_xlabel("Zaman (s)"); ax[1].set_ylabel("Mel kanalı")
    fig.tight_layout()
    fig.savefig(savepath, dpi=160, facecolor="white")
    plt.close(fig)
    return L


if __name__ == "__main__":
    # Kisa kendi kendine test
    sr = SR
    y = np.sin(2 * np.pi * 440 * np.arange(sr) / sr).astype(np.float32) * 0.5
    L = log_mel(y, sr)
    print("dalga boyu:", y.shape, "| log-Mel:", L.shape)
