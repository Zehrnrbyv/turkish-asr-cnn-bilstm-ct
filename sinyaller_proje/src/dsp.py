# -*- coding: utf-8 -*-
"""Donusumlerin ACIK MATEMATIKSEL gerceklenmesi (ders notasyonuyla).

x(t) -> ornekleme -> cerceveleme+pencere -> DFT/STFT -> guc -> Mel -> log
Kutuphane kara kutusu yok; her adim elle yazildi. Sonunda torchaudio ile
karsilastirip birebir dogruluyoruz.
"""
import numpy as np
from scipy.signal import get_window

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------- Mel olcegi ----------
def hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel2hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr, n_fft, n_mels=64, fmin=20.0, fmax=8000.0):
    """Ucgen Mel filtreleri: (n_mels, n_freq)."""
    n_freq = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freq)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    fb = np.zeros((n_mels, n_freq), dtype=np.float64)
    for m in range(1, n_mels + 1):
        lo, ce, hi = hz[m - 1], hz[m], hz[m + 1]
        left = (freqs - lo) / (ce - lo + 1e-12)
        right = (hi - freqs) / (hi - ce + 1e-12)
        fb[m - 1] = np.clip(np.minimum(left, right), 0, None)
    return fb


# ---------- STFT / guc spektrumu ----------
def stft_power(y, n_fft=512, win_length=400, hop_length=160,
               window="hann", center=True):
    """X[m,k] = sum_n x[n] w[n-mH] e^{-j2pi kn/N}; guc |X|^2 (n_freq, n_frames)."""
    w = get_window(window, win_length, fftbins=True).astype(np.float64)
    if win_length < n_fft:                       # pencereyi n_fft'ye orta hizala
        left = (n_fft - win_length) // 2
        w = np.pad(w, (left, n_fft - win_length - left))
    if center:
        y = np.pad(np.asarray(y, dtype=np.float64), n_fft // 2, mode="reflect")
    n_frames = 1 + (len(y) - n_fft) // hop_length
    idx = np.arange(n_fft)[None, :] + hop_length * np.arange(n_frames)[:, None]
    frames = y[idx] * w[None, :]                 # cerceveleme * pencere
    X = np.fft.rfft(frames, n=n_fft, axis=1)     # DFT
    return (np.abs(X) ** 2).T.astype(np.float64)  # (n_freq, n_frames)


def log_mel_dsp(y, sr=16000, n_fft=512, win_length=400, hop_length=160,
                n_mels=64, f_min=20.0, f_max=8000.0, top_db=80.0,
                normalize=True, window="hann"):
    """Tum donusum zinciri, elle: (n_mels, T)."""
    P = stft_power(y, n_fft, win_length, hop_length, window=window)
    fb = mel_filterbank(sr, n_fft, n_mels, f_min, f_max)
    mel_power = fb @ P                            # Mel izdusumu
    db = 10.0 * np.log10(mel_power + 1e-10)       # log (dB)
    db = np.maximum(db, db.max() - top_db)        # taban kirpma
    if normalize:
        db = (db - db.mean()) / (db.std() + 1e-5)
    return db.astype(np.float32)


# ---------- torchaudio ile dogrulama ----------
def _demo():
    import features as F
    sr = F.SR
    t = np.arange(int(sr * 1.5)) / sr
    env = np.clip(np.exp(-((t - 0.4) ** 2) / (2 * 0.1 ** 2)) +
                  np.exp(-((t - 1.0) ** 2) / (2 * 0.12 ** 2)), 0, 1)
    y = (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 660 * t)) * env
    y = (y / np.max(np.abs(y)) * 0.9).astype(np.float32)

    L_manual = log_mel_dsp(y, sr, normalize=False)
    L_torch = F.log_mel(y, sr, normalize=False)

    # ayni boyuta kirp (center/pad farki olabilir)
    T = min(L_manual.shape[1], L_torch.shape[1])
    a = L_manual[:, :T].ravel()
    b = L_torch[:, :T].ravel()
    corr = np.corrcoef(a, b)[0, 1]
    mae = np.mean(np.abs(a - b))

    print("elle sekli :", L_manual.shape)
    print("torch sekli:", L_torch.shape)
    print("korelasyon :", round(float(corr), 5))
    print("ortalama mutlak fark (dB):", round(float(mae), 4))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].imshow(L_manual, origin="lower", aspect="auto", cmap="magma")
    ax[0].set_title("Elle (dsp.py)")
    ax[1].imshow(L_torch, origin="lower", aspect="auto", cmap="magma")
    ax[1].set_title("torchaudio")
    for a_ in ax:
        a_.set_xlabel("zaman karesi"); a_.set_ylabel("Mel kanalı")
    fig.tight_layout()
    import os
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "dsp_vs_torchaudio.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print("grafik:", out)


if __name__ == "__main__":
    _demo()
