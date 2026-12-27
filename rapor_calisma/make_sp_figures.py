# -*- coding: utf-8 -*-
"""Rapor icin sinyal isleme figurleri: aliasing, pencere spektrumlari,
Mel filtre bankasi ve gercek kayit log-Mel'i."""
import os
import sys
import numpy as np
from scipy.signal import get_window
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sinyaller_proje", "src"))
import features as F      # noqa: E402
import dsp                # noqa: E402


def fig_aliasing(path):
    fs, f0, f_alias = 1500.0, 1000.0, 500.0
    t = np.linspace(0, 0.006, 2000)
    x = np.sin(2 * np.pi * f0 * t)
    n = np.arange(0, 0.006, 1 / fs)
    xn = np.sin(2 * np.pi * f0 * n)
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.plot(t * 1000, x, color="#1f4e79", lw=1.3, label="gerçek x(t), 1 kHz")
    ax.stem(n * 1000, xn, linefmt="C1-", markerfmt="C1o", basefmt=" ",
            label="örnekler (fs = 1.5 kHz)")
    ax.plot(t * 1000, -np.sin(2 * np.pi * f_alias * t), "--", color="C3",
            lw=1.3, label="alias (500 Hz, ters faz)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("Zaman (ms)")
    ax.set_ylabel("Genlik")
    ax.set_title("Örnekleme ve aliasing (Nyquist: fs/2 = 750 Hz < 1 kHz)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def fig_windows(path):
    N, nfft = 400, 4096
    names = [("hamming", "Hamming"), ("hann", "Hann"), ("blackman", "Blackman")]
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    for key, label in names:
        w = get_window(key, N, fftbins=True)
        W = np.abs(np.fft.rfft(w, nfft))
        W = 20 * np.log10(W / W.max() + 1e-12)
        f = np.fft.rfftfreq(nfft, 1 / 16000.0)
        ax.plot(f, W, lw=1.3, label=label)
    ax.set_xlim(0, 2000)
    ax.set_ylim(-120, 5)
    ax.set_xlabel("Frekans (Hz)")
    ax.set_ylabel("Genlik (dB)")
    ax.set_title("Pencere fonksiyonlarının spektrumları (ana lob / yan lob, sızıntı)",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def fig_melfb(path):
    sr, n_fft, n_mels = 16000, 512, 64
    fb = dsp.mel_filterbank(sr, n_fft, n_mels=n_mels, fmin=20, fmax=8000)
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    for i in range(n_mels):
        ax.plot(freqs, fb[i], color="#2b6cb0", lw=0.8)
    ax.set_xlabel("Frekans (Hz)")
    ax.set_ylabel("Ağırlık")
    ax.set_title("Üçgen Mel filtre bankası (n_mels = 64, 20–8000 Hz)", fontsize=10)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def fig_real_logmel(path):
    wav = os.path.join(ROOT, "sinyaller_proje", "data", "raw", "spk01",
                       "spk01_clean_near_normal_S01.wav")
    y, sr = F.load_wav(wav, F.SR)
    y = F.normalize_peak(F.trim_silence(y, sr))
    L = F.log_mel(y, sr, normalize=False)      # dB
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 4.2))
    tt = np.arange(len(y)) / sr
    ax[0].plot(tt, y, lw=0.6, color="#1f4e79")
    ax[0].set_xlabel("Zaman (s)"); ax[0].set_ylabel("Genlik")
    ax[0].set_title("Gerçek kayıt (spk01, S01) – dalga formu", fontsize=9.5)
    im = ax[1].imshow(L, origin="lower", aspect="auto", cmap="magma",
                      extent=[0, len(y) / sr, 0, L.shape[0]])
    ax[1].set_xlabel("Zaman (s)"); ax[1].set_ylabel("Mel kanalı")
    ax[1].set_title("Log-Mel spektrogram (n_mels=64, 25 ms / 10 ms)", fontsize=9.5)
    fig.colorbar(im, ax=ax[1], pad=0.01, label="dB")
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_aliasing(os.path.join(HERE, "fig_aliasing.png"))
    fig_windows(os.path.join(HERE, "fig_windows.png"))
    fig_melfb(os.path.join(HERE, "fig_melfb.png"))
    fig_real_logmel(os.path.join(HERE, "fig_real_logmel.png"))
    print("SP figurleri uretildi.")
