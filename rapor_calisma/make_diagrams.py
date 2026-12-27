# -*- coding: utf-8 -*-
"""Rapor icin sekiller: use-case, bilesen mimarisi, ornek log-Mel spektrogram."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Circle

OUT = os.path.dirname(os.path.abspath(__file__))

EDGE = "#2b2b2b"
FILL = "#dce8f5"
FILL2 = "#eaf3e6"
FILL3 = "#f7e6d4"
TXT = "#1a1a1a"

def box(ax, x, y, w, h, text, fill=FILL, fs=10.5, bold=False):
    r = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                       linewidth=1.3, edgecolor=EDGE, facecolor=fill)
    ax.add_patch(r)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            color=TXT, fontweight=("bold" if bold else "normal"))

def arrow(ax, p1, p2, style="-|>", lw=1.4, ls="-", color="#333333"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle=style, lw=lw, linestyle=ls, color=color,
                                shrinkA=2, shrinkB=2))

def actor(ax, x, y, label, scale=1.0):
    # stick figure, y = baseline (feet)
    s = scale
    ax.add_patch(Circle((x, y + 9*s), 2.2*s, fill=False, ec=EDGE, lw=1.4))
    ax.plot([x, x], [y + 6.8*s, y + 1.5*s], color=EDGE, lw=1.4)
    ax.plot([x - 3.2*s, x + 3.2*s], [y + 5.2*s, y + 5.2*s], color=EDGE, lw=1.4)
    ax.plot([x, x - 2.6*s], [y + 1.5*s, y - 2.5*s], color=EDGE, lw=1.4)
    ax.plot([x, x + 2.6*s], [y + 1.5*s, y - 2.5*s], color=EDGE, lw=1.4)
    ax.text(x, y - 5.5*s, label, ha="center", va="top", fontsize=10.5,
            fontweight="bold", color=TXT)

# ---------------------------------------------------------------- Figure 1
def figure_usecase(path):
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    ax.add_patch(FancyBboxPatch((26, 6), 70, 88, boxstyle="round,pad=0.4,rounding_size=1.5",
                               fill=False, ec=EDGE, lw=1.4, ls="--"))
    ax.text(61, 91, "Sistem (Ses-Metin Dönüştürme Uygulaması)", ha="center",
            va="center", fontsize=11, fontweight="bold", color=TXT)

    actor(ax, 9, 62, "Kullanıcı", 1.15)

    cases = [
        (84, "Ses kaydı yükle / kaydet"),
        (72, "Sinyali ön işle"),
        (60, "Log-Mel öznitelik çıkar"),
        (48, "Modeli eğit"),
        (36, "Konuşmayı metne dönüştür"),
        (24, "Sonuçları değerlendir / görüntüle"),
    ]
    cx = 62; w = 44; h = 9
    for cy, label in cases:
        ax.add_patch(Ellipse((cx, cy), w, h, facecolor=FILL, edgecolor=EDGE, lw=1.3))
        ax.text(cx, cy, label, ha="center", va="center", fontsize=9.6, color=TXT)
        # association line from actor to left edge of ellipse
        ax.plot([12, cx - w/2], [66, cy], color="#555555", lw=1.0)

    # <<include>> : metne donustur -> log-Mel cikar (sag kenardan dolasarak)
    dash = (0, (4, 3))
    ax.plot([84, 90], [36, 36], color="#555555", lw=1.1, ls=dash)
    ax.plot([90, 90], [36, 60], color="#555555", lw=1.1, ls=dash)
    ax.annotate("", xy=(84, 60), xytext=(90, 60),
                arrowprops=dict(arrowstyle="-|>", lw=1.1, linestyle=dash,
                                color="#555555", shrinkA=0, shrinkB=0))
    ax.text(91.5, 48, "<<include>>", fontsize=8.2, style="italic",
            color="#444444", rotation=90, ha="center", va="center")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------------------------------------------------------- Figure 2
def figure_component(path):
    fig, ax = plt.subplots(figsize=(11.2, 6.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    # UI
    box(ax, 29, 86, 42, 9, "Kullanıcı Arayüzü\n(CLI / Grafik Arayüz)", FILL3, 10, True)

    # pipeline
    y = 60; h = 11
    boxes = [
        (3, 13, "Ses Girişi\n(okuma / kayıt)"),
        (19, 13, "Ön İşleme\n(yeniden örnekleme,\nnormalizasyon, VAD)"),
        (35, 13, "Log-Mel\nÖznitelik Çıkarıcı"),
        (51, 13, "CNN\nBlokları"),
        (67, 13, "BiLSTM\nKatmanları"),
        (83, 14, "CTC\nÇözümleyici"),
    ]
    centers = []
    for bx, bw, label in boxes:
        box(ax, bx, y, bw, h, label, FILL, (8.0 if "Ön İşleme" in label else 9.2))
        centers.append((bx, bw))
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][1]
        x2 = boxes[i+1][0]
        arrow(ax, (x1, y + h/2), (x2, y + h/2))

    # output
    box(ax, 83, 40, 14, 8, "Metin Çıktısı", FILL2, 10, True)
    arrow(ax, (90, y), (90, 48))

    # data store
    box(ax, 3, 40, 28, 9, "Veri Deposu\n(ses dosyaları, transkriptler)", FILL2, 9.2)
    arrow(ax, (10, 49), (10, y))          # data -> audio input

    # training module
    box(ax, 36, 38, 20, 9, "Eğitim Modülü\n(kayıp, optimizer)", FILL3, 9.2)
    arrow(ax, (46, 47), (57, y))          # training -> CNN
    arrow(ax, (52, 47), (73, y))          # training -> BiLSTM

    # evaluation module
    box(ax, 60, 38, 20, 9, "Değerlendirme Modülü\n(WER / CER)", FILL3, 9.2)
    arrow(ax, (83, 44), (75, 47))

    # technical note
    ax.text(50, 8, "Teknolojiler:  Python · PyTorch · torchaudio / librosa · NumPy · Matplotlib · pandas",
            ha="center", va="center", fontsize=9.5, style="italic", color="#333333")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ---------------------------------------------------------------- Figure 3
def hz2mel(f):  return 2595.0 * np.log10(1.0 + f / 700.0)
def mel2hz(m):  return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def mel_filterbank(sr, n_fft, n_mels=64, fmin=20.0, fmax=8000.0):
    n_freq = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freq)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    fb = np.zeros((n_mels, n_freq))
    for m in range(1, n_mels + 1):
        lo, ce, hi = hz[m-1], hz[m], hz[m+1]
        left = (freqs - lo) / (ce - lo + 1e-9)
        right = (hi - freqs) / (hi - ce + 1e-9)
        fb[m-1] = np.clip(np.minimum(left, right), 0, None)
    return fb

def figure_logmel(path):
    sr = 16000
    dur = 1.4
    t = np.arange(int(sr * dur)) / sr
    # speech-like synthetic signal: formant-ish tones with envelope + noise
    env = 0.5 * (1 + np.sin(2*np.pi*1.3*t))
    sig = (0.6*np.sin(2*np.pi*220*t) + 0.35*np.sin(2*np.pi*640*t) +
           0.25*np.sin(2*np.pi*1200*t) + 0.15*np.sin(2*np.pi*2500*t))
    sig = sig * env + 0.05*np.random.default_rng(0).standard_normal(t.size)

    n_fft = 512; win = 400; hop = 160
    window = np.hamming(win)
    frames = []
    for start in range(0, len(sig) - win, hop):
        seg = sig[start:start+win] * window
        spec = np.abs(np.fft.rfft(seg, n_fft))
        frames.append(spec)
    S = np.array(frames).T                       # freq x time
    fb = mel_filterbank(sr, n_fft, n_mels=64, fmin=20, fmax=8000)
    mel = fb @ S
    logmel = 20 * np.log10(mel + 1e-8)
    logmel = np.clip(logmel, logmel.max() - 80, logmel.max())

    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    im = ax.imshow(logmel, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, dur, 0, 64])
    ax.set_xlabel("Zaman (s)")
    ax.set_ylabel("Mel kanalı (n_mels = 64)")
    ax.set_title("Örnek log-Mel spektrogram (pencere = 25 ms, hop = 10 ms, n_fft = 512)",
                 fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("dB", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    figure_usecase(os.path.join(OUT, "fig1_usecase.png"))
    figure_component(os.path.join(OUT, "fig2_component.png"))
    figure_logmel(os.path.join(OUT, "fig3_logmel.png"))
    print("Sekiller uretildi:", OUT)
