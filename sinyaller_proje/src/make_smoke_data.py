# -*- coding: utf-8 -*-
"""Sentetik kucuk veri + manifest: train.py/evaluate.py hattini test etmek icin."""
import os
import csv
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "smoke")
AUD = os.path.join(OUT, "audio")
os.makedirs(AUD, exist_ok=True)

TEXTS = ["merhaba", "gunaydin", "tesekkurler", "iyi geceler",
         "nasilsin", "bugun hava guzel", "kucuk kedi uyuyor",
         "sabah erken kalk", "sesimi duyuyor musun", "guzel bir gun"]
sr = 16000
rng = np.random.default_rng(0)

rows = []
for i, text in enumerate(TEXTS):
    dur = 1.2 + 0.2 * (i % 4)
    t = np.arange(int(sr * dur)) / sr
    f0 = 110 + 10 * (i % 5)
    y = sum(g * np.sin(2 * np.pi * k * f0 * t + i)
            for k, g in [(1, 1.0), (2, 0.5), (3, 0.3)])
    env = np.exp(-((t - dur / 2) ** 2) / (2 * (dur / 5) ** 2))
    y = y * env + 0.02 * rng.standard_normal(t.size)
    y = (y / np.max(np.abs(y)) * 0.9).astype(np.float32)
    name = f"smoke_{i:02d}.wav"
    path = os.path.join(AUD, name)
    wavfile.write(path, sr, (y * 32767).astype(np.int16))
    split = "train" if i < 6 else ("val" if i < 8 else "test")
    rows.append([path, text, f"spk{i%3}", "clean", split])

manifest = os.path.join(OUT, "manifest.csv")
with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["dosya", "metin", "konusmaci", "kosul", "split"])
    w.writerows(rows)
print("smoke veri:", len(rows), "| manifest:", manifest)
