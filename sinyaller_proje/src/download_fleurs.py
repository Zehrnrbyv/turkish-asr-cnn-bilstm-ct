# -*- coding: utf-8 -*-
"""Google FLEURS Turkce (tr_tr) egitim setini indirir -> 16 kHz WAV + CSV.

Common Voice HF depoları bos oldugu icin acik veri kaynagi olarak FLEURS kullanilir.

Ornek:
    python download_fleurs.py --hours 4
"""
import os
import io
import csv
import argparse

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd
from datasets import load_dataset, Audio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "data", "processed", "fleurs")
CSV_OUT = os.path.join(ROOT, "data", "processed", "fleurs_transcripts.csv")

GENDER = {0: "E", 1: "K", 2: "?"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--dataset", default="google/fleurs")
    ap.add_argument("--config", default="tr_tr")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    target = args.hours * 3600.0
    ds = load_dataset(args.dataset, args.config, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    rows = []
    total = 0.0
    idx = 0
    for s in ds:
        if total >= target:
            break
        text = (s.get("transcription") or s.get("raw_transcription") or "").strip()
        if not text:
            continue
        a = s.get("audio")
        if not a:
            continue
        try:
            raw = a.get("bytes")
            if raw is not None:
                y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            else:
                p = a.get("path")
                if not p or not os.path.exists(p):
                    continue
                y, sr = sf.read(p, dtype="float32")
        except Exception:
            continue
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:
            g = gcd(int(sr), 16000)
            y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
            sr = 16000
        dur = len(y) / 16000.0
        if dur < args.min_dur or dur > args.max_dur:
            continue

        idx += 1
        name = "fleurs_%06d.wav" % idx
        path = os.path.join(OUT_DIR, name)
        sf.write(path, np.clip(y, -1, 1), 16000, subtype="PCM_16")
        rows.append([
            os.path.join("data", "processed", "fleurs", name),
            text,
            "fleurs_%s" % s.get("id", idx),
            GENDER.get(s.get("gender"), "?"),
            "fleurs", "normal", "unknown", "fleurs", "train",
        ])
        total += dur
        if idx % 200 == 0:
            print("  %d klip | %.2f saat" % (idx, total / 3600))

    with open(CSV_OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "metin", "konusmaci", "cinsiyet", "kosul",
                    "hiz", "mikrofon", "kaynak", "split"])
        w.writerows(rows)

    print("\nBitti.")
    print("  Klip:", idx)
    print("  Sure: %.2f saat" % (total / 3600))
    print("  Sesler:", OUT_DIR)
    print("  CSV:", CSV_OUT)


if __name__ == "__main__":
    main()
