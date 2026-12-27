# -*- coding: utf-8 -*-
"""Mozilla Common Voice Turkce alt kumesini indirir -> 16 kHz mono WAV + CSV.

Kullanim:
    python download_common_voice.py --hours 5
    python download_common_voice.py --hours 2 --version 17_0

Gereksinimler:
    pip install soundfile
    huggingface-cli login            (bir kez)
    HF'de veri seti sayfasinda "Agree and access" tiklanmis olmali.
"""
import os
import io
import csv
import argparse
import sys
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from datasets import load_dataset, Audio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "data", "processed", "common_voice")
CSV_OUT = os.path.join(ROOT, "data", "processed", "cv_transcripts.csv")

VERSIONS = ["17_0", "16_1", "15_0", "14_0", "13_0", "12_0", "11_0"]
GENDER_MAP = {"male": "E", "female": "K", "other": "?", "unknown": "?"}


def load_first_available(lang):
    last_err = None
    for v in VERSIONS:
        repo = f"mozilla-foundation/common_voice_{v}"
        try:
            ds = load_dataset(repo, lang, split="train", streaming=True)
            print(f"[OK] Veri seti: {repo} ({lang})")
            return ds, repo
        except Exception as e:
            last_err = e
            print(f"[..] {repo} acilmadi, sonraki deneniyor...")
    raise RuntimeError(
        "Hicbir Common Voice surumu acilamadi. Muhtemelen:\n"
        "  - HF'de sayfada 'Agree and access' tiklanmadi, veya\n"
        "  - huggingface-cli login yapilmadi.\n"
        f"Son hata: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--lang", default="tr")
    ap.add_argument("--min-up", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    target_sec = args.hours * 3600.0

    ds, repo = load_first_available(args.lang)
    # Ham baytlari al; MP3'u kendimiz soundfile ile cozecegiz (torchcodec/ffmpeg gerekmez)
    ds = ds.cast_column("audio", Audio(decode=False))

    rows = []
    total_sec = 0.0
    idx = 0
    for sample in ds:
        if total_sec >= target_sec:
            break
        # temizlik filtresi
        if sample.get("up_votes", 0) < args.min_up or sample.get("down_votes", 0) > 0:
            continue
        text = (sample.get("sentence") or "").strip()
        if not text:
            continue
        audio = sample.get("audio")
        if audio is None:
            continue
        try:
            raw = audio.get("bytes")
            if raw is not None:
                y, sr = sf.read(io.BytesIO(raw), dtype="float32")
            else:                                   # bazi surumlerde dosya yolu verilir
                p = audio.get("path")
                if not p or not os.path.exists(p):
                    continue
                y, sr = sf.read(p, dtype="float32")
        except Exception:
            continue                                # bozuk ornek -> atla
        y = np.asarray(y, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:                             # 16 kHz'e indir
            g = gcd(int(sr), 16000)
            y = resample_poly(y, 16000 // g, int(sr) // g).astype(np.float32)
            sr = 16000
        dur = len(y) / sr
        if dur < 0.3 or dur > 20.0:          # cok kisa/uzun atla
            continue

        idx += 1
        name = f"cv_{idx:06d}.wav"
        path = os.path.join(OUT_DIR, name)
        sf.write(path, np.clip(y, -1, 1), sr, subtype="PCM_16")

        rows.append([
            os.path.join("data", "processed", "common_voice", name),
            text,
            sample.get("client_id", ""),
            GENDER_MAP.get(sample.get("gender", "unknown"), "?"),
            "common_voice", "normal", "unknown",
        ])
        total_sec += dur
        if idx % 200 == 0:
            print(f"  {idx} klip | {total_sec/3600:.2f} saat")

    with open(CSV_OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "metin", "konusmaci", "cinsiyet", "kosul", "hiz", "mikrofon"])
        w.writerows(rows)

    print("\nBitti.")
    print(f"  Klip: {idx}")
    print(f"  Sure: {total_sec/3600:.2f} saat")
    print(f"  Sesler: {OUT_DIR}")
    print(f"  CSV: {CSV_OUT}")
    print(f"  Kaynak: {repo}")


if __name__ == "__main__":
    sys.exit(main())
