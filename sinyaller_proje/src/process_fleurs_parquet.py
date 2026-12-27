# -*- coding: utf-8 -*-
"""Yerel FLEURS parquet dosyalarini 16 kHz WAV + CSV'ye cevirir (coklu giris).

Bellek dostu: pyarrow ile kucuk batch'ler halinde okur, satir satir yazar.
CSV her satirda flush edilir (kesilmede kaybolmaz).

Ornek:
    python process_fleurs_parquet.py \
      --inputs "C:/.../train-00000-of-00001.parquet=train" \
               "C:/.../validation-00000-of-00001.parquet=val" \
               "C:/.../test-00000-of-00001.parquet=test"
"""
import os
import io
import csv
import argparse
from math import gcd

import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "data", "processed", "fleurs")
CSV_OUT = os.path.join(ROOT, "data", "processed", "fleurs_transcripts.csv")
GENDER = {0: "E", 1: "K", 2: "?"}
SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="path=tag biçiminde bir veya daha çok parquet")
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--max-hours", type=float, default=0.0, help="0 = sinirsiz")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    f = open(CSV_OUT, "w", newline="", encoding="utf-8-sig")
    w = csv.writer(f)
    w.writerow(["dosya", "metin", "konusmaci", "cinsiyet", "kosul",
                "hiz", "mikrofon", "kaynak", "split"])
    f.flush()

    target = args.max_hours * 3600.0
    idx = 0
    total = 0.0

    def run(path, tag):
        nonlocal idx, total
        pf = pq.ParquetFile(path)
        print("isleniyor: %s (%d satir)" % (os.path.basename(path), pf.metadata.num_rows))
        for batch in pf.iter_batches(batch_size=8, columns=[
                "id", "audio", "transcription", "raw_transcription", "gender"]):
            for row in batch.to_pylist():
                if target and total >= target:
                    return
                text = (row.get("transcription") or row.get("raw_transcription") or "").strip()
                if not text:
                    continue
                a = row.get("audio") or {}
                raw = a.get("bytes")
                if raw is None:
                    continue
                try:
                    y, sr = sf.read(io.BytesIO(raw), dtype="float32")
                except Exception:
                    continue
                y = np.asarray(y, dtype=np.float32)
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != SR:
                    g = gcd(int(sr), SR)
                    y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
                dur = len(y) / SR
                if dur < args.min_dur or dur > args.max_dur:
                    continue
                idx += 1
                name = "fleurs_%06d.wav" % idx
                sf.write(os.path.join(OUT_DIR, name), np.clip(y, -1, 1), SR,
                         subtype="PCM_16")
                w.writerow([os.path.join("data", "processed", "fleurs", name),
                            text, "fleurs_%s" % row.get("id", idx),
                            GENDER.get(row.get("gender"), "?"),
                            "fleurs_" + tag, "normal", "unknown",
                            "fleurs", "train"])
                f.flush()
                total += dur
                if idx % 200 == 0:
                    print("  %d klip | %.2f saat" % (idx, total / 3600))

    for spec in args.inputs:
        if "=" in spec:
            path, tag = spec.rsplit("=", 1)
        else:
            path, tag = spec, "train"
        run(path, tag)

    f.close()
    print("\nBitti: %d klip | %.2f saat" % (idx, total / 3600))
    print("CSV:", CSV_OUT)


if __name__ == "__main__":
    main()
