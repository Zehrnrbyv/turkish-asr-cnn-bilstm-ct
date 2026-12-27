# -*- coding: utf-8 -*-
"""Common Voice TR parquet -> 16 kHz WAV + CSV (kalite filtreli).

Bellek dostu: pyarrow kucuk batch'ler, satir satir yazim + flush.

Ornek:
    python process_cv_parquet.py --paths-file ../results/cv_parquet_paths.txt --max-hours 15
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
OUT_DIR = os.path.join(ROOT, "data", "processed", "common_voice")
CSV_OUT = os.path.join(ROOT, "data", "processed", "cv_transcripts.csv")
SR = 16000

GENDER = {"male_masculine": "E", "female_feminine": "K",
          "male": "E", "female": "K"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths-file", required=True)
    ap.add_argument("--max-hours", type=float, default=15.0)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--min-up", type=int, default=1)
    args = ap.parse_args()

    paths = [l.strip() for l in open(args.paths_file, encoding="utf-8") if l.strip()]
    os.makedirs(OUT_DIR, exist_ok=True)
    f = open(CSV_OUT, "w", newline="", encoding="utf-8-sig")
    w = csv.writer(f)
    w.writerow(["dosya", "metin", "konusmaci", "cinsiyet", "kosul",
                "hiz", "mikrofon", "kaynak", "split"])
    f.flush()

    target = args.max_hours * 3600.0
    idx = 0
    total = 0.0
    kept = 0

    for path in paths:
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
        use = [c for c in ["sentence", "audio", "up_votes", "down_votes",
                           "gender", "client_id"] if c in cols]
        print("isleniyor: %s (%d satir)" % (os.path.basename(path), pf.metadata.num_rows))
        for batch in pf.iter_batches(batch_size=8, columns=use):
            for row in batch.to_pylist():
                if total >= target:
                    break
                text = (row.get("sentence") or "").strip()
                if not text:
                    continue
                if "up_votes" in row and (row.get("up_votes") or 0) < args.min_up:
                    continue
                if (row.get("down_votes") or 0) > 0:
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
                name = "cv_%06d.wav" % idx
                sf.write(os.path.join(OUT_DIR, name), np.clip(y, -1, 1), SR,
                         subtype="PCM_16")
                w.writerow([os.path.join("data", "processed", "common_voice", name),
                            text, row.get("client_id", ""),
                            GENDER.get(row.get("gender", ""), "?"),
                            "common_voice", "normal", "unknown",
                            "common_voice", "train"])
                f.flush()
                total += dur
                kept += 1
                if idx % 500 == 0:
                    print("  %d klip | %.2f saat" % (idx, total / 3600))
            if total >= target:
                break
        if total >= target:
            break

    f.close()
    print("\nBitti: %d klip | %.2f saat" % (idx, total / 3600))
    print("CSV:", CSV_OUT)


if __name__ == "__main__":
    main()
