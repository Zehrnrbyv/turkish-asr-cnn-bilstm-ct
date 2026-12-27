# -*- coding: utf-8 -*-
"""Indirilenler'deki kayitlari plana gore adlandirip 16 kHz WAV'a cevirir.

Dosyalar, adlarindaki kayit saatine göre (HHMMSS) ARTAN sirada eslenir.
Ayrica sure/seviye istatistiklerini yazip kosul gruplarini dogrular.

Ornek:
    python ingest_recordings.py --speaker spk01 \
        --pattern "Ses 261209_*.m4a" --source-dir C:/Users/zehra/Downloads
"""
import os
import re
import csv
import glob
import argparse
import subprocess

import numpy as np
import soundfile as sf
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
PLAN = os.path.join(DATA, "kayit_plani.csv")
DEST = os.path.join(DATA, "raw")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def sort_key(path):
    """Dosya adindaki kayit saatine (HHMMSS) veya sayisal ada gore siralar.
    Sayisal adlar (1.aac, 101.aac) plan kodlariyla eslesir -> artan sayi."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"_(\d{6})$", stem)
    if m:
        return (1, m.group(1), 0)
    m2 = re.search(r"(\d+)$", stem)
    if m2:
        return (0, "", int(m2.group(1)))
    return (2, stem, 0)


def convert(src, dst, sr=16000):
    cmd = [FFMPEG, "-y", "-i", src, "-ac", "1", "-ar", str(sr),
           "-sample_fmt", "s16", dst]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def stats(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / sr
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-12)
    peak = float(np.max(np.abs(y)) + 1e-12)
    return dur, 20 * np.log10(rms), 20 * np.log10(peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", default="spk01")
    ap.add_argument("--pattern", default="Ses 261209_*.m4a")
    ap.add_argument("--source-dir", default="C:/Users/zehra/Downloads")
    args = ap.parse_args()

    files = glob.glob(os.path.join(args.source_dir, args.pattern))
    files.sort(key=sort_key)
    report = os.path.join(ROOT, "results", "ingest_%s_mapping.csv" % args.speaker)

    plan = [r for r in csv.DictReader(open(PLAN, encoding="utf-8-sig"))
            if r["konusmaci"] == args.speaker]
    print(f"{len(files)} ses dosyasi, {len(plan)} plan satiri (spk={args.speaker})")
    if len(files) != len(plan):
        print("UYARI: sayilar esit degil! Eslestirme ilk ortak sayiya kadar.")
    n = min(len(files), len(plan))

    outdir = os.path.join(DEST, args.speaker)
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.dirname(report), exist_ok=True)

    rows = []
    for i in range(n):
        src = files[i]
        planrow = plan[i]
        dst = os.path.join(outdir, planrow["dosya"])
        convert(src, dst)
        dur, rms, peak = stats(dst)
        rows.append({
            "sira": i + 1, "ts": os.path.splitext(os.path.basename(src))[0],
            "kaynak": os.path.basename(src), "hedef": planrow["dosya"],
            "metin": planrow["metin"], "kosul": planrow["kosul"],
            "hiz": planrow["hiz"], "mikrofon": planrow["mikrofon"],
            "sure_s": round(dur, 2), "rms_dbfs": round(rms, 1),
            "tepe_dbfs": round(peak, 1),
        })

    with open(report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # grup ozeti (plana gore kosul bloklari)
    print("\nKosul gruplari (plana gore):")
    cur = None; buf = []
    for r in rows + [None]:
        key = (r["kosul"], r["hiz"], r["mikrofon"]) if r else None
        if key != cur and buf:
            durs = [b["sure_s"] for b in buf]
            rmss = [b["rms_dbfs"] for b in buf]
            print("  %-38s n=%2d  sure ort %.2fs (min %.2f max %.2f)  rms ort %.1f dB"
                  % ("%s/%s/%s" % cur, len(buf), np.mean(durs),
                     min(durs), max(durs), np.mean(rmss)))
            buf = []
        cur = key
        if r:
            buf.append(r)

    durs = np.array([r["sure_s"] for r in rows])
    print("\nGenel: sure min %.2f / ort %.2f / max %.2f s" %
          (durs.min(), durs.mean(), durs.max()))
    print("Eslestirme raporu:", report)


if __name__ == "__main__":
    main()
