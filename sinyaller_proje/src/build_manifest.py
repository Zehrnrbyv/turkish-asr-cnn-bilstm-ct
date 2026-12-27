# -*- coding: utf-8 -*-
"""Kayit plani + Common Voice CSV -> birlesik manifest (split atanmis).

Bolme mantigi:
  OZEL KAYITLAR (konusmaci bagimsiz):
    spk01 temel        -> train
    spk01 ek kosullar  -> test_cond
    spk02 (temel+noise)-> val
    spk03 temel        -> test
    spk03 noise        -> test_cond
  COMMON VOICE: client_id'ye gore %80/%10/%10 (sizinti yok)

Cikti: data/processed/manifest.csv
"""
import os
import csv
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
PLAN = os.path.join(DATA, "kayit_plani.csv")
CV_CSV = os.path.join(DATA, "processed", "cv_transcripts.csv")
FLEURS_CSV = os.path.join(DATA, "processed", "fleurs_transcripts.csv")
OUT = os.path.join(DATA, "processed", "manifest.csv")
COLS = ["dosya", "metin", "konusmaci", "cinsiyet", "kosul", "hiz",
        "mikrofon", "kaynak", "split"]


def find_own(dosya):
    spk = str(dosya).split("_")[0]          # spk01 / spk02 / spk03
    cands = [os.path.join(DATA, "raw", dosya),
             os.path.join(DATA, "raw", spk, dosya),
             os.path.join(DATA, "processed", "own", dosya),
             os.path.join(DATA, "processed", "own", spk, dosya),
             os.path.join(DATA, "processed", dosya),
             os.path.join(ROOT, dosya)]
    for c in cands:
        if os.path.exists(c):
            return os.path.abspath(c)
    return None


def own_split(r):
    spk = r["konusmaci"]
    base = (r["kosul"] == "clean" and r["hiz"] == "normal"
            and r["mikrofon"] == "near")
    if spk == "spk01":
        return "train" if base else "test_cond"
    if spk == "spk02":
        return "val"
    if spk == "spk03":
        if r["kosul"] == "unseen":
            return "test_unseen"
        return "test" if base else "test_cond"
    return "train"


def cv_splits(rows, seed=42):
    ids = sorted({r["konusmaci"] for r in rows})
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_val = max(1, int(round(0.10 * n)))
    n_test = max(1, int(round(0.10 * n)))
    val_ids = set(ids[:n_val])
    test_ids = set(ids[n_val:n_val + n_test])
    for r in rows:
        cid = r["konusmaci"]
        r["split"] = "val" if cid in val_ids else ("test" if cid in test_ids else "train")
    return rows


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out_rows = []

    # --- ozel kayitlar ---
    own_total = 0
    if os.path.exists(PLAN):
        with open(PLAN, encoding="utf-8-sig") as f:
            plan = list(csv.DictReader(f))
        for r in plan:
            p = find_own(r["dosya"])
            if p is None:
                continue
            rec = dict(r)
            rec["dosya"] = p
            rec["kaynak"] = "own"
            rec["split"] = own_split(r)
            out_rows.append(rec)
            own_total += 1
    print("Bulunan ozel kayit:", own_total)

    # --- common voice ---
    cv_total = 0
    if os.path.exists(CV_CSV):
        with open(CV_CSV, encoding="utf-8-sig") as f:
            cv = list(csv.DictReader(f))
        for r in cv:
            r["kaynak"] = "common_voice"
        cv = cv_splits(cv)
        out_rows.extend(cv)
        cv_total = len(cv)
    print("Bulunan common voice:", cv_total)

    # --- FLEURS (acik veri; split CSV'de hazir) ---
    fleurs_total = 0
    if os.path.exists(FLEURS_CSV):
        with open(FLEURS_CSV, encoding="utf-8-sig") as f:
            frows = list(csv.DictReader(f))
        for r in frows:
            p = r["dosya"]
            if not os.path.isabs(p):
                p = os.path.join(ROOT, p)
            if not os.path.exists(p):
                continue
            rec = dict(r)
            rec["dosya"] = os.path.abspath(p)
            rec["kaynak"] = r.get("kaynak", "fleurs")
            rec["split"] = r.get("split", "train")
            out_rows.append(rec)
            fleurs_total += 1
    print("Bulunan FLEURS:", fleurs_total)

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in COLS})

    from collections import Counter
    c = Counter((r["kaynak"], r["split"]) for r in out_rows)
    print("Manifest:", OUT)
    for k in sorted(c):
        print("  %-14s %-10s %d" % (k[0], k[1], c[k]))
    if not out_rows:
        print("UYARI: henuz veri yok. Kayitlari ekleyip tekrar calistirin.")


if __name__ == "__main__":
    main()
