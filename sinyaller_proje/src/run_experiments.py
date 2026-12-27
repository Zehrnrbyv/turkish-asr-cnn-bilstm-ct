# -*- coding: utf-8 -*-
"""Deney A kosucusu: n_mels / pencere / hop varyasyonlari.

Her varyasyon icin train_model calistirir, en iyi val_CER'i toplar.
Cikti: results/experiments.csv

Ornek:
    python run_experiments.py --epochs 15 --max-samples 200
"""
import os
import argparse
import pandas as pd
import torch

import config
import train as T


def base_params():
    p = {}
    p.update(config.FEATURES)
    p.update(config.MODEL)
    p.update(config.TRAIN)
    return p


def variants():
    v = []
    for nm in (40, 64, 80, 128):
        v.append(("n_mels=%d" % nm, {"n_mels": nm}))
    for w in (320, 400, 480):
        v.append(("win=%d" % w, {"win_length": w}))
    for h in (120, 160, 200):
        v.append(("hop=%d" % h, {"hop_length": h}))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=config.PATHS["manifest"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--out", default="results/experiments.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    if args.max_samples > 0:
        tr = tr.head(args.max_samples)
        va = va.head(max(1, args.max_samples // 3))
    if len(tr) == 0:
        print("Egitim verisi yok. Once kayit/CV ekleyip manifest olusturun.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for name, over in variants():
        p = base_params()
        p.update(over)
        p["epochs"] = args.epochs
        p["batch_size"] = args.batch
        out_dir = os.path.join(config.PATHS["out_dir"], "exp_" + name.replace("=", "_"))
        print(f"\n=== {name} ===")
        best, _, _ = T.train_model(p, tr, va, out_dir, device)
        rows.append({"degisken": name, "val_CER": best, **over})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, encoding="utf-8-sig")
    print("\nSonuclar:", args.out)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
