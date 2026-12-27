# -*- coding: utf-8 -*-
"""FLEURS + Common Voice (train) + kendi kayitlari -> birlesik fine-tune manifest.

Dogrulama yalnizca kendi spk02 (val) kalir; test kendi spk03'tedir.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
COLS = ["dosya", "metin", "konusmaci", "cinsiyet", "kosul", "hiz",
        "mikrofon", "kaynak", "split"]


def main():
    fleurs = pd.read_csv(os.path.join(ROOT, "data", "processed", "fleurs_transcripts.csv"),
                         encoding="utf-8-sig")
    fleurs["split"] = "train"
    cv_path = os.path.join(ROOT, "data", "processed", "cv_transcripts.csv")
    if os.path.exists(cv_path):
        cv = pd.read_csv(cv_path, encoding="utf-8-sig")
        cv["split"] = "train"
        cv["kaynak"] = "common_voice"
    else:
        cv = fleurs.iloc[0:0].copy()

    own = pd.read_csv(os.path.join(ROOT, "data", "processed", "manifest.csv"),
                      encoding="utf-8-sig")
    own = own[(own["kaynak"] == "own") &
              (own["split"].isin(["train", "val"]))]

    out = pd.concat([fleurs[COLS], cv[COLS], own[COLS]], ignore_index=True)
    path = os.path.join(ROOT, "data", "processed", "combined_ft_manifest.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("fleurs:", len(fleurs), "| cv:", len(cv), "| own:", len(own))
    print("toplam:", len(out), "| hedef:", path)


if __name__ == "__main__":
    main()
