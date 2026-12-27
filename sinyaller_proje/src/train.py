# -*- coding: utf-8 -*-
"""Gercek egitim dongusu (CTC) + dogrulama (CER) + erken durdurma.

Ornek:
    python train.py --manifest ../data/processed/manifest.csv --epochs 60
"""
import os
import math
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

import config
import features as F
from dataset import ASRDataset, ctc_collate, IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, cer, wer


class LengthBatchSampler(Sampler):
    """Benzer uzunluktaki ornekleri ayni batch'e koyar (padding israfini azaltir)."""

    def __init__(self, lengths, batch_size, shuffle=True):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        order = np.argsort(self.lengths, kind="stable")
        batches = [order[i:i + self.batch_size].tolist()
                   for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        yield from batches

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def lengths_from_records(records, sr, hop):
    """WAV boyutundan yaklasik kare sayisi (hizli, dosya acmadan)."""
    lens = []
    for rec in records:
        try:
            size = os.path.getsize(rec["path"])
        except OSError:
            size = 44
        dur = max(0.05, (size - 44) / 2.0 / sr)
        lens.append(max(1, int(dur * sr / hop)))
    return lens


def feature_kwargs(p):
    return dict(n_mels=p["n_mels"], n_fft=p["n_fft"], win_length=p["win_length"],
                hop_length=p["hop_length"], f_min=p["f_min"], f_max=p["f_max"])


def build_dataset(df, p, augment=False, cache_dir=None):
    return ASRDataset(rows=df.to_dict("records"), sr=p["sr"],
                      augment=augment, cache_dir=cache_dir,
                      **feature_kwargs(p))


def evaluate_model(model, loader, device):
    model.eval()
    c_sum = w_sum = 0.0
    n = 0
    preds = []
    with torch.no_grad():
        for padded, lens, tgt, tgt_lens, texts in loader:
            padded = padded.to(device)
            logp = model(padded, lens).log_softmax(dim=2)
            for i, ref_raw in enumerate(texts):
                ref = normalize_text(ref_raw)
                Li = int(lens[i])
                hyp = greedy_decode(logp[:Li, i, :], IDX2CHAR)
                c_sum += cer(ref, hyp)
                w_sum += wer(ref, hyp)
                n += 1
                preds.append((ref, hyp))
    return (c_sum / max(1, n), w_sum / max(1, n), preds)


def train_model(p, df_tr, df_va, out_dir, device, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(p["seed"])
    random.seed(p["seed"])
    np.random.seed(p["seed"])

    cache = p.get("cache_dir")
    ds_tr = build_dataset(df_tr, p, augment=p.get("augment", False), cache_dir=cache)
    ds_va = build_dataset(df_va, p, augment=False, cache_dir=cache)
    lens_tr = lengths_from_records(ds_tr.records, p["sr"], p["hop_length"])
    lens_va = lengths_from_records(ds_va.records, p["sr"], p["hop_length"])
    dl_tr = DataLoader(ds_tr, batch_sampler=LengthBatchSampler(lens_tr, p["batch_size"], True),
                       collate_fn=ctc_collate, num_workers=0)
    dl_va = DataLoader(ds_va, batch_sampler=LengthBatchSampler(lens_va, p["batch_size"], False),
                       collate_fn=ctc_collate, num_workers=0)

    model = CNN_BiLSTM_CTC(n_mels=p["n_mels"], vocab_size=VOCAB_SIZE,
                           channels=p["channels"], hidden=p["hidden"],
                           num_layers=p["num_layers"],
                           dropout=p["dropout"],
                           freq_out=p.get("freq_out", 4)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    ckpt = os.path.join(out_dir, "best.pt")
    last = os.path.join(out_dir, "last.pt")
    best = float("inf")
    bad = 0
    hist = []
    start_epoch = 1
    resume = p.get("resume")
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        if "optimizer" in ck:
            try:
                opt.load_state_dict(ck["optimizer"])
            except Exception:
                pass
        for g in opt.param_groups:          # devam ederken LR'i args'tan uygula
            g["lr"] = p["lr"]
        start_epoch = int(ck.get("epoch", 0)) + 1
        best = float(ck.get("best", float("inf")))
        print("devam: %s (epoch %d'den itibaren)" % (resume, start_epoch))

    for epoch in range(start_epoch, start_epoch + p["epochs"]):
        model.train()
        tot, n = 0.0, 0
        for padded, lens, tgt, tgt_lens, texts in dl_tr:
            padded, lens = padded.to(device), lens.to(device)
            tgt, tgt_lens = tgt.to(device), tgt_lens.to(device)
            logp = model(padded, lens).log_softmax(dim=2)
            loss = ctc(logp, tgt, lens, tgt_lens)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p["grad_clip"])
            opt.step()
            tot += loss.item() * len(texts)
            n += len(texts)
        tr_loss = tot / max(1, n)
        va_cer, va_wer, _ = evaluate_model(model, dl_va, device)
        scheduler.step(va_cer)
        hist.append((epoch, tr_loss, va_cer, va_wer))
        if verbose:
            print(f"epoch {epoch:3d} | train_loss {tr_loss:.4f} | "
                  f"val_CER {va_cer:.3f} | val_WER {va_wer:.3f}")
        torch.save({"state_dict": model.state_dict(), "params": p,
                    "vocab_size": VOCAB_SIZE, "optimizer": opt.state_dict(),
                    "epoch": epoch, "best": best, "hist": hist}, last)
        if va_cer < best - 1e-4:
            best = va_cer
            bad = 0
            torch.save({"state_dict": model.state_dict(), "params": p,
                        "vocab_size": VOCAB_SIZE, "optimizer": opt.state_dict(),
                        "epoch": epoch, "best": best, "hist": hist}, ckpt)
        else:
            bad += 1
            if bad >= p["patience"]:
                if verbose:
                    print(f"Erken durdurma (patience={p['patience']}).")
                break
    return best, ckpt, hist


def get_params(args):
    p = {}
    p.update(config.FEATURES)
    p.update(config.MODEL)
    p.update(config.TRAIN)
    p["n_mels"] = args.n_mels
    p["n_fft"] = args.n_fft
    p["win_length"] = args.win
    p["hop_length"] = args.hop
    p["hidden"] = args.hidden
    p["num_layers"] = args.layers
    p["epochs"] = args.epochs
    p["batch_size"] = args.batch
    p["lr"] = args.lr
    p["patience"] = args.patience
    p["augment"] = args.augment
    p["cache_dir"] = config.PATHS["cache"] if args.cache else None
    p["resume"] = args.resume
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=config.PATHS["manifest"])
    ap.add_argument("--train-splits", default="train")
    ap.add_argument("--val-splits", default="val")
    ap.add_argument("--epochs", type=int, default=config.TRAIN["epochs"])
    ap.add_argument("--batch", type=int, default=config.TRAIN["batch_size"])
    ap.add_argument("--lr", type=float, default=config.TRAIN["lr"])
    ap.add_argument("--patience", type=int, default=config.TRAIN["patience"])
    ap.add_argument("--n-mels", type=int, default=config.FEATURES["n_mels"])
    ap.add_argument("--n-fft", type=int, default=config.FEATURES["n_fft"])
    ap.add_argument("--win", type=int, default=config.FEATURES["win_length"])
    ap.add_argument("--hop", type=int, default=config.FEATURES["hop_length"])
    ap.add_argument("--hidden", type=int, default=config.MODEL["hidden"])
    ap.add_argument("--layers", type=int, default=config.MODEL["num_layers"])
    ap.add_argument("--augment", action="store_true",
                    help="SpecAugment (egitim setinde)")
    ap.add_argument("--cache", action="store_true",
                    help="log-Mel ozelliklerini onbellege al (hiz)")
    ap.add_argument("--resume", default="",
                    help="buradan devam et (orn. best.pt / last.pt)")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--out", default=config.PATHS["out_dir"])
    args = ap.parse_args()

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    tr = df[df["split"].isin(args.train_splits.split(","))]
    va = df[df["split"].isin(args.val_splits.split(","))]
    if args.max_samples > 0:
        tr = tr.head(args.max_samples)
        va = va.head(max(1, args.max_samples // 3))
    if len(tr) == 0:
        print("HATA: egitim seti bos. Kayitlari/Common Voice'u ekleyip "
              "build_manifest.py calistirin.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"train={len(tr)} val={len(va)} device={device}")
    p = get_params(args)
    best, ckpt, _ = train_model(p, tr, va, args.out, device)
    print(f"En iyi val_CER={best:.3f} | checkpoint={ckpt}")


if __name__ == "__main__":
    main()
