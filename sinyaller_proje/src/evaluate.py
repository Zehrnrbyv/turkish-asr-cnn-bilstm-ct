# -*- coding: utf-8 -*-
"""Checkpoint ile degerlendirme: WER/CER (genel, kosul ve SNR bazli).

Greedy veya beam search (+ Turkce karakter LM) kullanilabilir.

Ornek:
    python evaluate.py --splits test,test_unseen,test_cond
    python evaluate.py --decoder beam --lm-order 3 --alpha 0.5 --beta 1.0
    python evaluate.py --noise-snr 20,10,5
"""
import os
import argparse
from collections import defaultdict

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
import features as F
from dataset import ASRDataset, ctc_collate, IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, beam_search, CharLM, cer, wer
from train import feature_kwargs


def evaluate_once(df, p, model, device, args, lm, noise_snr):
    rows = df.to_dict("records")
    cache = config.PATHS["cache"] if args.cache else None
    ds = ASRDataset(rows=rows, sr=p["sr"], noise_snr=noise_snr,
                    cache_dir=cache, **feature_kwargs(p))
    dl = DataLoader(ds, batch_size=p["batch_size"], shuffle=False,
                    collate_fn=ctc_collate, num_workers=0)
    out = []
    gi = 0
    with torch.no_grad():
        for padded, lens, tgt, tgt_lens, texts in dl:
            padded = padded.to(device)
            logp = model(padded, lens).log_softmax(dim=2)
            for i in range(len(texts)):
                rec = ds.records[gi]; gi += 1
                ref = normalize_text(rec["text"])
                Li = int(lens[i])
                if args.decoder == "beam":
                    hyp = beam_search(logp[:Li, i, :], IDX2CHAR,
                                      blank=0, beam_width=args.beam_width,
                                      lm=lm, alpha=args.alpha, beta=args.beta)
                else:
                    hyp = greedy_decode(logp[:Li, i, :], IDX2CHAR)
                out.append({
                    "dosya": os.path.basename(rec["path"]),
                    "konusmaci": rec.get("konusmaci", ""),
                    "kosul": rec.get("kosul", ""),
                    "split": rec.get("split", ""),
                    "snr": "" if noise_snr is None else noise_snr,
                    "ref": ref, "hyp": hyp,
                    "cer": cer(ref, hyp), "wer": wer(ref, hyp),
                })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=os.path.join(
        config.PATHS["out_dir"], "best.pt"))
    ap.add_argument("--manifest", default=config.PATHS["manifest"])
    ap.add_argument("--splits", default="test")
    ap.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam-width", type=int, default=10)
    ap.add_argument("--lm-order", type=int, default=3,
                    help="0 = LM kapali")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lm-from", default="train")
    ap.add_argument("--noise-snr", default="", help="orn. 20,10,5")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--out", default="results/predictions.csv")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and
                          torch.cuda.is_available()) else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    p = ck["params"]
    model = CNN_BiLSTM_CTC(n_mels=p["n_mels"],
                           vocab_size=ck.get("vocab_size", VOCAB_SIZE),
                           channels=p["channels"], hidden=p["hidden"],
                           num_layers=p["num_layers"], dropout=p["dropout"],
                           freq_out=p.get("freq_out", 4)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    full = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df = full[full["split"].isin(args.splits.split(","))].reset_index(drop=True)
    if len(df) == 0:
        print("HATA: degerlendirilecek kayit yok.")
        return

    lm = None
    if args.decoder == "beam" and args.lm_order > 0:
        tr = full[full["split"] == args.lm_from]
        texts = [normalize_text(t) for t in tr["metin"]]
        if texts:
            lm = CharLM(texts, IDX2CHAR, order=args.lm_order,
                        vocab_size=len(IDX2CHAR) - 1)
            print(f"LM: {len(texts)} cumle, order={args.lm_order}")

    snrs = [None] if not args.noise_snr.strip() else \
        [float(x) for x in args.noise_snr.split(",")]

    allrows = []
    for snr in snrs:
        rows = evaluate_once(df, p, model, device, args, lm, snr)
        allrows += rows
        label = "clean" if snr is None else f"SNR {snr:g} dB"
        print(f"{label:12s} | n={len(rows):3d} | "
              f"CER {sum(r['cer'] for r in rows)/len(rows):.3f} | "
              f"WER {sum(r['wer'] for r in rows)/len(rows):.3f}")

    out = pd.DataFrame(allrows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    if len(snrs) == 1:
        print("\nKosul bazli:")
        g = defaultdict(list)
        for r in allrows:
            g[r["kosul"] or "?"].append(r)
        for k in sorted(g):
            rr = g[k]
            print("  %-14s n=%3d  CER %.3f  WER %.3f" % (
                k, len(rr),
                sum(x["cer"] for x in rr) / len(rr),
                sum(x["wer"] for x in rr) / len(rr)))
    print("\nTahminler:", args.out)


if __name__ == "__main__":
    main()
