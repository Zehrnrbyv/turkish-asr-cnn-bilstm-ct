# -*- coding: utf-8 -*-
"""Iki CNN-BiLSTM-CTC checkpoint'inin log-olasilik ortalamasi (ensemble).
Istege bagli olarak SNR dongusu destekler.

Ornek:
    python ensemble_eval.py --ck1 ../results/checkpoints/best_final.pt \
        --ck2 ../results/cv_ft/best.pt --decoder greedy --noise-snr 20,10,5 --splits test
"""
import os
import math
import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from dataset import ASRDataset, ctc_collate, IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, beam_search, CharLM, cer, wer
from train import feature_kwargs


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    p = ck["params"]
    m = CNN_BiLSTM_CTC(n_mels=p["n_mels"],
                       vocab_size=ck.get("vocab_size", VOCAB_SIZE),
                       channels=p["channels"], hidden=p["hidden"],
                       num_layers=p["num_layers"], dropout=p["dropout"],
                       freq_out=p.get("freq_out", 4)).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ck1", required=True)
    ap.add_argument("--ck2", required=True)
    ap.add_argument("--manifest", default=config.PATHS["manifest"])
    ap.add_argument("--splits", default="test")
    ap.add_argument("--decoder", choices=["greedy", "beam"], default="beam")
    ap.add_argument("--beam-width", type=int, default=10)
    ap.add_argument("--lm-order", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--noise-snr", default="")
    ap.add_argument("--out", default="results/ensemble_pred.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1, p = load_model(args.ck1, device)
    m2, _ = load_model(args.ck2, device)

    full = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df = full[full["split"].isin(args.splits.split(","))].reset_index(drop=True)

    lm = None
    if args.decoder == "beam" and args.lm_order > 0:
        tr = full[full["split"] == "train"]
        texts = [normalize_text(t) for t in tr["metin"]]
        lm = CharLM(texts, IDX2CHAR, order=args.lm_order,
                    vocab_size=len(IDX2CHAR) - 1)

    snrs = [None] if not args.noise_snr.strip() else \
        [float(x) for x in args.noise_snr.split(",")]

    allrows = []
    for snr in snrs:
        ds = ASRDataset(rows=df.to_dict("records"), sr=p["sr"], noise_snr=snr,
                        **feature_kwargs(p))
        dl = DataLoader(ds, batch_size=p["batch_size"], shuffle=False,
                        collate_fn=ctc_collate, num_workers=0)
        gi = 0
        rows = []
        with torch.no_grad():
            for padded, lens, tgt, tgt_lens, texts in dl:
                padded = padded.to(device)
                lp1 = m1(padded, lens).log_softmax(dim=2)
                lp2 = m2(padded, lens).log_softmax(dim=2)
                lp = torch.logaddexp(lp1, lp2) - math.log(2.0)
                for i in range(len(texts)):
                    rec = ds.records[gi]; gi += 1
                    ref = normalize_text(rec["text"])
                    Li = int(lens[i])
                    if args.decoder == "beam":
                        hyp = beam_search(lp[:Li, i, :], IDX2CHAR, beam_width=args.beam_width,
                                          lm=lm, alpha=args.alpha, beta=args.beta)
                    else:
                        hyp = greedy_decode(lp[:Li, i, :], IDX2CHAR)
                    rows.append({"dosya": os.path.basename(rec["path"]),
                                 "split": rec.get("split", ""), "kosul": rec.get("kosul", ""),
                                 "snr": "" if snr is None else snr,
                                 "ref": ref, "hyp": hyp,
                                 "cer": cer(ref, hyp), "wer": wer(ref, hyp)})
        allrows += rows
        label = "clean" if snr is None else "SNR %g dB" % snr
        print("%-10s n=%3d | CER %.3f | WER %.3f | birebir %.0f%% | CER<=0.20 %.0f%%" % (
            label, len(rows), sum(r["cer"] for r in rows) / len(rows),
            sum(r["wer"] for r in rows) / len(rows),
            sum(1 for r in rows if r["cer"] == 0) / len(rows) * 100,
            sum(1 for r in rows if r["cer"] <= 0.2) / len(rows) * 100))

    out = pd.DataFrame(allrows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("Tahminler:", args.out)


if __name__ == "__main__":
    main()
