# -*- coding: utf-8 -*-
"""Tek ses dosyasi -> metin (uctan uca cikarim).

Ornek:
    python predict.py --checkpoint ../results/checkpoints/best.pt --file kayit.wav
    python predict.py --decoder beam --lm-manifest ../data/processed/manifest.csv
"""
import argparse
import math
import torch

import config
import features as F
from dataset import IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, beam_search, CharLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=config.PATHS["out_dir"] + "/best.pt")
    ap.add_argument("--ck2", default="",
                    help="istege bagli ikinci checkpoint (topluluk/ensemble)")
    ap.add_argument("--file", required=True)
    ap.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    ap.add_argument("--beam-width", type=int, default=10)
    ap.add_argument("--lm-order", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lm-manifest", default="")
    ap.add_argument("--lm-split", default="train")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    p = ck["params"]
    model = CNN_BiLSTM_CTC(n_mels=p["n_mels"],
                           vocab_size=ck.get("vocab_size", VOCAB_SIZE),
                           channels=p["channels"], hidden=p["hidden"],
                           num_layers=p["num_layers"], dropout=p["dropout"],
                           freq_out=p.get("freq_out", 4)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    model2 = None
    if args.ck2:
        ck2 = torch.load(args.ck2, map_location=device, weights_only=False)
        p2 = ck2["params"]
        model2 = CNN_BiLSTM_CTC(n_mels=p2["n_mels"],
                                vocab_size=ck2.get("vocab_size", VOCAB_SIZE),
                                channels=p2["channels"], hidden=p2["hidden"],
                                num_layers=p2["num_layers"], dropout=p2["dropout"],
                                freq_out=p2.get("freq_out", 4)).to(device)
        model2.load_state_dict(ck2["state_dict"])
        model2.eval()

    y, sr = F.load_wav(args.file, p["sr"])
    y = F.normalize_peak(F.trim_silence(y, sr))
    mel = F.log_mel(y, sr, n_fft=p["n_fft"], win_length=p["win_length"],
                    hop_length=p["hop_length"], n_mels=p["n_mels"],
                    f_min=p["f_min"], f_max=p["f_max"])
    x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,mels,T)
    T = x.size(3)

    with torch.no_grad():
        logp = model(x, torch.tensor([T])).log_softmax(dim=2)       # (T,1,V)
        if model2 is not None:
            logp2 = model2(x, torch.tensor([T])).log_softmax(dim=2)
            logp = torch.logaddexp(logp, logp2) - math.log(2.0)

    lm = None
    if args.decoder == "beam" and args.lm_order > 0 and args.lm_manifest:
        import pandas as pd
        df = pd.read_csv(args.lm_manifest, encoding="utf-8-sig")
        df = df[df["split"] == args.lm_split]
        texts = [normalize_text(t) for t in df["metin"]]
        if texts:
            lm = CharLM(texts, IDX2CHAR, order=args.lm_order,
                        vocab_size=len(IDX2CHAR) - 1)

    if args.decoder == "beam":
        text = beam_search(logp[:, 0, :], IDX2CHAR, beam_width=args.beam_width,
                           lm=lm, alpha=args.alpha, beta=args.beta)
    else:
        text = greedy_decode(logp[:, 0, :], IDX2CHAR)
    print("Metin:", text)


if __name__ == "__main__":
    main()
