# -*- coding: utf-8 -*-
"""CTC hizalama gorsellestirmesi: hangi ses karesi hangi harfe karsilik geliyor.

Ornek:
    python visualize_alignment.py --checkpoint ../results/checkpoints/best.pt \
        --manifest ../data/processed/manifest.csv --split test --index 0
"""
import os
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from dataset import ASRDataset, IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode
from train import feature_kwargs

NEG = -1e30


def ctc_align(logp, target):
    """CTC Viterbi hizalamasi. logp (T,V), target: indeks listesi.
    Donus: path (her karenin genisletilmis durumu), ext (durum->sembol)."""
    T, V = logp.shape
    L = len(target)
    S = 2 * L + 1
    ext = [0 if s % 2 == 0 else target[s // 2] for s in range(S)]
    lp = logp[:, ext]                      # (T,S)
    alpha = np.full((T, S), NEG)
    alpha[0, 0] = lp[0, 0]
    if S > 1:
        alpha[0, 1] = lp[0, 1]
    for t in range(1, T):
        for s in range(S):
            a = alpha[t - 1, s]
            if s - 1 >= 0:
                a = np.logaddexp(a, alpha[t - 1, s - 1])
            if s - 2 >= 0 and ext[s] != 0 and ext[s] != ext[s - 2]:
                a = np.logaddexp(a, alpha[t - 1, s - 2])
            alpha[t, s] = a + lp[t, s]
    end = S - 1
    if S >= 2 and alpha[T - 1, S - 2] > alpha[T - 1, S - 1]:
        end = S - 2
    path = [0] * T
    path[T - 1] = end
    s = end
    for t in range(T - 1, 0, -1):
        cands = [(alpha[t - 1, s], s)]
        if s - 1 >= 0:
            cands.append((alpha[t - 1, s - 1], s - 1))
        if s - 2 >= 0 and ext[s] != 0 and ext[s] != ext[s - 2]:
            cands.append((alpha[t - 1, s - 2], s - 2))
        s = max(cands, key=lambda x: x[0])[1]
        path[t - 1] = s
    return path, ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=config.PATHS["out_dir"] + "/best.pt")
    ap.add_argument("--manifest", default=config.PATHS["manifest"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default="results/ctc_alignment.png")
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

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df = df[df["split"] == args.split].reset_index(drop=True)
    if len(df) == 0:
        print("Kayit yok."); return
    row = df.iloc[args.index].to_dict()

    ds = ASRDataset(rows=[row], sr=p["sr"], **feature_kwargs(p))
    x, tgt, text = ds[0]
    x = x.unsqueeze(0).to(device)           # (1,1,mels,T)
    with torch.no_grad():
        logp = model(x, torch.tensor([x.size(3)])).log_softmax(dim=2)
    lp = logp[:, 0, :].cpu().numpy()        # (T,V)
    ref = normalize_text(text)
    hyp = greedy_decode(logp[:, 0, :], IDX2CHAR)

    target = tgt.tolist()
    path, ext = ctc_align(lp, target)

    # gorsel
    fig, ax = plt.subplots(2, 1, figsize=(11, 6.2),
                           gridspec_kw={"height_ratios": [3, 1.2]})
    ax[0].imshow(np.exp(lp).T, origin="lower", aspect="auto", cmap="magma")
    ax[0].set_yticks(range(len(IDX2CHAR)))
    ax[0].set_yticklabels([IDX2CHAR[i] for i in range(len(IDX2CHAR))], fontsize=7)
    ax[0].set_xlabel("Zaman karesi")
    ax[0].set_ylabel("Sembol")
    ax[0].set_title(f"CTC posterior  |  ref: {ref}  |  cikti: {hyp}", fontsize=10)

    # hizalama seritleri: her karakterin kapladigi kareler
    L = len(target)
    for k in range(L):
        state = 2 * k + 1
        frames = [t for t in range(len(path)) if path[t] == state]
        if not frames:
            continue
        ax[1].barh(k, frames[-1] - frames[0] + 1, left=frames[0],
                   height=0.7, color="#2b6cb0", alpha=0.75)
        ax[1].text(frames[0], k, " " + IDX2CHAR.get(target[k], ""),
                   va="center", ha="left", fontsize=9, color="black")
    ax[1].set_yticks(range(L))
    ax[1].set_yticklabels([IDX2CHAR.get(c, "") for c in target], fontsize=8)
    ax[1].set_xlabel("Zaman karesi")
    ax[1].set_title("Hizalanmis karakterler (her cubuk = o harfin seslendigi kareler)",
                    fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=160, facecolor="white")
    plt.close(fig)
    print("ref :", ref)
    print("cikti:", hyp)
    print("grafik:", args.out)


if __name__ == "__main__":
    main()
