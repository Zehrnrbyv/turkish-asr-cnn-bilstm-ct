# -*- coding: utf-8 -*-
"""Hazir model (Whisper) baseline'i: test setlerinde CER/WER.

Ana yontem CNN-BiLSTM-CTC'dir; bu betik YALNIZCA karsilastirma icindir.

Ornek:
    python baseline_asr.py --splits test,test_unseen,test_cond --out ../results/baseline_whisper.csv
"""
import os
import argparse

import numpy as np
import pandas as pd
import torch
import soundfile as sf
from transformers import WhisperProcessor, WhisperForConditionalGeneration

import features as F
from dataset import normalize_text
from decode import cer, wer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--splits", default="test,test_unseen,test_cond")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baseline_whisper.csv"))
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("model yukleniyor:", args.model, "| device:", device)
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype).to(device)
    model.eval()

    df = pd.read_csv(args.manifest, encoding="utf-8-sig")
    df = df[df["split"].isin(args.splits.split(","))].reset_index(drop=True)
    if args.max_samples > 0:
        df = df.head(args.max_samples)
    print("kayit:", len(df))

    rows = []
    for i, r in df.iterrows():
        path = r["dosya"]
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        y, sr = F.load_wav(path, 16000)
        y = F.normalize_peak(F.trim_silence(y, sr))
        feats = processor(y, sampling_rate=16000,
                          return_tensors="pt").input_features.to(device, dtype=dtype)
        with torch.inference_mode():
            try:
                ids = model.generate(feats, language="tr", task="transcribe",
                                     max_new_tokens=225)
            except TypeError:
                fids = processor.get_decoder_prompt_ids(language="tr", task="transcribe")
                ids = model.generate(feats, forced_decoder_ids=fids, max_new_tokens=225)
        hyp = processor.batch_decode(ids, skip_special_tokens=True)[0]
        ref = r["metin"]
        nr, nh = normalize_text(ref), normalize_text(hyp)
        rows.append({
            "dosya": os.path.basename(path), "split": r["split"],
            "kosul": r.get("kosul", ""), "ref": nr, "hyp": nh,
            "cer": cer(nr, nh), "wer": wer(nr, nh),
        })
        if (i + 1) % 10 == 0:
            print("  %d/%d" % (i + 1, len(df)))

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("\nBASELINE (%s)" % args.model)
    for sp in args.splits.split(","):
        d = out[out["split"] == sp]
        if len(d) == 0:
            continue
        print("  %-12s n=%3d | CER %.3f | WER %.3f | birebir %.0f%% | CER<=0.20 %.0f%%" % (
            sp, len(d), d["cer"].mean(), d["wer"].mean(),
            (d["cer"] == 0).mean() * 100, (d["cer"] <= 0.2).mean() * 100))
    print("Tahminler:", args.out)


if __name__ == "__main__":
    main()
