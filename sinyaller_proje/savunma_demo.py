# -*- coding: utf-8 -*-
"""Savunma icin hazir, tek komutla calisan canli demo araci.

Ozellikler:
  1. Elle yazilan DSP (STFT -> guc -> Mel -> log) vs torchaudio dogrulamasi
  2. Rapordaki 2-model toplulugu (best_final.pt + cv_ft/best.pt) + onbellekli
     24k cumlelik order-6 Turkce karakter dil modeli ile uctan uca cozumleme
  3. Tek-model greedy ile Topluluk+Beam+LM ciktilarinin karsilastirmali gosterimi
  4. Dalga formu + log-Mel spektrogram grafigi kaydi (results/savunma_cikti.png)

Kullanim:
  python savunma_demo.py                      # etkileşimli savunma menüsü
  python savunma_demo.py --auto               # otomatik tam gosterim
  python savunma_demo.py --file kayit.wav     # tek ses dosyasi coz
"""
import os
import sys
import time
import math
import pickle
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config
import dsp
import features as F
from dataset import IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, beam_search, CharLM, cer, wer

CK1 = os.path.join(ROOT, "results", "checkpoints", "best_final.pt")
CK2 = os.path.join(ROOT, "results", "cv_ft", "best.pt")
MANIFEST = os.path.join(ROOT, "data", "processed", "manifest_all.csv")
LM_CACHE = os.path.join(ROOT, "results", "cache", "charlm_order6_24k.pkl")
DEFAULT_PLOT = os.path.join(ROOT, "results", "savunma_cikti.png")

DEMO_TEST_WAV = os.path.join(ROOT, "data", "raw", "spk03", "spk03_clean_near_normal_S01.wav")
DEMO_TEST_WAV2 = os.path.join(ROOT, "data", "raw", "spk03", "spk03_clean_near_normal_S02.wav")
DEMO_UNSEEN_WAV = os.path.join(ROOT, "data", "raw", "spk03", "spk03_unseen_near_normal_S47.wav")


def _configure_stdio():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def load_model(path, device):
    """Tek CNN-BiLSTM-CTC checkpoint'ini yukler."""
    ck = torch.load(path, map_location=device, weights_only=False)
    p = ck["params"]
    model = CNN_BiLSTM_CTC(
        n_mels=p["n_mels"],
        vocab_size=ck.get("vocab_size", VOCAB_SIZE),
        channels=p["channels"],
        hidden=p["hidden"],
        num_layers=p["num_layers"],
        dropout=p["dropout"],
        freq_out=p.get("freq_out", 4),
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, p


def load_ensemble(device):
    """Rapordaki iki checkpoint'i yukler."""
    m1, p = load_model(CK1, device)
    m2, _ = load_model(CK2, device)
    return m1, m2, p


def load_or_build_lm(manifest_path=MANIFEST, cache_path=LM_CACHE, order=6):
    """24k cumlelik order-6 Turkce karakter LM'sini onbellekten yukler veya kurar."""
    t0 = time.perf_counter()
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            lm = pickle.load(f)
        return lm, time.perf_counter() - t0, True

    df = pd.read_csv(manifest_path, encoding="utf-8-sig")
    tr = df[df["split"] == "train"]
    texts = [normalize_text(t) for t in tr["metin"] if normalize_text(str(t))]
    lm = CharLM(texts, IDX2CHAR, order=order, vocab_size=len(IDX2CHAR) - 1)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(lm, f, protocol=pickle.HIGHEST_PROTOCOL)
    return lm, time.perf_counter() - t0, False


def infer_wav(path, m1, m2, p, device, lm, snr_db=None,
              beam_width=20, alpha=0.5, beta=1.5):
    """WAV dosyasini on isler, log-Mel cikarir ve tek/topluluk cikti uretir."""
    t0 = time.perf_counter()
    y, sr = F.load_wav(path, p["sr"])
    y = F.normalize_peak(F.trim_silence(y, sr))
    if snr_db is not None:
        y = F.add_noise(y, snr_db, seed=42)

    mel = F.log_mel(
        y, sr,
        n_fft=p["n_fft"],
        win_length=p["win_length"],
        hop_length=p["hop_length"],
        n_mels=p["n_mels"],
        f_min=p["f_min"],
        f_max=p["f_max"],
    )
    x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(device)
    lens = torch.tensor([x.size(3)], dtype=torch.long)

    with torch.no_grad():
        lp1 = m1(x, lens).log_softmax(dim=2)
        lp2 = m2(x, lens).log_softmax(dim=2)
        lp = torch.logaddexp(lp1, lp2) - math.log(2.0)

    greedy_txt = greedy_decode(lp1[:, 0, :], IDX2CHAR)
    ens_txt = beam_search(
        lp[:, 0, :], IDX2CHAR,
        beam_width=beam_width, lm=lm, alpha=alpha, beta=beta,
    )
    return {
        "y": y,
        "sr": sr,
        "mel": mel,
        "greedy": greedy_txt,
        "ensemble_lm": ens_txt,
        "elapsed": time.perf_counter() - t0,
    }


def save_analysis_plot(y, sr, mel, title, hyp, out_path=DEFAULT_PLOT):
    """Dalga formu + log-Mel spektrogram + tahmin edilen metni PNG kaydeder."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.8))
    t = np.arange(len(y)) / sr
    ax[0].plot(t, y, lw=0.6, color="#1f4e79")
    ax[0].set_title(f"{title} — Dalga formu (sure: {len(y)/sr:.2f} s)", fontsize=10)
    ax[0].set_xlabel("Zaman (s)")
    ax[0].set_ylabel("Genlik")
    ax[0].grid(alpha=0.25)

    ax[1].imshow(mel, origin="lower", aspect="auto", cmap="magma",
                 extent=[0, len(y) / sr, 0, mel.shape[0]])
    ax[1].set_title(f"Log-Mel (n_mels={mel.shape[0]}, T={mel.shape[1]}) | Tahmin: \"{hyp}\"",
                    fontsize=10)
    ax[1].set_xlabel("Zaman (s)")
    ax[1].set_ylabel("Mel kanali")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def run_dsp_check(wav_path=DEMO_TEST_WAV):
    """Elle yazilan STFT->Mel->log donusumunu torchaudio ile dogrular."""
    y, sr = F.load_wav(wav_path, config.FEATURES["sr"])
    y = F.normalize_peak(F.trim_silence(y, sr))
    L_manual = dsp.log_mel_dsp(y, sr, normalize=False)
    L_torch = F.log_mel(y, sr, normalize=False)
    T = min(L_manual.shape[1], L_torch.shape[1])
    a = L_manual[:, :T].ravel()
    b = L_torch[:, :T].ravel()
    corr = float(np.corrcoef(a, b)[0, 1])
    mae = float(np.mean(np.abs(a - b)))
    print("[DSP Dogrulama] Dosya:", os.path.basename(wav_path))
    print(f"  Elle (dsp.py) sekil : {L_manual.shape} | torchaudio sekil: {L_torch.shape}")
    print(f"  Korelasyon          : {corr:.6f}")
    print(f"  Ortalama mutlak fark: {mae:.6f} dB")
    return corr, mae


def lookup_ref(wav_path, df):
    """Manifestten dosya adina gore referans metni ve split bilgisini bulur."""
    base = os.path.basename(wav_path)
    m = df[df["dosya"].apply(lambda p: os.path.basename(str(p)) == base)]
    if m.empty:
        return None, None
    row = m.iloc[0]
    return normalize_text(str(row["metin"])), str(row.get("split", ""))


def print_result(path, res, ref=None, snr_db=None):
    """Cozumleme sonucunu ve varsa CER/WER metriklerini yazdirir."""
    tag = f" [SNR={snr_db:g} dB]" if snr_db is not None else ""
    print(f"\n--- {os.path.basename(path)}{tag} ({res['elapsed']:.2f} s) ---")
    if ref:
        print(f"  Referans           : {ref}")
        print(f"  Tek Model (Greedy) : {res['greedy']}  "
              f"[CER={cer(ref, res['greedy']):.3f}, WER={wer(ref, res['greedy']):.3f}]")
        print(f"  Topluluk + Beam+LM : {res['ensemble_lm']}  "
              f"[CER={cer(ref, res['ensemble_lm']):.3f}, WER={wer(ref, res['ensemble_lm']):.3f}]")
    else:
        print(f"  Tek Model (Greedy) : {res['greedy']}")
        print(f"  Topluluk + Beam+LM : {res['ensemble_lm']}")


def run_auto(m1, m2, p, device, lm, df):
    """Savunmada tek komutla gosterilebilecek otomatik akis."""
    print("\n================ 1. ELLE DSP DOGRULAMASI ================")
    run_dsp_check(DEMO_TEST_WAV)

    print("\n================ 2. TEST SETI (spk03 - KONUSMACI BAGIMSIZ) ================")
    for idx, wav in enumerate((DEMO_TEST_WAV, DEMO_TEST_WAV2)):
        ref, _ = lookup_ref(wav, df)
        res = infer_wav(wav, m1, m2, p, device, lm)
        print_result(wav, res, ref)
        if idx == 0:
            saved = save_analysis_plot(
                res["y"], res["sr"], res["mel"],
                os.path.basename(wav), res["ensemble_lm"], DEFAULT_PLOT
            )
            print(f"  Grafik kaydedildi  : {saved}")

    print("\n================ 3. GORULMEMIS CUMLE (test_unseen) ================")
    ref, _ = lookup_ref(DEMO_UNSEEN_WAV, df)
    res = infer_wav(DEMO_UNSEEN_WAV, m1, m2, p, device, lm)
    print_result(DEMO_UNSEEN_WAV, res, ref)


def print_report_summary():
    """Rapordaki Tablo 4 ve Tablo 5 ozet metriklerini ekrana basar."""
    print("\n--- Rapor Ozet Sonuclari (Topluluk + Order-6 LM vs Whisper) ---")
    print("  test (spk03, 40 klip)        : CER 0.088 | WER 0.372 | Birebir %22 (Whisper: 0.005/0.012 %98)")
    print("  test_unseen (20 klip)        : CER 0.121 | WER 0.511 | Birebir %0  (Whisper: 0.000/0.000 %100)")
    print("  test_cond (50 klip)          : CER 0.214 | WER 0.602 | Birebir %6  (Whisper: 0.008/0.030 %86)")
    print("  SNR dayanikliligi (greedy)   : 20 dB CER 0.353 | 10 dB CER 0.637 | 5 dB CER 0.775")


def pick_from_split(df, split_name):
    sub = df[df["split"] == split_name].reset_index(drop=True)
    for i, row in sub.head(15).iterrows():
        print(f"  [{i:2d}] {os.path.basename(row['dosya'])} | {row['kosul']} | {row['metin']}")
    sel = input(f"Secim (0-{min(14, len(sub)-1)}, bos=0): ").strip()
    idx = int(sel) if sel.isdigit() else 0
    idx = max(0, min(idx, len(sub) - 1))
    row = sub.iloc[idx]
    return row["dosya"], normalize_text(str(row["metin"]))


def interactive_menu(m1, m2, p, device, lm, df):
    """Savunma icin etkilesimli terminal menusu."""
    while True:
        print("\n=== SINYALLER VE SISTEMLER - SAVUNMA DEMO MENUSU ===")
        print("  [1] Hizli Tam Demo (DSP dogrulama + test + test_unseen)")
        print("  [2] Test setinden (spk03) kayit sec ve coz")
        print("  [3] Gorulmemis cumle (test_unseen) veya kosul (test_cond) sec")
        print("  [4] Ozel .wav dosya yolu gir")
        print("  [5] Canli SNR gurultu testi (temiz vs 20/10/5 dB)")
        print("  [6] Rapor ozet sonuclarini (Tablo 4 & 5) goster")
        print("  [0] Cikis")
        ch = input("Seciminiz: ").strip()

        if ch == "0":
            break
        elif ch == "1":
            run_auto(m1, m2, p, device, lm, df)
        elif ch == "2":
            wav, ref = pick_from_split(df, "test")
            res = infer_wav(wav, m1, m2, p, device, lm)
            print_result(wav, res, ref)
            save_analysis_plot(res["y"], res["sr"], res["mel"],
                               os.path.basename(wav), res["ensemble_lm"], DEFAULT_PLOT)
            print(f"  Grafik kaydedildi  : {DEFAULT_PLOT}")
        elif ch == "3":
            sp = input("Split sec (1=test_unseen, 2=test_cond): ").strip()
            split_name = "test_cond" if sp == "2" else "test_unseen"
            wav, ref = pick_from_split(df, split_name)
            res = infer_wav(wav, m1, m2, p, device, lm)
            print_result(wav, res, ref)
            save_analysis_plot(res["y"], res["sr"], res["mel"],
                               os.path.basename(wav), res["ensemble_lm"], DEFAULT_PLOT)
            print(f"  Grafik kaydedildi  : {DEFAULT_PLOT}")
        elif ch == "4":
            wav = input("WAV dosya yolu: ").strip().strip('"')
            if not os.path.exists(wav):
                print("Dosya bulunamadi:", wav)
                continue
            ref_in = input("Referans metin (opsiyonel, bos gecilebilir): ").strip()
            ref = normalize_text(ref_in) if ref_in else lookup_ref(wav, df)[0]
            res = infer_wav(wav, m1, m2, p, device, lm)
            print_result(wav, res, ref)
            save_analysis_plot(res["y"], res["sr"], res["mel"],
                               os.path.basename(wav), res["ensemble_lm"], DEFAULT_PLOT)
            print(f"  Grafik kaydedildi  : {DEFAULT_PLOT}")
        elif ch == "5":
            ref, _ = lookup_ref(DEMO_TEST_WAV, df)
            for snr in (None, 20.0, 10.0, 5.0):
                res = infer_wav(DEMO_TEST_WAV, m1, m2, p, device, lm, snr_db=snr)
                print_result(DEMO_TEST_WAV, res, ref, snr_db=snr)
        elif ch == "6":
            print_report_summary()
        else:
            print("Gecersiz secim.")


def main():
    _configure_stdio()
    ap = argparse.ArgumentParser(description="Log-Mel + CNN-BiLSTM-CTC Savunma Demosu")
    ap.add_argument("--auto", action="store_true", help="Otomatik tam demo calistir")
    ap.add_argument("--file", default="", help="Tek bir WAV dosyasi coz")
    ap.add_argument("--ref", default="", help="--file icin opsiyonel referans metin")
    ap.add_argument("--snr", type=float, default=None, help="Opsiyonel ek beyaz gurultu SNR (dB)")
    ap.add_argument("--out", default=DEFAULT_PLOT, help="Kaydedilecek grafik yolu")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device} | Modeller yukleniyor...")
    t0 = time.perf_counter()
    m1, m2, p = load_ensemble(device)
    lm, lm_dt, from_cache = load_or_build_lm()
    df = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    print(f"Hazir ({time.perf_counter() - t0:.2f} s) | "
          f"LM {'onbellekten' if from_cache else 'olusturularak'} yuklendi ({lm_dt:.2f} s).")

    if args.file:
        if not os.path.exists(args.file):
            raise FileNotFoundError(f"Dosya bulunamadi: {args.file}")
        ref = normalize_text(args.ref) if args.ref else lookup_ref(args.file, df)[0]
        res = infer_wav(args.file, m1, m2, p, device, lm, snr_db=args.snr)
        print_result(args.file, res, ref, snr_db=args.snr)
        saved = save_analysis_plot(res["y"], res["sr"], res["mel"],
                                   os.path.basename(args.file), res["ensemble_lm"], args.out)
        print(f"  Grafik kaydedildi  : {saved}")
    elif args.auto:
        run_auto(m1, m2, p, device, lm, df)
    else:
        interactive_menu(m1, m2, p, device, lm, df)


if __name__ == "__main__":
    main()
