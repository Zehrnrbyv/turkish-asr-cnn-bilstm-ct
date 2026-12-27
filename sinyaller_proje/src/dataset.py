# -*- coding: utf-8 -*-
"""Turkce metin normalizasyonu, karakter sozlugu, veri seti ve CTC collate."""
import os
import csv
import random
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_DATA_ROOT = os.path.join(ROOT, "data", "raw")

# --- Turkce alfabe (29 harf) ---
CHAR_LIST = list("abcçdefgğhıijklmnoöprsştuüvyz") + [" "]
BLANK = "<blank>"
IDX2CHAR = {0: BLANK}
CHAR2IDX = {BLANK: 0}
for i, ch in enumerate(CHAR_LIST, start=1):
    IDX2CHAR[i] = ch
    CHAR2IDX[ch] = i
VOCAB_SIZE = len(IDX2CHAR)          # 31


def tr_lower(text):
    """Turkce'ye duyarli kucuk harfe cevirme (I->ı, İ->i)."""
    out = []
    for ch in text:
        if ch == "I":
            out.append("ı")
        elif ch == "İ":
            out.append("i")
        else:
            out.append(ch.lower())
    return "".join(out)


def normalize_text(text):
    """Kucuk harf + sadece izinli karakterler + tek bosluk."""
    text = tr_lower(text)
    cleaned = [ch if ch in CHAR2IDX else " " for ch in text]
    return " ".join("".join(cleaned).split())


def encode_text(text):
    return [CHAR2IDX[c] for c in normalize_text(text)]


def spec_augment(mel, n_freq_mask=2, freq_mask=8, n_time_mask=2, time_mask=20):
    """SpecAugment: log-Mel uzerinde frekans/zaman maskeleme (egitimde)."""
    mel = mel.copy()
    n_f, n_t = mel.shape
    for _ in range(n_freq_mask):
        f = random.randint(0, freq_mask)
        if f and n_f > f:
            f0 = random.randint(0, n_f - f)
            mel[f0:f0 + f, :] = 0.0
    for _ in range(n_time_mask):
        t = random.randint(0, time_mask)
        if t and n_t > t:
            t0 = random.randint(0, n_t - t)
            mel[:, t0:t0 + t] = 0.0
    return mel


def _resolve(path, data_root):
    cands = [path,
             os.path.join(data_root, os.path.basename(str(path))),
             os.path.join(ROOT, str(path))]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


class ASRDataset(Dataset):
    """satirlar/csv -> (log-Mel tensor, hedef indeksler, metin).

    rows verilirse (dict listesi) kullanilir; aksi halde csv_path okunur.
    rows'daki her kayit 'dosya' ve 'metin' alanlarini icermelidir.
    """

    def __init__(self, csv_path=None, rows=None, data_root=DEFAULT_DATA_ROOT,
                 n_mels=64, sr=F.SR, n_fft=512, win_length=400, hop_length=160,
                 f_min=20, f_max=8000, augment=False, cache_dir=None,
                 noise_snr=None):
        self.augment = augment
        self.noise_snr = noise_snr
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self.n_mels = n_mels
        self.sr = sr
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max

        self.records = []
        if rows is None:
            rows = []
            if csv_path:
                with open(csv_path, encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
        for row in rows:
            p = _resolve(row["dosya"], data_root)
            if p is None:
                continue
            text = row.get("metin", "")
            if not normalize_text(text):
                continue
            rec = dict(row)
            rec["path"] = p
            rec["text"] = text
            self.records.append(rec)

        if not self.records:
            raise RuntimeError(
                "Veri bulunamadi. CSV/rows bos veya dosyalar yok.\n"
                f"data_root: {data_root}")

    def __len__(self):
        return len(self.records)

    def _cache_path(self, src):
        key = "%s|%d|%d|%d|%d|%d|%d|%d" % (
            os.path.abspath(src), self.sr, self.n_fft, self.win_length,
            self.hop_length, self.n_mels, self.f_min, self.f_max)
        h = hashlib.md5(key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, h + ".npy")

    def __getitem__(self, i):
        rec = self.records[i]
        mel = None
        cp = None
        use_cache = bool(self.cache_dir) and self.noise_snr is None
        if use_cache:
            cp = self._cache_path(rec["path"])
            if os.path.exists(cp):
                mel = np.load(cp)
        if mel is None:
            y, sr = F.load_wav(rec["path"], self.sr)
            y = F.normalize_peak(F.trim_silence(y, sr))
            if self.noise_snr is not None:
                y = F.add_noise(y, self.noise_snr, seed=i)
            mel = F.log_mel(y, sr, n_fft=self.n_fft, win_length=self.win_length,
                            hop_length=self.hop_length, n_mels=self.n_mels,
                            f_min=self.f_min, f_max=self.f_max)  # (n_mels, T)
            if use_cache:
                np.save(cp, mel)
        if self.augment:
            mel = spec_augment(mel)
        x = torch.from_numpy(mel).unsqueeze(0)                     # (1, n_mels, T)
        tgt = torch.tensor(encode_text(rec["text"]), dtype=torch.long)
        return x, tgt, rec["text"]


def ctc_collate(batch):
    xs, tgts, texts = zip(*batch)
    lens = torch.tensor([x.shape[2] for x in xs], dtype=torch.long)
    n_mels = xs[0].shape[1]
    maxT = int(lens.max())
    padded = torch.zeros(len(xs), 1, n_mels, maxT)
    for i, x in enumerate(xs):
        padded[i, 0, :, :x.shape[2]] = x
    tgt_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long)
    targets_cat = torch.cat(tgts)
    return padded, lens, targets_cat, tgt_lens, texts


if __name__ == "__main__":
    print("VOCAB_SIZE:", VOCAB_SIZE)
    print("Karakterler:", "".join(CHAR_LIST))
    print("normalize('  İSTANBUL, Güzel!  ') ->",
          repr(normalize_text("  İSTANBUL, Güzel!  ")))
    print("encode('abc') ->", encode_text("abc"))
