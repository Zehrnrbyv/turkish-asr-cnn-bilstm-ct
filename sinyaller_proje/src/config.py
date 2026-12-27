# -*- coding: utf-8 -*-
"""Varsayilan (hiper)parametreler ve yollar (proje kokune gore mutlak)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ozellik (rapor parametreleri)
FEATURES = dict(
    sr=16000,
    n_fft=512,
    win_length=400,      # 25 ms
    hop_length=160,      # 10 ms
    n_mels=64,
    f_min=20,
    f_max=8000,
)

# Model
MODEL = dict(
    channels=(32, 64, 128),
    hidden=256,
    num_layers=2,
    dropout=0.2,
    freq_out=4,
)

# Egitim
TRAIN = dict(
    batch_size=16,
    lr=1e-3,
    epochs=60,
    patience=10,
    grad_clip=5.0,
    seed=42,
)

# Yollar (proje kokune gore mutlak)
# Yollar (proje kokune gore mutlak)
PATHS = dict(
    plan=os.path.join(ROOT, "data", "kayit_plani.csv"),
    manifest=os.path.join(ROOT, "data", "processed", "manifest.csv"),
    common_voice_csv=os.path.join(ROOT, "data", "processed", "cv_transcripts.csv"),
    own_dir=os.path.join(ROOT, "data", "raw"),
    out_dir=os.path.join(ROOT, "results", "checkpoints"),
    cache=os.path.join(ROOT, "results", "cache"),
)
