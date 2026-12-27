# -*- coding: utf-8 -*-
"""5 ornekli ASIRI OGRENME testi (altin kural).

Amac: dataset+model+CTC hattinin dogru kuruldugunu kanitlamak.
Rastgele log-Mel girdileri sabit tutulur; model 5 hedef cumleyi ezberlemeli
(kayip ~0'a inmeli, decode birebir cikmali). Inmiyorsa hata uzunluk/blank/sözlüktedir.
"""
import torch
import torch.nn as nn

from dataset import CHAR2IDX, IDX2CHAR, VOCAB_SIZE
from model import CNN_BiLSTM_CTC
from decode import greedy_decode, cer

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEXTS = ["merhaba", "gunaydin", "tesekkurler", "iyi geceler", "nasilsin"]


def encode(text):
    return [CHAR2IDX[c] for c in text if c in CHAR2IDX]


# --- sabit sentetik girdiler (farkli uzunlukta) ---
N, n_mels = len(TEXTS), 64
mels, targets = [], []
for _ in TEXTS:
    T = int(torch.randint(90, 140, (1,)).item())
    mels.append(torch.randn(1, n_mels, T))
    targets.append("")  # placeholder

targets = [torch.tensor(encode(t), dtype=torch.long) for t in TEXTS]
lens = torch.tensor([m.shape[2] for m in mels], dtype=torch.long)
maxT = int(lens.max())
padded = torch.zeros(N, 1, n_mels, maxT)
for i, m in enumerate(mels):
    padded[i, 0, :, :m.shape[2]] = m
padded = padded.to(device)
lens = lens.to(device)
tgt_lens = torch.tensor([len(t) for t in targets], dtype=torch.long).to(device)
tgt = torch.cat(targets).to(device)

model = CNN_BiLSTM_CTC(n_mels=n_mels, vocab_size=VOCAB_SIZE).to(device)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
ctc = nn.CTCLoss(blank=0, zero_infinity=True)

STEPS = 500
for step in range(STEPS + 1):
    model.train()
    opt.zero_grad()
    logits = model(padded, lens)           # (T, N, V)
    logp = logits.log_softmax(dim=2)
    loss = ctc(logp, tgt, lens, tgt_lens)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    if step % 100 == 0:
        print(f"adim {step:4d} | kayip {loss.item():.4f}")

# --- degerlendirme ---
model.eval()
with torch.no_grad():
    logp = model(padded, lens).log_softmax(dim=2)
print("\n--- decode sonuclari ---")
cers = []
for i, ref in enumerate(TEXTS):
    hyp = greedy_decode(logp[:int(lens[i]), i, :], IDX2CHAR)
    c = cer(ref, hyp)
    cers.append(c)
    print(f"  ref='{ref}'  hyp='{hyp}'  CER={c:.2f}")
print("\nortalama CER:", round(sum(cers) / len(cers), 3))
print("Kabul: kayip belirgin dustuyse ve CER ~0'a yaklastiysa hat dogru.")
