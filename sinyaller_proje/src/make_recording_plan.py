# -*- coding: utf-8 -*-
"""sentence_list.txt (+ ek) -> kayit_plani.csv  (en yuksek puan plani)

spk01 (K): 40 temel + 10 gurultu + 10 uzak + 10 yavas + 10 hizli = 80
spk02 (K): 40 temel + 10 gurultu = 50
spk03 (E): 40 temel + 10 gurultu + 20 FARKLI cumle (gorulmemis) = 70
Toplam 200 klip.
"""
import os
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")


def read_list(path):
    sents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            code, text = line.split("\t", 1)
            sents.append((code, text))
    return sents


sents = read_list(os.path.join(DATA, "sentence_list.txt"))
ek = read_list(os.path.join(DATA, "sentence_list_ek.txt"))

plan = []
def add(code, text, spk, cinsiyet, kosul, hiz, mik):
    dosya = f"{spk}_{kosul}_{mik}_{hiz}_{code}.wav"
    plan.append([dosya, text, spk, cinsiyet, kosul, hiz, mik])

# spk01 (KADIN) - tam set
for code, text in sents:
    add(code, text, "spk01", "K", "clean", "normal", "near")
for code, text in sents[:10]:
    add(code, text, "spk01", "K", "noise", "normal", "near")
for code, text in sents[10:20]:
    add(code, text, "spk01", "K", "clean", "normal", "far")
for code, text in sents[20:30]:
    add(code, text, "spk01", "K", "clean", "slow", "near")
for code, text in sents[30:40]:
    add(code, text, "spk01", "K", "clean", "fast", "near")

# spk02 (KADIN) - temel + gurultu
for code, text in sents:
    add(code, text, "spk02", "E", "clean", "normal", "near")
for code, text in sents[:10]:
    add(code, text, "spk02", "E", "noise", "normal", "near")

# spk03 (ERKEK, test) - temel + gurultu + FARKLI cumleler (gorulmemis icerik)
for code, text in sents:
    add(code, text, "spk03", "K", "clean", "normal", "near")
for code, text in sents[:10]:
    add(code, text, "spk03", "K", "noise", "normal", "near")
for code, text in ek:
    add(code, text, "spk03", "K", "unseen", "normal", "near")

out = os.path.join(DATA, "kayit_plani.csv")
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["dosya", "metin", "konusmaci", "cinsiyet", "kosul", "hiz", "mikrofon"])
    w.writerows(plan)

print("Temel cumle:", len(sents), "| ek (farkli) cumle:", len(ek))
print("Planlanan klip:", len(plan))
for spk in ("spk01", "spk02", "spk03"):
    print(" ", spk, sum(1 for r in plan if r[2] == spk))
print("Yazildi:", out)
