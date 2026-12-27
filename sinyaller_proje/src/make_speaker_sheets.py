# -*- coding: utf-8 -*-
"""Konusmaci basina kayit listesi (kosullara gore gruplu) uretir."""
import os
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
PLAN = os.path.join(DATA, "kayit_plani.csv")
OUTDIR = os.path.join(DATA, "lists")
os.makedirs(OUTDIR, exist_ok=True)

LABELS = {
    ("clean", "normal", "near"): "TEMEL - sessiz oda, yakin mikrofon, normal hiz",
    ("noise", "normal", "near"): "GURULTU - fan/TV/pencere acik, normal hiz",
    ("clean", "normal", "far"): "UZAK MIKROFON (~1 m)",
    ("clean", "slow", "near"): "YAVAS konusma",
    ("clean", "fast", "near"): "HIZLI konusma",
    ("unseen", "normal", "near"): "GORULMEMIS CUMLELER - sadece test (kimse okumadi)",
}
ORDER = list(LABELS)

rows = list(csv.DictReader(open(PLAN, encoding="utf-8-sig")))
for spk in ["spk01", "spk02", "spk03"]:
    sub = [r for r in rows if r["konusmaci"] == spk]
    groups = {}
    for r in sub:
        groups.setdefault((r["kosul"], r["hiz"], r["mikrofon"]), []).append(r)
    out = ["# %s kayit listesi (%d klip)" % (spk, len(sub)), ""]
    for k in ORDER:
        if k not in groups:
            continue
        out.append("=== %s  (%d klip) ===" % (LABELS[k], len(groups[k])))
        for r in groups[k]:
            out.append("%s | %s" % (r["dosya"], r["metin"]))
        out.append("")
    path = os.path.join(OUTDIR, "%s_kayit_listesi.txt" % spk)
    open(path, "w", encoding="utf-8").write("\n".join(out))
    print(spk, len(sub), "klip ->", path)
