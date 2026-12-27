# -*- coding: utf-8 -*-
"""CTC cozumleme: greedy + prefix beam search + Turkce karakter n-gram LM.
Ayrica CER/WER (harici kutuphane gerektirmez)."""
import math
from collections import defaultdict, Counter

import numpy as np


def _to_numpy(log_probs):
    if hasattr(log_probs, "detach"):
        log_probs = log_probs.detach().cpu().numpy()
    return np.asarray(log_probs, dtype=np.float64)


# ---------------------------------------------------------------- greedy
def greedy_decode(log_probs, idx2char, blank=0):
    lp = _to_numpy(log_probs)
    ids = lp.argmax(axis=-1).tolist()
    out, prev = [], None
    for k in ids:
        if k != blank and k != prev:
            out.append(idx2char.get(k, ""))
        prev = k
    return "".join(out)


# ---------------------------------------------------------------- char LM
class CharLM:
    """Basit Turkce karakter n-gram dil modeli (add-k duzlestirme)."""

    def __init__(self, texts, idx2char, order=3, k=0.5, vocab_size=30):
        self.order = order
        self.k = k
        self.V = vocab_size
        self.idx2char = idx2char
        self.counts = defaultdict(Counter)
        self.totals = Counter()
        for text in texts:
            seq = list(text)
            for i, ch in enumerate(seq):
                for n in range(1, order + 1):
                    ctx = tuple(seq[max(0, i - n + 1):i])
                    self.counts[ctx][ch] += 1
                    self.totals[ctx] += 1

    def _logp(self, ch, ctx):
        c = self.counts.get(ctx)
        tot = self.totals.get(ctx, 0)
        num = (c.get(ch, 0) if c else 0) + self.k
        return math.log(num / (tot + self.k * self.V))

    def score(self, seq_idx):
        chars = [self.idx2char.get(c, "") for c in seq_idx]
        s = 0.0
        for i, ch in enumerate(chars):
            ctx = tuple(chars[max(0, i - self.order + 1):i]) if self.order > 1 else ()
            s += self._logp(ch, ctx)
        return s


# ---------------------------------------------------------------- beam search
def beam_search(log_probs, idx2char, blank=0, beam_width=10,
                lm=None, alpha=0.0, beta=0.0):
    lp = _to_numpy(log_probs)
    T, V = lp.shape
    NEG = -1e30
    beams = {(): (0.0, NEG)}          # prefix -> (log_pb, log_pnb)

    for t in range(T):
        row = lp[t]
        nxt = {}
        for pref, (pb, pnb) in beams.items():
            tot = np.logaddexp(pb, pnb)
            # blank
            a = nxt.get(pref, (NEG, NEG))
            nxt[pref] = (np.logaddexp(a[0], tot + row[blank]), a[1])
            for c in range(V):
                if c == blank:
                    continue
                lc = row[c]
                if lc <= -30:
                    continue
                if pref and c == pref[-1]:
                    a = nxt.get(pref, (NEG, NEG))
                    nxt[pref] = (a[0], np.logaddexp(a[1], pnb + lc))
                    new = pref + (c,)
                    b = nxt.get(new, (NEG, NEG))
                    nxt[new] = (b[0], np.logaddexp(b[1], pb + lc))
                else:
                    new = pref + (c,)
                    b = nxt.get(new, (NEG, NEG))
                    nxt[new] = (b[0], np.logaddexp(b[1], tot + lc))

        scored = []
        for pref, (pb, pnb) in nxt.items():
            ac = np.logaddexp(pb, pnb)
            sc = ac
            if lm is not None:
                sc = ac + alpha * lm.score(pref) + beta * len(pref)
            scored.append((sc, pref, pb, pnb))
        scored.sort(key=lambda x: x[0], reverse=True)
        beams = {p: (pb, pnb) for sc, p, pb, pnb in scored[:beam_width]}

    best, best_sc = (), None
    for pref, (pb, pnb) in beams.items():
        ac = np.logaddexp(pb, pnb)
        sc = ac + (alpha * lm.score(pref) + beta * len(pref) if lm else 0.0)
        if best_sc is None or sc > best_sc:
            best_sc, best = sc, pref
    return "".join(idx2char.get(c, "") for c in best)


# ---------------------------------------------------------------- metrikler
def edit_distance(ref, hyp):
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def cer(ref, hyp):
    return edit_distance(list(ref), list(hyp)) / max(1, len(ref))


def wer(ref, hyp):
    return edit_distance(ref.split(), hyp.split()) / max(1, len(ref.split()))


if __name__ == "__main__":
    print("cer('merhaba','meraba') =", round(cer("merhaba", "meraba"), 3))
    print("wer('iyi geceler','iyi geceler') =", wer("iyi geceler", "iyi geceler"))
