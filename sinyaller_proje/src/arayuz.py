# -*- coding: utf-8 -*-
"""Koyu temali masaustu arayuzu: ses sec / kaydet -> metne cevir.

Nihai sistemi kullanir: iki CNN-BiLSTM-CTC checkpoint'inin toplulugu (ensemble),
beam search (genislik 20) + 24.241 cumlelik karakter n-gram dil modeli (order-6,
alpha=0.5, beta=1.5).

Calistirma:
    python arayuz.py
veya proje kokundeki arayuz.bat dosyasina cift tiklayin.
"""
import os
import math
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import torch
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None
try:
    import soundfile as sf
except Exception:  # pragma: no cover
    sf = None

import features as F
from dataset import IDX2CHAR, VOCAB_SIZE, normalize_text
from model import CNN_BiLSTM_CTC
from decode import beam_search, CharLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK1 = os.path.join(ROOT, "results", "checkpoints", "best_final.pt")
CK2 = os.path.join(ROOT, "results", "cv_ft", "best.pt")
MANIFEST = os.path.join(ROOT, "data", "processed", "manifest_all.csv")
SAMPLE = os.path.join(ROOT, "data", "raw", "spk03", "spk03_clean_near_normal_S01.wav")
TMP_REC = os.path.join(ROOT, "results", "kayit_demo.wav")

BEAM_WIDTH = 20
LM_ORDER = 6
ALPHA = 0.5
BETA = 1.5
SR = 16000

INFO_NOTE = (
    "Bilgi notu — yapılan işlem adımları:  "
    "(1) x(t) 16 kHz'de örneklenir: x[n] = x(nTs), Ts = 62,5 µs (Nyquist: 16 kHz > 2·8 kHz).  "
    "(2) 25 ms pencere, 10 ms hop ile çerçevelenir: xm[n] = x[n]·w[n − mH]; zamanda pencereleme "
    "frekansta evrişime karşılık gelir: Xm(ω) = (1/2π)·X(ω) ∗ W(ω).  "
    "(3) STFT hesaplanır (s = jω, Fourier): X[m,k] = Σ x[n]·w[n − mH]·e^(−j2πkn/N); güç spektrumu |X[m,k]|² bulunur.  "
    "(4) 64 Mel filtre bankası frekansları Mel ölçeğine izdüşürür.  "
    "(5) log (dB) alınır → CNN girdisi log-Mel (64 × T).  "
    "(6) CNN-BiLSTM-CTC topluluğu → beam 20 + dil modeli → metin."
)


def _load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    p = ck["params"]
    m = CNN_BiLSTM_CTC(n_mels=p["n_mels"],
                       vocab_size=ck.get("vocab_size", VOCAB_SIZE),
                       channels=p["channels"], hidden=p["hidden"],
                       num_layers=p["num_layers"], dropout=p["dropout"],
                       freq_out=p.get("freq_out", 4)).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, p


class Recognizer:
    """Modelleri ve dil modelini bir kez yukler, her dosya icin tahmin yapar."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.m1, self.p = _load_model(CK1, self.device)
        self.m2, _ = _load_model(CK2, self.device)
        df = pd.read_csv(MANIFEST, encoding="utf-8-sig")
        tr = df[df["split"] == "train"]
        texts = [normalize_text(t) for t in tr["metin"]]
        self.lm = CharLM(texts, IDX2CHAR, order=LM_ORDER,
                         vocab_size=len(IDX2CHAR) - 1)

    def predict(self, path):
        p = self.p
        y, sr = F.load_wav(path, p["sr"])
        y = F.normalize_peak(F.trim_silence(y, sr))
        dur = len(y) / float(p["sr"])
        mel = F.log_mel(y, sr, n_fft=p["n_fft"], win_length=p["win_length"],
                        hop_length=p["hop_length"], n_mels=p["n_mels"],
                        f_min=p["f_min"], f_max=p["f_max"])
        x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(self.device)
        T = x.size(3)
        with torch.no_grad():
            lens = torch.tensor([T])
            lp1 = self.m1(x, lens).log_softmax(dim=2)
            lp2 = self.m2(x, lens).log_softmax(dim=2)
            lp = torch.logaddexp(lp1, lp2) - math.log(2.0)
        text = beam_search(lp[:, 0, :], IDX2CHAR, blank=0, beam_width=BEAM_WIDTH,
                           lm=self.lm, alpha=ALPHA, beta=BETA)
        return text, dur, y, mel, sr


class SampleDialog(tk.Toplevel):
    """Kendi kayitlarimizdan (spk01/02/03) ornek secme penceresi."""

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.rows = self._load()
        self.filtered = []
        self.title("Örnek kayıt seç")
        self.configure(bg=app.BG)
        self.geometry("820x600")
        self.minsize(700, 500)
        self.transient(app.root)
        self.grab_set()

        top = tk.Frame(self, bg=app.BG)
        top.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(top, text="Grup:", font=("Segoe UI", 10, "bold"),
                 bg=app.BG, fg=app.TEXT).pack(side="left")
        self.group_var = tk.StringVar(value="Tümü")
        cb = ttk.Combobox(top, textvariable=self.group_var, state="readonly",
                          values=["Tümü", "test", "test_unseen", "test_cond", "val", "train"],
                          width=14, font=("Segoe UI", 10))
        cb.pack(side="left", padx=(6, 14))
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        tk.Label(top, text="Ara:", font=("Segoe UI", 10, "bold"),
                 bg=app.BG, fg=app.TEXT).pack(side="left")
        self.search_var = tk.StringVar()
        ent = tk.Entry(top, textvariable=self.search_var, font=("Segoe UI", 10),
                       bg=app.PLOT_BG, fg=app.TEXT, insertbackground=app.TEXT,
                       relief="flat", highlightthickness=1,
                       highlightbackground=app.BORDER, highlightcolor=app.ACCENT)
        ent.pack(side="left", fill="x", expand=True, padx=(6, 0), ipady=4)
        self.search_var.trace_add("write", lambda *a: self.refresh())

        mid = tk.Frame(self, bg=app.CARD, highlightbackground=app.BORDER,
                       highlightthickness=1)
        mid.pack(fill="both", expand=True, padx=14, pady=6)
        sb = tk.Scrollbar(mid)
        sb.pack(side="right", fill="y")
        self.lb = tk.Listbox(mid, bg=app.CARD, fg=app.TEXT, selectbackground=app.ACCENT,
                             selectforeground="white", font=("Consolas", 9),
                             relief="flat", highlightthickness=0, activestyle="none",
                             yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        sb.config(command=self.lb.yview)
        self.lb.bind("<<ListboxSelect>>", self._on_select)
        self.lb.bind("<Double-Button-1>", lambda e: self.choose())

        self.preview_var = tk.StringVar(value="Bir kayıt seçin.")
        tk.Label(self, textvariable=self.preview_var, font=("Segoe UI", 9),
                 bg=app.BG, fg=app.MUTED, justify="left", anchor="w",
                 wraplength=780).pack(fill="x", padx=14, pady=(4, 6))

        btns = tk.Frame(self, bg=app.BG)
        btns.pack(fill="x", padx=14, pady=(0, 12))
        app._btn(btns, "Seç", self.choose, bg=app.ACCENT, fg="white", bold=True).pack(side="right")
        app._btn(btns, "İptal", self.destroy).pack(side="right", padx=(0, 8))

        self.refresh()

    def _load(self):
        rows = []
        try:
            df = pd.read_csv(MANIFEST, encoding="utf-8-sig")
        except Exception:
            return rows
        df["base"] = df["dosya"].astype(str).map(os.path.basename)
        df = df[df["base"].str.startswith("spk")]
        for _, r in df.iterrows():
            p = str(r["dosya"])
            if not os.path.isabs(p):
                p = os.path.join(ROOT, p)
            if os.path.exists(p):
                rows.append({
                    "path": p,
                    "base": r["base"],
                    "split": str(r.get("split", "")),
                    "kosul": str(r.get("kosul", "")),
                    "text": str(r.get("metin", "")),
                })
        order = {"test": 0, "test_unseen": 1, "test_cond": 2, "val": 3, "train": 4}
        rows.sort(key=lambda x: (order.get(x["split"], 9), x["base"]))
        return rows

    def refresh(self):
        grp = self.group_var.get()
        q = self.search_var.get().strip().lower()
        self.filtered = [
            r for r in self.rows
            if (grp == "Tümü" or r["split"] == grp)
            and (not q or q in r["base"].lower() or q in r["text"].lower())
        ]
        self.lb.delete(0, "end")
        for r in self.filtered:
            label = f'[{r["split"]:11s}] {r["base"]}  —  {r["text"][:50]}'
            self.lb.insert("end", label)
        self.preview_var.set(f"{len(self.filtered)} kayıt listelendi. Bir kayıt seçin.")

    def _on_select(self, event=None):
        sel = self.lb.curselection()
        if not sel:
            return
        r = self.filtered[sel[0]]
        self.preview_var.set(
            f'Split: {r["split"]}  |  Koşul: {r["kosul"]}\n'
            f'Dosya: {r["base"]}\nReferans: {r["text"]}')

    def choose(self):
        sel = self.lb.curselection()
        if not sel:
            messagebox.showinfo("Bilgi", "Listeden bir kayıt seçin.", parent=self)
            return
        r = self.filtered[sel[0]]
        self.app.set_sample(r["path"], r["split"], r["text"])
        self.destroy()


class App:
    BG = "#06080c"
    CARD = "#121720"
    BORDER = "#242c3a"
    ACCENT = "#3b82f6"
    ACCENT2 = "#60a5fa"
    TEXT = "#e6edf3"
    MUTED = "#93a1b5"
    BTN = "#1b2330"
    BTN_ACT = "#283548"
    RED = "#b03a2e"
    RED_ACT = "#932e24"
    PLOT_BG = "#0b0f16"

    def __init__(self, root):
        self.root = root
        self.rec = None
        self.busy = False
        self.recording = False
        self.rec_stream = None
        self.rec_frames = []
        self.rec_t0 = 0.0
        self.file_path = tk.StringVar(value="")
        self.result_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Modeller ve dil modeli yükleniyor...")
        self.rec_time_var = tk.StringVar(value="")

        root.title("Türkçe Ses → Metin | CNN-BiLSTM-CTC")
        root.geometry("1060x900")
        root.minsize(900, 800)
        root.configure(bg=self.BG)
        self._build()
        threading.Thread(target=self._load_async, daemon=True).start()

    # ---------- arayuz
    def _btn(self, parent, text, cmd, bg=None, fg=None, bold=False, padx=14, state="normal"):
        return tk.Button(parent, text=text, command=cmd,
                         font=("Segoe UI", 10, "bold" if bold else "normal"),
                         bg=bg or self.BTN, fg=fg or self.TEXT,
                         activebackground=self.BTN_ACT, activeforeground=self.TEXT,
                         relief="flat", padx=padx, pady=8, cursor="hand2",
                         state=state, disabledforeground="#5b6676")

    def _build(self):
        wrap = tk.Frame(self.root, bg=self.BG)
        wrap.pack(fill="both", expand=True, padx=24, pady=16)

        tk.Label(wrap, text="Türkçe Ses → Metin", font=("Segoe UI", 24, "bold"),
                 bg=self.BG, fg=self.ACCENT2).pack(anchor="w")
        tk.Label(wrap, text="Log-Mel + CNN-BiLSTM-CTC • topluluk (2 checkpoint) • beam 20 + dil modeli",
                 font=("Segoe UI", 10), bg=self.BG, fg=self.MUTED).pack(anchor="w", pady=(2, 10))

        card = tk.Frame(wrap, bg=self.CARD, highlightbackground=self.BORDER,
                        highlightthickness=1)
        card.pack(fill="x")

        row = tk.Frame(card, bg=self.CARD)
        row.pack(fill="x", padx=16, pady=(12, 6))
        tk.Label(row, text="Ses dosyası (.wav):", font=("Segoe UI", 10, "bold"),
                 bg=self.CARD, fg=self.TEXT).pack(side="left")
        self.entry = tk.Entry(row, textvariable=self.file_path, font=("Segoe UI", 10),
                              state="readonly", bg=self.PLOT_BG, fg=self.TEXT,
                              readonlybackground=self.PLOT_BG, relief="flat",
                              highlightthickness=1, highlightbackground=self.BORDER,
                              highlightcolor=self.ACCENT)
        self.entry.pack(side="left", fill="x", expand=True, padx=(10, 10), ipady=5)
        self.btn_sel = self._btn(row, "Dosya Seç", self.select_file, padx=14)
        self.btn_sel.pack(side="left")

        btns = tk.Frame(card, bg=self.CARD)
        btns.pack(fill="x", padx=16, pady=(4, 12))
        self.btn_run = self._btn(btns, "Metne Çevir", self.run, bg=self.ACCENT,
                                 fg="white", bold=True, padx=22, state="disabled")
        self.btn_run.config(activebackground=self.ACCENT2)
        self.btn_run.pack(side="left")
        self.btn_sample = self._btn(btns, "Örnek Kayıt", self.use_sample, padx=14)
        self.btn_sample.pack(side="left", padx=(10, 0))
        self.btn_rec = self._btn(btns, "● Kaydet", self.toggle_record, bg=self.RED,
                                 fg="white", bold=True, padx=16)
        self.btn_rec.config(activebackground=self.RED_ACT)
        self.btn_rec.pack(side="left", padx=(10, 0))
        self.rec_time_label = tk.Label(btns, textvariable=self.rec_time_var,
                                       font=("Segoe UI", 10, "bold"), bg=self.CARD,
                                       fg="#f87171")
        self.rec_time_label.pack(side="left", padx=(10, 0))
        self.btn_clear = self._btn(btns, "Temizle", self.clear, padx=14)
        self.btn_clear.pack(side="left", padx=(10, 0))

        out = tk.Frame(wrap, bg=self.CARD, highlightbackground=self.BORDER,
                       highlightthickness=1)
        out.pack(fill="x", pady=(10, 10))
        tk.Label(out, text="SONUÇ", font=("Segoe UI", 9, "bold"), bg=self.CARD,
                 fg=self.MUTED).pack(anchor="w", padx=16, pady=(8, 0))
        self.result_label = tk.Label(out, textvariable=self.result_var,
                                     font=("Segoe UI", 20, "bold"), bg=self.CARD,
                                     fg=self.TEXT, justify="center", wraplength=940)
        self.result_label.pack(expand=True, padx=20, pady=(2, 12))

        figcard = tk.Frame(wrap, bg=self.CARD, highlightbackground=self.BORDER,
                           highlightthickness=1)
        figcard.pack(fill="both", expand=True, pady=(0, 8))
        tk.Label(figcard, text="SİNYAL DÖNÜŞÜMÜ  (16 kHz • pencere 25 ms • hop 10 ms • 64 Mel • 20–8000 Hz)",
                 font=("Segoe UI", 9, "bold"), bg=self.CARD, fg=self.MUTED).pack(
            anchor="w", padx=16, pady=(8, 0))
        self.fig = Figure(figsize=(9.4, 2.9), dpi=100, facecolor=self.CARD)
        self.ax1 = self.fig.add_subplot(2, 1, 1)
        self.ax2 = self.fig.add_subplot(2, 1, 2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=figcard)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)
        self._placeholder_plot()
        tk.Label(figcard, text=INFO_NOTE, font=("Segoe UI", 9), bg=self.CARD,
                 fg=self.MUTED, justify="left", wraplength=980, anchor="w").pack(
            fill="x", padx=16, pady=(0, 8))

        tk.Label(wrap, textvariable=self.status_var, font=("Segoe UI", 9),
                 bg=self.BG, fg=self.MUTED, anchor="w").pack(fill="x")

    # ---------- grafik (koyu tema)
    def _style_axes(self):
        for ax in (self.ax1, self.ax2):
            ax.set_facecolor(self.PLOT_BG)
            ax.tick_params(colors=self.MUTED, labelsize=7)
            for sp in ax.spines.values():
                sp.set_color(self.BORDER)
            ax.xaxis.label.set_color(self.MUTED)
            ax.yaxis.label.set_color(self.MUTED)

    def _placeholder_plot(self):
        self.ax1.clear(); self.ax2.clear()
        self._style_axes()
        self.ax1.set_title("Dalga formu x(t) — ses seçilince burada görünür",
                           fontsize=9, color=self.MUTED)
        self.ax2.set_title("Log-Mel spektrogramı (64 × T)",
                           fontsize=9, color=self.MUTED)
        for ax in (self.ax1, self.ax2):
            ax.set_xticks([]); ax.set_yticks([])
        self.fig.tight_layout(pad=1.0)
        self.canvas.draw()

    def _plot_signal(self, y, sr, mel, dur):
        self.ax1.clear(); self.ax2.clear()
        self._style_axes()
        t = np.arange(len(y)) / float(sr)
        self.ax1.plot(t, y, color="#60a5fa", linewidth=0.7)
        self.ax1.set_title(f"Dalga formu x(t)  —  süre {dur:.2f} sn, "
                           f"örnekleme {sr // 1000} kHz", fontsize=9, color=self.TEXT)
        self.ax1.set_ylabel("Genlik", fontsize=8)
        self.ax1.set_xlim(0, max(dur, 0.01))
        self.ax1.grid(alpha=0.18, color="#64748b")
        self.ax1.tick_params(labelsize=7)

        im = self.ax2.imshow(mel, aspect="auto", origin="lower", cmap="magma",
                             extent=[0, dur, 0, mel.shape[0]])
        self.ax2.set_title("Log-Mel spektrogramı (64 × T)  —  CNN girdisi",
                           fontsize=9, color=self.TEXT)
        self.ax2.set_xlabel("Zaman (sn)", fontsize=8)
        self.ax2.set_ylabel("Mel kanalı", fontsize=8)
        self.ax2.tick_params(labelsize=7)
        cb = self.fig.colorbar(im, ax=self.ax2, pad=0.015, fraction=0.035)
        cb.set_label("dB", fontsize=8, color=self.MUTED)
        cb.ax.tick_params(labelsize=7, colors=self.MUTED)
        cb.outline.set_edgecolor(self.BORDER)
        self.fig.tight_layout(pad=1.0)
        self.canvas.draw()

    # ---------- yukleme
    def _load_async(self):
        try:
            self.rec = Recognizer()
            self.root.after(0, self._on_loaded)
        except Exception as e:  # pragma: no cover
            self.root.after(0, lambda: self._on_load_error(str(e)))

    def _on_loaded(self):
        self.status_var.set("Hazır. .wav seçin, 'Örnek Kayıt'a basın veya mikrofonla kaydedin.")
        self.btn_run.config(state="normal")

    def _on_load_error(self, msg):
        self.status_var.set("Hata: model yüklenemedi.")
        messagebox.showerror("Yükleme hatası", msg)

    # ---------- dosya eylemleri
    def select_file(self):
        p = filedialog.askopenfilename(
            title="Ses dosyası seç",
            filetypes=[("WAV ses dosyaları", "*.wav"), ("Tüm dosyalar", "*.*")])
        if p:
            self.file_path.set(p)
            self.result_var.set("")
            self.status_var.set("Dosya seçildi. 'Metne Çevir'e basın.")

    def use_sample(self):
        if self.busy or self.recording:
            return
        try:
            SampleDialog(self)
        except Exception as e:
            messagebox.showerror("Hata", "Örnek listesi açılamadı:\n" + str(e))

    def set_sample(self, path, split, ref):
        self.file_path.set(path)
        self.result_var.set("")
        self.status_var.set(
            f"Örnek seçildi: {os.path.basename(path)} ({split}) — 'Metne Çevir'e basın.")

    def clear(self):
        if self.busy or self.recording:
            return
        self.file_path.set("")
        self.result_var.set("")
        self._placeholder_plot()
        self.status_var.set("Temizlendi.")

    # ---------- mikrofonla kayit
    def toggle_record(self):
        if self.busy:
            return
        if self.recording:
            self._stop_record()
        else:
            self._start_record()

    def _start_record(self):
        if sd is None or sf is None:
            messagebox.showerror("Kayıt hatası",
                                 "sounddevice/soundfile yüklü değil.\n"
                                 "pip install sounddevice soundfile")
            return
        self.rec_frames = []
        try:
            def cb(indata, frames, tinfo, status):
                self.rec_frames.append(indata.copy())
            self.rec_stream = sd.InputStream(samplerate=SR, channels=1,
                                             dtype="float32", callback=cb)
            self.rec_stream.start()
        except Exception as e:
            self.rec_stream = None
            messagebox.showerror("Mikrofon hatası",
                                 "Mikrofon başlatılamadı:\n" + str(e))
            return
        self.recording = True
        self.rec_t0 = time.time()
        self.result_var.set("")
        self.file_path.set("")
        self.btn_rec.config(text="■ Durdur", bg="#e05252")
        self.btn_run.config(state="disabled")
        self.status_var.set("Kayıt yapılıyor... konuşun, bitince 'Durdur'a basın.")
        self._tick_rec()

    def _tick_rec(self):
        if not self.recording:
            return
        el = time.time() - self.rec_t0
        self.rec_time_var.set(f"● {el:.1f} sn")
        self.root.after(100, self._tick_rec)

    def _stop_record(self):
        self.recording = False
        self.rec_time_var.set("")
        try:
            if self.rec_stream is not None:
                self.rec_stream.stop()
                self.rec_stream.close()
        except Exception:
            pass
        self.rec_stream = None
        self.btn_rec.config(text="● Kaydet", bg=self.RED)
        self.btn_run.config(state="normal")
        if not self.rec_frames:
            self.status_var.set("Kayıt boş; tekrar deneyin.")
            return
        audio = np.concatenate(self.rec_frames, axis=0).reshape(-1).astype(np.float32)
        if len(audio) < int(0.2 * SR):
            self.status_var.set("Kayıt çok kısa; tekrar deneyin.")
            return
        try:
            sf.write(TMP_REC, audio, SR, subtype="PCM_16")
        except Exception as e:
            messagebox.showerror("Kayıt hatası", "Dosya yazılamadı:\n" + str(e))
            return
        self.file_path.set(TMP_REC)
        self.status_var.set("Kayıt tamamlandı; metne çevriliyor...")
        self.run()

    # ---------- tahmin
    def run(self):
        if self.busy:
            return
        if self.recording:
            messagebox.showinfo("Uyarı", "Önce kaydı durdurun.")
            return
        path = self.file_path.get().strip()
        if not path:
            messagebox.showinfo("Uyarı", "Önce bir .wav dosyası seçin veya kaydedin.")
            return
        if self.rec is None:
            messagebox.showinfo("Uyarı", "Modeller henüz yükleniyor, lütfen bekleyin.")
            return
        if not os.path.exists(path):
            messagebox.showerror("Hata", "Dosya bulunamadı:\n" + path)
            return
        self.busy = True
        self.btn_run.config(state="disabled", text="Çözümleniyor...")
        self.btn_rec.config(state="disabled")
        self.result_var.set("")
        self.status_var.set("Model çalışıyor, lütfen bekleyin...")
        if path.lower().endswith(".wav"):
            threading.Thread(target=self._run_async, args=(path,), daemon=True).start()
        else:
            self._finish_error("Şu an yalnızca .wav dosyaları destekleniyor.\n"
                               "Telefon kaydı (.m4a) ise önce WAV'a çevrilmelidir.")

    def _run_async(self, path):
        try:
            t0 = time.time()
            text, dur, y, mel, sr = self.rec.predict(path)
            dt = time.time() - t0
            self.root.after(0, lambda: self._finish_ok(text, dur, dt, y, mel, sr))
        except Exception as e:  # pragma: no cover
            self.root.after(0, lambda: self._finish_error(str(e)))

    def _finish_ok(self, text, dur, dt, y, mel, sr):
        self.busy = False
        self.btn_run.config(state="normal", text="Metne Çevir")
        self.btn_rec.config(state="normal")
        self.result_var.set(text if text.strip() else "(boş çıktı)")
        self._plot_signal(y, sr, mel, dur)
        self.status_var.set(
            f"Süre: {dur:.2f} sn ses • çıkarım: {dt:.2f} sn • "
            f"dosya: {os.path.basename(self.file_path.get())}")

    def _finish_error(self, msg):
        self.busy = False
        self.btn_run.config(state="normal", text="Metne Çevir")
        self.btn_rec.config(state="normal")
        self.status_var.set("Hata oluştu.")
        messagebox.showerror("Hata", msg)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
