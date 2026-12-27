# -*- coding: utf-8 -*-
"""Tek kaydi kontrol et: (gerekirse mp4/m4a -> wav) + istatistik + log-Mel grafigi.

Kullanim:
    python check_recording.py "C:/.../WhatsApp Audio ....mp4"
"""
import os
import sys
import subprocess

import numpy as np
import imageio_ffmpeg

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "data", "raw")
RES = os.path.join(ROOT, "results")
os.makedirs(RAW, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def to_16k_wav(src, sr=16000):
    """WAV degilse (mp4/m4a/mp3...) ffmpeg ile 16 kHz mono WAV'a cevirir."""
    if src.lower().endswith(".wav"):
        return src, False
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    base = os.path.splitext(os.path.basename(src))[0]
    out = os.path.join(RAW, base + "_16k.wav")
    cmd = [exe, "-y", "-i", src, "-ac", "1", "-ar", str(sr),
           "-sample_fmt", "s16", out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    return out, True


def analyze(src):
    wav, converted = to_16k_wav(src)
    y, sr = F.load_wav(wav, F.SR)

    dur = len(y) / sr
    peak = float(np.max(np.abs(y)))
    clip_ratio = float(np.mean(np.abs(y) >= 0.999))
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_db = 20 * np.log10(rms + 1e-9)
    peak_db = 20 * np.log10(peak + 1e-9)
    yt = F.trim_silence(y, sr)
    dur_trim = len(yt) / sr

    print("kaynak      :", src)
    print("cevrilen wav:", wav if converted else "(zaten wav)")
    print("ornekleme   :", sr, "Hz")
    print("sure        : %.2f s (kirpma sonrasi %.2f s)" % (dur, dur_trim))
    print("tepe        : %.1f dBFS" % peak_db)
    print("RMS         : %.1f dBFS" % rms_db)
    print("kirpilma    : %.3f%% (%s)" % (clip_ratio * 100,
          "SORUN VAR - mikrofonu uzaklastirin" if clip_ratio > 0.001 else "temiz"))

    L = F.plot_analysis(F.normalize_peak(yt), sr,
                        os.path.join(RES, "kayit_kontrol.png"),
                        title="Kayit kontrolu")
    print("log-Mel     :", L.shape)
    print("grafik      :", os.path.join(RES, "kayit_kontrol.png"))
    if peak_db > -3:
        print("UYARI: tepe cok yuksek, kirpilma riski.")
    if rms_db < -35:
        print("UYARI: ses cok kisik, mikrofonu yaklastirin.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanim: python check_recording.py <ses_dosyasi>")
        sys.exit(1)
    analyze(sys.argv[1])
