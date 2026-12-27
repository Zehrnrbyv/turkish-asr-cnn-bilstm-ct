# -*- coding: utf-8 -*-
"""CNN -> BiLSTM -> Linear (CTC) mimarisi.

Girdi:  (N, 1, n_mels, T)
Cikti:  (T, N, vocab_size) logitleri (CTCLoss icin log_softmax uygulanir)

Iki onemli tasarim:
  * Evrisim/pooling yalnizca FREKANS ekseninde calisir; ZAMAN korunur
    (CTC input_lengths = T).
  * Frekans tamamen 1'e indirilmez; `freq_out` kanala kadar korunup duzlestirilir.
  * BiLSTM'e `lengths` verilirse pack_padded_sequence kullanilir (padding
    kirlenmesini onler).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_BiLSTM_CTC(nn.Module):
    def __init__(self, n_mels=64, vocab_size=31, channels=(32, 64, 128),
                 hidden=256, num_layers=2, dropout=0.2, freq_out=4):
        super().__init__()
        layers = []
        in_ch = 1
        for c in channels:
            layers += [
                nn.Conv2d(in_ch, c, kernel_size=3, padding=1),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(2, 1)),   # sadece frekansi yariya indir
            ]
            in_ch = c
        self.conv = nn.Sequential(*layers)

        # frekans havuzlamadan sonra kalan boyut
        f = n_mels
        for _ in channels:
            f = f // 2
        self.freq_out = max(1, min(freq_out, f))     # orn. 64 -> 8 -> 4
        self.c_in = in_ch
        lstm_in = self.c_in * self.freq_out

        self.lstm = nn.LSTM(input_size=lstm_in, hidden_size=hidden,
                            num_layers=num_layers, bidirectional=True,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x, lengths=None):
        # x: (N, 1, n_mels, T)
        x = self.conv(x)                                   # (N, C, F', T)
        T = x.size(3)
        x = F.adaptive_avg_pool2d(x, (self.freq_out, T))   # (N, C, F, T)
        N, C, Fq, _ = x.shape
        x = x.reshape(N, C * Fq, T)                        # (N, C*F, T)
        x = x.permute(0, 2, 1)                             # (N, T, C*F)

        if lengths is not None:
            lens = lengths.to("cpu").long()
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lens, batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out, batch_first=False, total_length=T)    # (T, N, 2H)
        else:
            out, _ = self.lstm(x)                          # (N, T, 2H)
            out = out.permute(1, 0, 2)                     # (T, N, 2H)
        return self.fc(out)                                # (T, N, vocab)


if __name__ == "__main__":
    from dataset import VOCAB_SIZE
    m = CNN_BiLSTM_CTC(n_mels=64, vocab_size=VOCAB_SIZE)
    dummy = torch.randn(2, 1, 64, 120)
    lens = torch.tensor([120, 90])
    out = m(dummy, lens)
    n_params = sum(p.numel() for p in m.parameters())
    print("cikti:", tuple(out.shape), "| freq_out:", m.freq_out,
          "| parametre:", f"{n_params:,}")
