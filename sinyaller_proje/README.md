# Sinyaller ve Sistemler Projesi — Log-Mel + CNN-BiLSTM-CTC

Türkçe konuşmayı metne dönüştürme (ASR). Rapor parametreleri:
16 kHz, pencere 25 ms (400), hop 10 ms (160), n_fft 512, n_mels 64, f 20–8000 Hz.

## Veri (200 klip)
- `data/sentence_list.txt` — 40 ortak cümle (S01–S40)
- `data/sentence_list_ek.txt` — 20 görülmemiş cümle (S41–S60, yalnız spk03)
- `data/kayit_plani.csv` — 200 klibin planı
- `data/lists/` — konuşmacı başına kayıt listesi

Bölmeler: `train` (spk01 temel), `val` (spk02), `test` (spk03 temel),
`test_unseen` (spk03 farklı cümleler), `test_cond` (koşullar).

## Yapı
```
src/features.py        # yükleme, kırpma, normalize, log-Mel
src/dsp.py             # DÖNÜŞÜMLERİN elle matematiği (STFT/Mel/log) + doğrulama
src/dataset.py         # Türkçe sözlük (31), CTC collate, SpecAugment
src/model.py           # CNN -> BiLSTM -> Linear (CTC)
src/decode.py          # greedy + CER/WER
src/build_manifest.py  # plan + CV -> manifest (split atanır)
src/train.py           # eğitim + erken durdurma (+ --augment)
src/evaluate.py        # WER/CER (koşul bazlı)
src/run_experiments.py # Deney A
src/download_fleurs.py
src/download_common_voice.py   # (HF depoları boş; yedek)
```

## Hazır veri (FLEURS Türkçe)
HuggingFace'teki Common Voice depoları veri içermediğinden açık kaynak **FLEURS (tr_tr)**
kullanılır; giriş/token gerekmez.
```bash
cd src && python download_fleurs.py --hours 4
```

## İş akışı
```bash
cd src
python make_recording_plan.py      # 200 klip planı
python make_speaker_sheets.py      # kişiye özel listeler
python build_manifest.py           # kayıtları tara + split
python train.py --augment          # eğit
python evaluate.py --splits test,test_unseen,test_cond
python run_experiments.py --epochs 15
```

## Çıkarım ve analiz
```bash
# masaustu arayuzu (dosya sec -> metne cevir; nihai topluluk modeli)
python arayuz.py            # veya proje kokundeki arayuz.bat'e cift tiklayin

# tek dosya -> metin (topluluk: --ck2 ile ikinci checkpoint)
python predict.py --checkpoint ../results/checkpoints/best_final.pt \
    --ck2 ../results/cv_ft/best.pt --decoder beam --beam-width 20 \
    --lm-order 6 --alpha 0.5 --beta 1.5 \
    --lm-manifest ../data/processed/manifest_all.csv --file kayit.wav

# tek dosya -> metin
python predict.py --checkpoint ../results/checkpoints/best.pt --file kayit.wav
python predict.py --decoder beam --lm-manifest ../data/processed/manifest.csv --file kayit.wav

# beam search + Türkçe karakter LM ile değerlendirme
python evaluate.py --decoder beam --lm-order 3 --alpha 0.5 --beta 1.0 \
    --splits test,test_unseen

# gürültü (SNR) dayanıklılığı — Deney C
python evaluate.py --noise-snr 20,10,5 --splits test

# CTC hizalama görselleştirmesi (rapor için)
python visualize_alignment.py --checkpoint ../results/checkpoints/best.pt \
    --manifest ../data/processed/manifest.csv --split test --index 0
```

## Kontroller
```bash
python train_smoke_test.py         # 5 örnekte aşırı öğrenme (CER~0)
python dsp.py                      # elle DSP vs torchaudio (korelasyon ~1.0)
python check_recording.py <dosya>  # tek kayıt analizi
```

## Not: Puan için ne öne çıkıyor
Kendi kayıt (200 klip, 3 konuşmacı, 5 koşul) + görülmemiş cümle testi +
dönüşümlerin elle matematiği + Deney A (fs/pencere/n_mels/hop) + SpecAugment +
koşul bazlı WER/CER. Hazır veri (Common Voice) eğitim ölçeği için.

## Nihai sistem (rapor sonuçları)
- Eğitim: 11 saatlik model (`results/checkpoints/best_final.pt`) + Common Voice
  (~20 saat) eklenerek 31 saatlik veriyle ince ayar (`results/cv_ft/best.pt`),
  ayrıca 31 saatle sıfırdan eğitim denemesi (`results/scratch31h/best.pt`).
- Nihai çözümleyici: iki checkpoint'in log-olasılık ortalaması (ensemble),
  beam search + 24.241 cümlelik karakter n-gram LM (order-6,
  alpha=0,5, beta=1,5, beam=20).
```bash
# nihai topluluk değerlendirmesi (rapor Tablo 4/5 sayıları)
python ensemble_eval.py --ck1 ../results/checkpoints/best_final.pt \
    --ck2 ../results/cv_ft/best.pt --manifest ../data/processed/manifest_all.csv \
    --splits test,test_unseen,test_cond --decoder beam --beam-width 20 \
    --lm-order 6 --alpha 0.5 --beta 1.5 --out ../results/ens_final_lm24k.csv

# Whisper large-v3-turbo kıyası (isteğe bağlı, transformers gerekir)
python baseline_asr.py --out ../results/baseline_whisper.csv
```
Sonuçlar (CER / WER): test 0,088 / 0,372; test_unseen 0,121 / 0,511;
test_cond 0,214 / 0,602. Whisper: 0,005 / 0,013; 0,000 / 0,000; 0,008 / 0,030.
