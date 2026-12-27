# Proje Planı — Ders Notlarıyla Uyumlu (Sinyaller ve Sistemler)

## 1. Kaynak Analizi (ders notlarında ne var?)

### ders00 (63 slayt) — Sinyaller, Sistemler, Dönüşümler
- Sinyal tanımı, sınıflandırma (CT/DT, analog/dijital), grafik gösterim
- Sistem tanımı, sınıflandırma, blok diyagram
- **Bağımsız değişken dönüşümleri:** zaman kaydırma (öteleme), zaman tersine çevirme
  (yansıma), zaman sıkıştırma/genişletme, kombine ölçekleme+kaydırma
- Genlik ölçekleme/kaydırma, simetri (çift/tek/eşlenik), periyodiklik,
  tek/çift bileşenlere ayrıştırma, tek/iki taraflı ve sınırlı fonksiyonlar

### ders01 (185 slayt) — İşaretler, Sistemler, Konvolüsyon, Laplace
- Sınırlı işaret, enerji/güç işaretleri
- Temel işaretler: gerçek sinüzoid, karmaşık üstel/sinüzoid, birim basamak,
  signum, dikdörtgen, rampa, üçgen, sinc, **birim vuruş (impuls/delta)**
- CT sistemler, bellek/nedensellik, tersinirlik, BIBO kararlılık,
  zaman değişmezliği, toplamsallık/homojenlik/doğrusallık, LTI
- **Konvolüsyon:** y(t) = x(t) * h(t) = ∫ x(τ) h(t−τ) dτ (analitik + grafik)
- **Laplace dönüşümü:** tanım, zaman öteleme özelliği (f(t−a) ↔ e^{−as}F(s)),
  ters Laplace, **transfer fonksiyonu** H(s) = Y(s)/X(s), örnekler
  (impuls cevabı h(t), basamak ↔ 1/s, rampa ↔ 1/s²)

> **Kritik gözlem:** Bu iki dosyada **Fourier/DFT açıkça işlenmemiş**; ağırlık
> **konvolüsyon + Laplace** ve **bağımsız değişken dönüşümleri**. Proje ise log-Mel
> (Fourier/STFT) gerektiriyor. Çözüm: Laplace ile Fourier arasında köprü kurmak
> (s = σ + jω; Fourier, Laplace'ın sanal eksendeki özel hâli) ve STFT'yi dersin
> konvolüsyon/pencereleme mantığıyla türetmek.

---

## 2. Ders Konusu → Proje Adımı Eşlemesi (notasyon birebir)

| Ders konusu (notasyon) | Projede karşılığı | Rapor yeri |
|---|---|---|
| Sürekli zaman işareti x(t) | Ses dalga formu (mikrofon) | 1.1.1 |
| Örnekleme x[n] = x(nT_s), f_s = 1/T_s | 16 kHz'e örnekleme (Nyquist f_s>2f_max) | 1.1.1 / Deney A |
| Bağımsız değişken dönüşümü: kaydırma/ölçekleme | Çerçeveleme (framing), hop, kaydırma | 1.1.1 |
| Konvolüsyon y(t)=x(t)*h(t) | Pencereleme = zamanda çarpma = **frekANSTA konvolüsyon** X_w(ω)=X(ω)*W(ω) | 1.1.1 |
| Laplace L{x(t)}=X(s), s=σ+jω | Fourier'e köprü: X(jω) = X(s)\|_{s=jω} | 1.1.1 |
| Zaman öteleme özelliği f(t−a)↔e^{−as}F(s) | Çerçeve kayması ↔ faz e^{−jωmH} | 1.1.1 |
| Spektrum / transfer fonksiyonu mantığı | STFT/DFT, |X[m,k]|² güç spektrumu | 1.1.1 |
| Enerji/güç işaretleri | Kısa-zaman enerjisi, VAD, dB dönüşümü | 1.1.1 |
| Temel işaretler (sinc, dikdörtgen) | Pencere fonksiyonları ve spektral sızıntı | Deney A |
| Sistem/LTI + konvolüsyon | Mel filtre bankası = spektrumun ağırlıklı toplamı | 1.1.1 |

### Türetim sırası (raporda bu sırayla)
1. **x(t) → x[n]:** örnekleme, T_s = 1/16000 s, Nyquist.
2. **Çerçeveleme:** x_m[n] = x[n]·w[n − mH] (w = pencere, H = hop).
3. **Pencereleme teoremi (konvolüsyon):** zamanda çarpma ↔ frekansta konvolüsyon
   X_m(ω) = (1/2π) X(ω) * W(ω) → **spektral sızıntı** (dersin konvolüsyonu).
4. **Laplace → Fourier köprüsü:** X(s) tanımı, s = jω alınca Fourier.
5. **STFT/DFT:** X[m,k] = Σ_n x[n] w[n − mH] e^{−j2πkn/N}; güç |X[m,k]|².
6. **Mel filtre bankası:** üçgen filtrelerle frekans ekseninin Mel ölçeğine
   ağırlıklı izdüşümü (LTI/süperpozisyon mantığı).
7. **log:** L[m,k] = log(Mel gücü + ε) → CNN girdisi (n_mels × T).

---

## 3. Rapor Yapısı (güncellenecek)

Bölüm 1.1'in başına **yeni alt bölüm** eklenecek, diğerleri kayacak:

```
1.1 Önerilen Yöntemin Geliştirilmesi
  1.1.1 Sinyal Modeli ve Dönüşümler (ders notasyonuyla)   <-- YENİ
        - x(t), örnekleme, çerçeveleme, pencereleme teoremi
        - Laplace → Fourier köprüsü, STFT/DFT, Mel, log
  1.1.2 Literatür Taraması ve Aday Yöntemler              (eski 1.1.1)
  1.1.3 Veri Setleri                                      (eski 1.1.2)
  1.1.4 Deneyler ve Performans Ölçümü                     (eski 1.1.3)
```

Ek şekil: **"Dönüşüm hattı"** — x(t) → x[n] → çerçeve+pencere → |STFT| → Mel → log.

---

## 4. Deneylerin Derse Bağlanması (imza paketi)

- **Deney A — Örnekleme + pencere:**
  - f_s = 8 / 16 / 44.1 kHz → Nyquist & aliasing etkisi (ders: örnekleme)
  - pencere = Hamming / Hann / Blackman → ana lob/genişlik ve yan lob (sızıntı)
  - n_mels, pencere uzunluğu, hop, n_fft (ders: pencereleme & konvolüsyon)
- **Deney B — Mimari:** CNN / BiLSTM / CNN-BiLSTM (+ablation)
- **Deney C — Gürültü:** WER–SNR eğrisi
- **Deney D — Konuşmacı/ortam:** kendi kayıtlarımız (3 konuşmacı)
- **İyileştirme:** beam search + Türkçe karakter n-gram LM; CTC hizalama görseli

---

## 5. Açık Soru (netleşmeli)
Fourier/DFT sınıfta ayrı bir derste işlendi mi? Bu iki dosyada yalnızca
**Laplace + konvolüsyon** var. Eğer Fourier de işlendiyse, 1.1.1'de Fourier
tanımını doğrudan ders notasyonuyla yazarız; işlenmediyse Laplace→Fourier
köprüsüyle gerekçelendiririz (yukarıdaki gibi).
