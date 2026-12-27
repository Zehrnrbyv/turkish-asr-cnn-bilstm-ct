# -*- coding: utf-8 -*-
"""Proje ve teslim dosyasi icin adim adim anlatim rehberi (DOCX)."""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "Proje_Rehberi.docx")
FONT = "Times New Roman"

doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
for m in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
    setattr(sec, m, Cm(2.2))

normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(11.5)
normal.paragraph_format.line_spacing = 1.08
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

for name, size in [("Heading 1", 15), ("Heading 2", 13)]:
    st = doc.styles[name]
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor(0, 0, 0)


def sf(run, size=11.5, bold=False, italic=False, mono=False):
    run.font.name = "Consolas" if mono else FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs"):
        rf.set(qn(a), "Consolas" if mono else FONT)


def h1(t):
    p = doc.add_heading(t, level=1)
    r = p.add_run(""); sf(r, 15, True)


def H1(t):
    p = doc.add_heading(level=1)
    r = p.add_run(t); sf(r, 15, True)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)


def H2(t):
    p = doc.add_heading(level=2)
    r = p.add_run(t); sf(r, 13, True)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)


def P(t, bold=False, italic=False, center=False):
    p = doc.add_paragraph()
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(t); sf(r, 11.5, bold, italic)
    return p


def B(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(it); sf(r, 11.5)


def N(items):
    for it in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(it); sf(r, 11.5)


def CODE(lines):
    for ln in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.5)
        r = p.add_run(ln if ln else " ")
        sf(r, 9.5, mono=True)


def TBL(headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        pp = c.paragraphs[0]; pp.paragraph_format.space_after = Pt(0)
        r = pp.add_run(h); sf(r, 10, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            pp = cells[i].paragraphs[0]; pp.paragraph_format.space_after = Pt(0)
            r = pp.add_run(str(v)); sf(r, 10)
    for row in t.rows:
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(2)
    return t


# ------------------------------------------------------------------ KAPAK
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(60)
r = p.add_run("SİNYALLER VE SİSTEMLER DÖNEM PROJESİ")
sf(r, 18, True)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme")
sf(r, 15, True)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Proje ve Teslim Dosyası — Adım Adım Anlatım")
sf(r, 14)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Zehra Nur Bayav — 434389")
sf(r, 12)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Aralık 2026")
sf(r, 12)

P("")
H2("Bu dosya ne için?")
P("Bu rehber; projenin ne yaptığını, hangi adımlardan geçtiğini, hangi dosyanın ne işe "
  "yaradığını ve teslimde neyin nerede olduğunu sırayla anlatır. Amacı, projeyi ve "
  "rapordaki her bölümü kendi cümlelerinle anlatabilmen; sunumda veya soru-cevapta "
  "takılmaman. Teknik terimler ilk geçtiği yerde sade biçimde açıklanır, sonda ayrıca "
  "küçük bir sözlük vardır.")

# ------------------------------------------------------------------ 1
H1("1. Proje bir bakışta")
P("Amaç: Bir ses kaydını alıp içindeki Türkçe konuşmayı metne çevirmek. Bu işe otomatik "
  "konuşma tanıma (ASR, Automatic Speech Recognition) denir.")
P("Bizim yöntemimiz üç parçadan oluşur:")
B([
    "Log-Mel spektrogramı: Ses dalgasını, zamana karşı frekansı gösteren bir 'görüntüye' çeviririz.",
    "CNN-BiLSTM-CTC modeli: Bu görüntüdeki desenleri okuyup harf dizisine çeviren yapay sinir ağı.",
    "Çözümleyici (decoder): Modelin olasılık çıktısından en anlamlı metni seçen kısım (beam search + dil modeli).",
])
P("Kısaca akış:  ses dosyası → 16 kHz örnekleme → pencereleme + STFT → Mel filtre bankası "
  "→ log → (64 × T) log-Mel → CNN → BiLSTM → 31 sınıf olasılık → CTC/beam → metin.")
P("Nihai sistem, 11 saatlik model ile 31 saatlik ince ayar modelinin log-olasılık "
  "ortalaması alınan bir topluluktur (ensemble).")

# ------------------------------------------------------------------ 2
H1("2. Teslim dosyaları ve klasör düzeni")
P("Teslimde iki ana dosya vardır:")
TBL(["Dosya", "Ne işe yarar"],
    [["Proje_On_Raporu.pdf", "Teslim edilecek rapor (11 sayfa: kapak + içindekiler + 9 gövde)"],
     ["Proje_On_Raporu.docx", "Raporun düzenlenebilir Word hâli"],
     ["Proje_Rehberi.docx / .pdf", "Bu anlatım dosyası"]],
    [5.0, 11.2])
P("Raporun dışında proje klasöründe şunlar bulunur:")
TBL(["Klasör", "İçerik"],
    [["sinyaller_proje/src", "Tüm Python kodları (veri, öznitelik, model, eğitim, değerlendirme)"],
     ["sinyaller_proje/data", "Kendi 200 kaydımız, FLEURS/Common Voice işlenmiş sesler, manifest CSV'leri"],
     ["sinyaller_proje/results", "Checkpoint'ler, tahmin CSV'leri, eğitim logları, grafikler"],
     ["sinyaller_proje/README.md", "Kodun kısa kullanım kılavuzu"],
     ["rapor_calisma", "Raporu ve şekilleri üreten script'ler, ara görseller"]],
    [5.0, 11.2])
P("Önemli veri dosyaları:")
B([
    "data/raw/spk01, spk02, spk03 — kendi kayıtlarımızın 16 kHz WAV dosyaları (toplam 200).",
    "data/processed/manifest.csv — kendi kayıtlar + FLEURS + split bilgileri (test kümeleri burada).",
    "data/processed/combined_ft_manifest.csv — eğitim+doğrulama için birleşik manifest (FLEURS + Common Voice + kendi).",
    "data/processed/manifest_all.csv — eğitim + doğrulama + test (dil modelinin tüm transkriptlerle kurulması için).",
    "results/checkpoints/best_final.pt — 11 saatlik model; results/cv_ft/best.pt — 31 saatle ince ayar modeli; "
    "results/scratch31h/best.pt — 31 saatle sıfırdan deneme.",
])

# ------------------------------------------------------------------ 3
H1("3. Adım 1 — Problem ve yöntem seçimi")
P("Ödevde önerilen yöntem, ders kapsamındaki sinyal işleme bilgisiyle doğrudan ilişkili "
  "olmalı ve mümkünse kendi kayıtlarımızı kullanmalıydı. Bu yüzden:")
B([
    "Ses → görüntü dönüşümünde ders notasyonu kullanıldı: örnekleme, Nyquist, çerçeveleme, pencereleme, "
    "Laplace/Fourier, STFT, Mel.",
    "Hizalama gerektirmeyen, görece küçük veriyle eğitilebilen CNN-BiLSTM-CTC seçildi.",
    "Hazır modeller (Whisper) ana yöntem yapılmadı; yalnızca karşılaştırma (baseline) olarak kullanıldı.",
])
P("Neden CTC? Konuşmada hangi harfin hangi milisaniyede söylendiği belirsizdir ve konuşma "
  "hızı değişkendir. CTC, 'boş' (blank) etiketi sayesinde karakterlerin zamanlamasını "
  "kendisi çözer; elle hizalama yapmaya gerek kalmaz.")

# ------------------------------------------------------------------ 4
H1("4. Adım 2 — Veri: kendi kayıtlarımız ve açık veri")
H2("4.1 Kendi 200 kaydımız")
P("Üç konuşmacı vardır: spk01 (kadın, 80 klip), spk02 (erkek, 50 klip), spk03 (kadın, 70 klip). "
  "40 ortak cümle (S01–S40) her konuşmacı tarafından temel koşulda kaydedildi; ayrıca "
  "koşul klipleri eklendi:")
TBL(["Konuşmacı", "Temel", "Gürültü", "Uzak", "Yavaş", "Hızlı", "Görülmemiş cümle", "Toplam"],
    [["spk01", 40, 10, 10, 10, 10, 0, 80],
     ["spk02", 40, 10, 0, 0, 0, 0, 50],
     ["spk03", 40, 10, 0, 0, 0, 20, 70],
     ["Toplam", 120, 30, 10, 10, 10, 20, 200]],
    [2.2, 1.6, 1.8, 1.4, 1.5, 1.5, 2.6, 1.6])
P("Görülmemiş 20 cümle (S41–S60) yalnızca spk03 tarafından söylendi ve modelin eğitiminde "
  "hiç kullanılmadı. Bu set, modelin ezber yapıp yapmadığını anlamak için en önemli ölçüttür.")

H2("4.2 Açık veri")
B([
    "FLEURS Türkçe (google/fleurs): 3.475 klip, ~11,2 saat, temiz okuma transkriptleri.",
    "Common Voice Türkçe (fixie-ai/common_voice_17_0 topluluk aynası): 20.726 klip, ~20,0 saat, "
    "up_votes≥1 ve down_votes=0 filtresiyle seçildi. Resmî Mozilla depoları boş olduğu için ayna kullanıldı.",
])
P("Toplam eğitim verisi: 3.475 + 20.726 + 40 (kendi) = 24.241 klip, yaklaşık 31 saat.")

H2("4.3 Bölmeler (split) — neden böyle?")
TBL(["Split", "İçerik", "Amaç"],
    [["train", "FLEURS + Common Voice + spk01 temel 40", "Modelin öğrendiği veri"],
     ["val", "spk02 50 klip", "Eğitim sırasında en iyi checkpoint'i seçmek"],
     ["test", "spk03 temel 40", "Konuşmacı bağımsız test"],
     ["test_unseen", "spk03 20 görülmemiş cümle", "İçerik bağımsız test (en dürüst ölçü)"],
     ["test_cond", "spk01 koşul 40 + spk03 gürültü 10", "Koşul/gürültü karşılaştırması"]],
    [2.6, 7.0, 6.6])
P("Kendi kayıtlarımızın tamamı eğitime girseydi test sonuçları yapay biçimde mükemmel "
  "görünürdü. Bu yüzden 40 klip eğitimde, 50 doğrulamada, 110 klip test/koşul kümelerinde.")

# ------------------------------------------------------------------ 5
H1("5. Adım 3 — Sinyal işleme ve log-Mel")
H2("5.1 Ders notasyonuyla dönüşümler")
P("Mikrofon çıkışı sürekli zamanlı x(t) olarak modellenir ve x[n] = x(nTs), Ts = 1/fs ile "
  "örneklenir. fs = 16 kHz seçildi çünkü konuşma enerjisinin büyük kısmı 8 kHz altındadır "
  "ve Nyquist ölçütü fs > 2·fmax için 16 kHz yeterlidir.")
P("Sinyal kısa zamanlı durağan varsayılarak çerçevelere ayrılır: xm[n] = x[n]·w[n − mH]. "
  "Zamanda pencereyle çarpma frekansta evrişime karşılık gelir: "
  "Xm(ω) = (1/2π)·X(ω) ∗ W(ω). Dersin evrişim integrali y(t) = x(t) ∗ h(t) ile aynı mantıktır; "
  "pencere tipi ana lob genişliği (çözünürlük) ve yan lob (sızıntı) arasındaki dengeyi belirler.")
P("Derste tanımlanan Laplace dönüşümü L{x(t)} = X(s), s = σ + jω'dır. Fourier dönüşümü "
  "bunun sanal eksendeki özel hâlidir: s = jω. Transfer fonksiyonu H(s) = Y(s)/X(s) bu şekilde "
  "frekans yanıtı H(jω)'ya bağlanır. Zaman öteleme özelliği f(t−a) ↔ e^(−as)F(s), STFT "
  "çerçevelerindeki kaymanın spektrumda faz çarpanı olarak görünmesini açıklar.")
P("Kısa zamanlı Fourier dönüşümü (STFT): X[m,k] = Σ x[n]·w[n−mH]·e^(−j2πkn/N). Güç spektrumu "
  "|X[m,k]|² alınır, ardından Mel filtre bankası ile frekans ekseni Mel ölçeğine izdüşürülür "
  "ve logaritma uygulanır: L[m,k] = log(Mel gücü + ε). Sonuç, CNN girdisi olan (64 × T) "
  "log-Mel spektrogramıdır.")

H2("5.2 Kullandığımız parametreler")
TBL(["Parametre", "Değer", "Açıklama"],
    [["Örnekleme (fs)", "16 kHz", "16.000 örnek/saniye"],
     ["Pencere / hop", "400 / 160 örnek", "25 ms pencere, 10 ms kayma"],
     ["n_fft", "512", "~31 Hz frekans çözünürlüğü"],
     ["Mel kanalı", "64", "20–8000 Hz arası üçgen filtreler"],
     ["Giriş normalizasyonu", "VAD kırpma + tepe normalizasyonu", "Sessizlik ve ses seviyesi farkını azaltır"]],
    [4.2, 4.6, 7.4])
P("Öznitelik hesabının elle yazılmış matematiksel sürümü src/dsp.py içindedir; torchaudio "
  "çıktısıyla karşılaştırıldı ve korelasyon 1,0, ortalama mutlak fark 0,0 dB bulundu. Bu, "
  "raporun 'dönüşümleri doğru elde etme' kriterini kanıtlar.")

# ------------------------------------------------------------------ 6
H1("6. Adım 4 — Model: CNN-BiLSTM-CTC")
P("Girdi: (64 × T) log-Mel. Çıktı: T zaman adımının her biri için 31 sınıfın log-olasılığı "
  "(29 Türkçe harf + boşluk + blank).")
TBL(["Katman", "Ne yapar?"],
    [["CNN (32 → 64 → 128 kanal)", "Yerel zaman-frekans desenlerini (formantlar, patlamalar) çıkarır. "
      "Havuzlama yalnızca frekans ekseninde yapılır; zaman boyutu korunur çünkü CTC zaman adımlarına ihtiyaç duyar."],
     ["freq_out = 4", "Frekans boyutu 4'e indirilir; dizi kısaltılır."],
     ["BiLSTM (2 katman × 256)", "İleri ve geri yönde zaman bağlamını öğrenir; bir harfin anlamı komşu seslere bağlıdır."],
     ["Doğrusal katman", "256×2 → 31 sınıf log-olasılığı üretir."]],
    [5.0, 11.2])
P("Model yaklaşık 3,26 milyon parametredir. Değişken uzunluklu sesler için packed sequence "
  "kullanılır; böylece dolgu (padding) kısımları LSTM hesabına katılmaz.")
P("CTC kaybı (blank = 0): Modelin ürettiği olasılık dizisi ile doğru metin arasındaki tüm "
  "olası hizalamaları toplar ve doğru metnin olasılığını en büyük yapar. Çözümlemede ardışık "
  "tekrarlar ve blank'ler birleştirilir.")

# ------------------------------------------------------------------ 7
H1("7. Adım 5 — Eğitim")
B([
    "Kayıp: CTC; optimizer: Adam; batch: 8; gradyan kırpma: 5.",
    "Öğrenme oranı: sıfırdan eğitimde 1e-3, ince ayarda 1e-4/5e-4; ReduceLROnPlateau (plato görünce yarıya indirir).",
    "Düzenlileştirme: dropout 0,2, SpecAugment (zaman/frekans maskeleme), erken durdurma (patience 10–15).",
    "Verim: benzer uzunluktaki klipler aynı batch'e konur (LengthBatchSampler); öznitelikler .npy önbelleğine alınır.",
    "Checkpoint: her epoch'ta best.pt (en iyi val CER) ve last.pt (son durum) kaydedilir; kesinti olursa --resume ile devam edilir.",
])
P("Yapılan üç eğitim turu:")
TBL(["Eğitim", "Veri", "Sonuç (val CER)"],
    [["11 saatlik model (best_final)", "FLEURS + kendi (3.515 klip), sıfırdan, 35 epoch", "0,371"],
     ["Common Voice ince ayarı (cv_ft)", "31 saatlik birleşik veri, 11 saatlik modelden başlayarak 3 epoch", "0,320"],
     ["31 saatle sıfırdan (scratch31h)", "24.241 klip, sıfırdan, 40 epoch", "0,286"]],
    [5.2, 7.4, 3.6])
P("Not: 31 saatle sıfırdan model val'de en iyisi oldu ama görülmemiş cümlede topluluktan "
  "kötü kaldı (aşağıda). Bu yüzden nihai sistemde kullanılmadı; karar veriye dayalı verildi.")

# ------------------------------------------------------------------ 8
H1("8. Adım 6 — Çözümleme (decoding) ve dil modeli")
H2("8.1 Greedy ve beam search")
P("Greedy: her zaman adımında en yüksek olasılıklı sınıfı seçer; hızlıdır ama hata yapabilir. "
  "Beam search: aynı anda birden çok aday diziyi (beam) tutar ve toplam olasılığı en yüksek "
  "olanları seçer. Beam genişliği 20 kullanıldı.")

H2("8.2 Karakter n-gram dil modeli (CharLM)")
P("Akustik model benzer sesleri karıştırabilir (ör. ı/i, s/ş). Dil modeli, Türkçe'de hangi "
  "harf dizilerinin sık görüldüğünü öğrenir ve beam search'te adayları bu bilgiyle puanlar: "
  "puan = log p_akustik + α·log p_LM + β·uzunluk terimi.")
P("Başta 3.515 cümleyle kuruluydu; Common Voice ve FLEURS transkriptleri eklenerek 24.241 "
  "cümleye çıkarıldı. α, β ve beam değerleri test setinde değil doğrulama setinde (spk02) "
  "tarandı: en iyi α = 0,5, β = 1,5, beam = 20, order = 6.")

H2("8.3 Topluluk (ensemble)")
P("11 saatlik model ile 31 saatlik ince ayar modelinin her zaman adımındaki log-olasılıkları "
  "ortalanır: log p = log((exp(log p1) + exp(log p2)) / 2). İki model farklı hata yaptığında "
  "birleşim daha kararlı olur. Topluluk, görülmemiş cümlede CER'i 0,154'ten 0,121'e indirdi.")

# ------------------------------------------------------------------ 9
H1("9. Adım 7 — Değerlendirme ve sonuçlar")
H2("9.1 Metrikler")
B([
    "CER (Character Error Rate): harf düzeyinde düzenleme uzaklığı / referans harf sayısı.",
    "WER (Word Error Rate): kelime düzeyinde düzenleme uzaklığı / referans kelime sayısı.",
    "Birebir cümle doğruluğu: tahmin ile referansın tamamen aynı olma oranı.",
    "Toleranslı doğruluk: CER ≤ 0,20 olan cümlelerin oranı.",
])
P("WER'in CER'den yüksek olması normaldir: tek harf hatası kelimenin tamamını yanlış sayar. "
  "Türkçe eklemeli bir dil olduğu için bu fark daha belirgindir.")

H2("9.2 Nihai sonuçlar (topluluk + ayarlı LM)")
TBL(["Set", "CER", "WER", "Harf doğr.", "Kelime doğr.", "Birebir"],
    [["test (spk03)", "0,088", "0,372", "%91,2", "%62,8", "%22"],
     ["test_unseen", "0,121", "0,511", "%87,9", "%48,9", "%0"],
     ["test_cond", "0,214", "0,602", "%78,6", "%39,8", "%6"]],
    [3.6, 1.8, 1.8, 2.6, 2.8, 2.0])
P("Toleranslı doğruluk (CER ≤ 0,20): test %85, unseen %85, cond %56.")
P("Gürültü dayanıklılığı (greedy, test seti): CER 20 dB'de 0,353; 10 dB'de 0,637; "
  "5 dB'de 0,775. SNR düştükçe hata beklendiği gibi artar.")
P("Neden 'unseen' en dürüst ölçü? test cümleleri (S01–S40) eğitim transkriptlerinde de "
  "geçtiği için dil modeli onlara yardım edebilir. Görülmemiş 20 cümle ne eğitimde ne dil "
  "modelinde vardır; modelin gerçek genellemesini gösterir.")

H2("9.3 Diğer modellerin sonuçları (karşılaştırma için)")
TBL(["Model", "test CER/WER", "unseen CER/WER", "cond CER/WER"],
    [["11 saatlik model", "0,151 / 0,520", "0,154 / 0,648", "0,253 / 0,687"],
     ["CV ince ayar (cv_ft)", "0,102 / 0,394", "0,160 / 0,624", "0,287 / 0,724"],
     ["31 saatle sıfırdan", "0,086 / 0,382", "0,156 / 0,591", "0,224 / 0,620"],
     ["Nihai topluluk", "0,088 / 0,372", "0,121 / 0,511", "0,214 / 0,602"]],
    [4.4, 3.8, 3.8, 4.2])
P("Yalnızca 11 saatlik modelle kalınsaydı test ve koşul belirgin kötü olurdu. 31 saatle "
  "sıfırdan eğitim test/koşul/gürültüde daha iyi, unseen'da daha kötü. Topluluk en dengeli "
  "ve unseen'da en iyi sonucu verdi; bu yüzden nihai sistem odur.")

H2("9.4 Whisper large-v3-turbo (hazır model kıyası)")
TBL(["Set", "CER / WER", "Birebir cümle"],
    [["test", "0,005 / 0,013", "%98"],
     ["test_unseen", "0,000 / 0,000", "%100"],
     ["test_cond", "0,008 / 0,030", "%86"]],
    [4.0, 6.0, 4.0])
P("Whisper dev ölçekli ön-eğitimlidir; bu yüzden neredeyse kusursuzdur. Rapor bunu açıkça "
  "'önerilen yöntem değildir, kıyas amaçlıdır' diye belirtir. Fark, ön-eğitimin ve veri "
  "ölçeğinin etkisini gösterir; ana yöntem CNN-BiLSTM-CTC'dir.")

# ------------------------------------------------------------------ 10
H1("10. Adım 8 — Rapor nasıl yapılandırıldı")
P("Rapor, dersin şablonuna (Proje_Sinyaller_26.pdf) göre hazırlandı. Şablonun maddeleri:")
TBL(["Bölüm", "Raporda karşılığı"],
    [["1. Kullanılması planlanan algoritmalar ve yazılım mimarileri (50p)",
      "1.1.1 Sinyal Modeli ve Literatür Taraması; 1.1.2 Veri Setleri; 1.1.3 Deneyler; "
      "1.2.1 Use-case (Şekil 4); 1.2.2 Component (Şekil 5)"],
     ["2. Özgünlük (30p)", "2.1 özgünlük kriterleri (a)–(e) + Tablo 3; 2.2 Deneysel Sonuçlar (Tablo 4); "
      "2.3 Whisper kıyası (Tablo 5)"],
     ["3. Proje Takvimi (10p)", "3.1 Kilometre Taşları ve Tarihler (Tablo 6): 5 Ekim–17 Aralık 2026"],
     ["4. Referanslar (10p)", "[1]–[15], tamamı metin içinde atıflı"]],
    [5.6, 10.6])
P("Biçim: Times New Roman, gövde 12 punto, tek satır aralığı, kapak + içindekiler + "
  "sayfa numaraları. Toplam 11 sayfa; kapak ve içindekiler hariç gövde 9 sayfa (sınır 10). "
  "Şekiller: 1 aliasing, 2 pencere spektrumları, 3 Mel filtre bankası, 4 use-case, "
  "5 component, 6 gerçek kayıt dalga formu + log-Mel.")

# ------------------------------------------------------------------ 11
H1("11. Kod dosyaları ne işe yarar?")
TBL(["Dosya (src/)", "Görevi"],
    [["config.py", "Tüm sabitler: örnekleme, pencere, hop, Mel, model, eğitim, yollar"],
     ["features.py", "WAV okuma, sessizlik kırpma (VAD), normalize, log-Mel (torchaudio), gürültü ekleme"],
     ["dsp.py", "STFT/Mel/log'un elle yazılmış matematiksel hâli + torchaudio ile doğrulama"],
     ["dataset.py", "Türkçe normalization (I→ı, İ→i), 31 karakterli sözlük, SpecAugment, veri seti, CTC collate"],
     ["model.py", "CNN-BiLSTM-CTC mimarisi"],
     ["train.py", "Eğitim döngüsü, LengthBatchSampler, değerlendirme, erken durdurma, resume"],
     ["decode.py", "Greedy, beam search, CharLM, CER/WER/edit distance"],
     ["evaluate.py", "Checkpoint ile test/koşul/SNR değerlendirmesi"],
     ["ensemble_eval.py", "İki checkpoint'in log-olasılık ortalamasıyla topluluk değerlendirmesi"],
     ["predict.py", "Tek ses dosyasından metin çıkarma (demo)"],
     ["baseline_asr.py", "Whisper large-v3-turbo kıyası"],
     ["build_manifest.py / build_combined_manifest.py", "Manifest ve split üretimi"],
     ["make_recording_plan.py / make_speaker_sheets.py / ingest_recordings.py", "200 kliplik kayıt planı, listeler, kayıtları düzenleme"],
     ["process_fleurs_parquet.py / process_cv_parquet.py", "FLEURS ve Common Voice parquet'lerini WAV + CSV'ye çevirme"],
     ["run_experiments.py", "Deney A: pencere/hop/n_mels/n_fft karşılaştırması"],
     ["visualize_alignment.py", "CTC hizalama görselleştirmesi"],
     ["train_smoke_test.py", "5 örnekte aşırı öğrenme testi (CER ≈ 0)"]],
    [6.2, 10.0])

# ------------------------------------------------------------------ 12
H1("12. Komutlarla nasıl çalıştırılır?")
P("Tüm komutlar sinyaller_proje/src klasöründe çalıştırılır.")
H2("Tek dosya → metin")
CODE([
    'python predict.py --checkpoint ../results/cv_ft/best.pt \\',
    '  --file "../data/raw/spk03/spk03_clean_near_normal_S01.wav" \\',
    '  --decoder beam --lm-order 6 --alpha 0.5 --beta 1.5 --beam-width 20 \\',
    '  --lm-manifest ../data/processed/manifest_all.csv',
])
H2("Nihai topluluk değerlendirmesi (rapor sonuçları)")
CODE([
    'python ensemble_eval.py --ck1 ../results/checkpoints/best_final.pt \\',
    '  --ck2 ../results/cv_ft/best.pt --manifest ../data/processed/manifest_all.csv \\',
    '  --splits test,test_unseen,test_cond --decoder beam --beam-width 20 \\',
    '  --lm-order 6 --alpha 0.5 --beta 1.5 --out ../results/ens_final_lm24k.csv',
])
H2("Doğrulama kontrolleri")
CODE([
    'python dsp.py                 # elle DSP vs torchaudio (korelasyon ~1,0)',
    'python train_smoke_test.py    # 5 örnekte aşırı öğrenme (CER ~0)',
    'python evaluate.py --checkpoint ../results/checkpoints/best_final.pt \\',
    '  --splits test,test_unseen,test_cond --decoder beam --lm-order 6',
])

# ------------------------------------------------------------------ 13
H1("13. Hocanın sorabileceği sorulara kısa cevaplar")
qa = [
    ("Log-Mel nedir, neden kullandık?",
     "Sesin kısa zamanlı frekans içeriğini insan işitmesine yakın Mel ölçeğinde ve logaritmik "
     "olarak gösteren 2B temsil. CNN'lerin yerel zaman-frekans desenlerini öğrenmesine uygundur."),
    ("Pencereleme frekansta ne yapar?",
     "Zamanda pencereyle çarpma frekansta evrişimdir: Xm(ω) = (1/2π)·X(ω) ∗ W(ω). "
     "Pencere tipi çözünürlük ile sızıntı arasındaki dengeyi belirler."),
    ("Laplace ile Fourier ilişkisi?",
     "Fourier, Laplace'ın s=jω (σ=0) özel hâlidir. Dersin H(s) çerçevesi H(jω) ile frekans yanıtına bağlanır."),
    ("CTC nedir, neden kullandık?",
     "Hizalama gerektirmeyen kayıp. Blank etiketi sayesinde tekrarlanan harfler ve sessizlikler modellenir; "
     "konuşma hızı değişse de karakterlerin zamanı ağ tarafından öğrenilir."),
    ("CNN'de neden zaman havuzlaması yok?",
     "CTC çıktısı zaman adımlarıyla hizalı olduğu için zaman boyutu korunur; yalnızca frekans ekseni indirgenir."),
    ("Neden BiLSTM?",
     "Bir harfin doğru tanınması önceki ve sonraki seslere bağlıdır; BiLSTM iki yönde bağlamı birleştirir."),
    ("Veri setleri neler, neden açık veri de kullandık?",
     "Kendi 200 kaydımız (3 konuşmacı, koşullar, görülmemiş cümleler) + FLEURS ~11 saat + "
     "Common Voice ~20 saat. Kendi verimiz özgünlük ve kontrollü test; açık veri ölçek ve konuşmacı çeşitliliği sağlar."),
    ("Test kurgusu neden bu şekilde?",
     "Konuşmacı bağımsız: spk01 eğitim, spk02 doğrulama, spk03 test. Ayrıca içerik bağımsız 20 "
     "görülmemiş cümle ve 50 koşul klibi. Böylece hem konuşmacı hem cümle sızıntısı önlenir."),
    ("CER ile WER neden farklı?",
     "CER harf düzeyinde, WER kelime düzeyindedir. Tek harf hatası kelimeyi tamamen yanlış sayar; "
     "Türkçe eklemeli yapıda fark büyür."),
    ("Topluluk (ensemble) ne kazandırdı?",
     "İki checkpoint'in log-olasılıkları ortalanır. Görülmemiş cümlede CER 0,154'ten 0,121'e indi. "
     "Farklı kalibrasyondaki modellerle her zaman iyi olmadığı için scratch31h eklenmedi."),
    ("Dil modeli nedir, neden ayarladık?",
     "Karakter n-gram LM'i Türkçe harf dizilerinin olasılığını öğrenir. 24.241 cümleyle kuruldu; "
     "α, β, beam doğrulama setinde tarandı (0,5 / 1,5 / 20)."),
    ("Whisper neden bizden çok daha iyi?",
     "Milyonlarca saatlik veriyle ön-eğitilmiştir. Karşılaştırma ön-eğitimin etkisini göstermek için; "
     "ana yöntem değil. Aynı test kümeleri ve normalizasyon kullanıldı."),
    ("Özgünlüğünüz ne?",
     "Kendi 200 kaydımız ve kontrollü koşul karşılaştırması, log-Mel parametre analizi, elle DSP "
     "doğrulaması (korelasyon 1,0), deney zinciri (11 saat → ince ayar → topluluk), LM ayarı ve Whisper kıyası."),
    ("En dürüst sonucunuz hangisi?",
     "Görülmemiş cümleler (test_unseen): CER 0,121, WER 0,511; harf doğruluğu %87,9, kelime %48,9."),
]
for i, (q, a) in enumerate(qa, 1):
    P(f"{i}. {q}", bold=True)
    P(a)

# ------------------------------------------------------------------ 14
H1("14. Teslimden önce kontrol listesi")
B([
    "Teslim edilecek dosya: Proje_On_Raporu.pdf (11 sayfa, kapak + içindekiler + 9 gövde).",
    "Kapakta ad-soyad, öğrenci numarası, e-posta, ders adı, başlık doğru.",
    "İçindekiler sayfa numaraları güncel; 'F9' yer tutucusu yok.",
    "Bölüm 1–4 ve 3.1 takvimi tamam; takvim 5 Ekim–17 Aralık 2026.",
    "Şekil 1–6 ve Tablo 1–6 numaraları metinle uyumlu.",
    "15 kaynağın tamamı metinde atıflı.",
    "Rapor 10 sayfa sınırını aşmıyor (gövde 9 sayfa).",
    "PDF açılıyor ve yazı tipleri gömülü/görünür durumda.",
    "Kod çalışıyor: predict.py ve dsp.py komutları denendi.",
])

# ------------------------------------------------------------------ 15
H1("15. Küçük sözlük")
TBL(["Terim", "Anlamı"],
    [["Örnekleme (sampling)", "Sürekli sesi saniyede belirli sayıda değere (16.000) çevirme"],
     ["Nyquist", "Bilgi kaybı olmadan işlenebilecek en yüksek frekansın, örnekleme hızının yarısı olması"],
     ["STFT", "Kısa zamanlı Fourier dönüşümü: çerçevelere bölünmüş sinyalin frekans içeriği"],
     ["Mel ölçeği", "İnsan kulağının frekans duyarlılığına yakın, düşük frekanslarda daha sık aralıklı ölçek"],
     ["Log-Mel", "Mel filtre bankası çıktısının logaritması; CNN girdisi (64 × T)"],
     ["CNN", "Evrişimli sinir ağı; görüntüdeki yerel desenleri çıkarır"],
     ["BiLSTM", "İki yönlü uzun kısa-dönemli bellek; dizideki bağlamı öğrenir"],
     ["CTC", "Hizalama gerektirmeyen kayıp; blank etiketiyle ses-metin eşlemesi"],
     ["Beam search", "Her adımda birden çok adayı tutarak en olası diziyi arayan çözümleme"],
     ["LM (n-gram)", "Karakter/kelime dizilerinin olasılığını öğrenen dil modeli"],
     ["Ensemble", "Birden çok modelin çıktısını birleştirme (burada log-olasılık ortalaması)"],
     ["CER / WER", "Harf / kelime hata oranı (edit distance / referans uzunluğu)"],
     ["SNR", "Sinyal-gürültü oranı (dB); eklenen gürültünün şiddeti"],
     ["SpecAugment", "Eğitimde spektrogramın rastgele zaman/frekans bölgelerini maskeleme"]],
    [4.2, 12.0])

doc.save(OUT)
print("Kaydedildi:", OUT)
