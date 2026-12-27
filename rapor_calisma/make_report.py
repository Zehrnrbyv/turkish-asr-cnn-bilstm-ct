# -*- coding: utf-8 -*-
"""Sinyaller ve Sistemler - Proje ON RAPORU (.docx) uretici."""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
FIG1 = os.path.join(HERE, "fig1_usecase.png")
FIG2 = os.path.join(HERE, "fig2_component.png")
FIG3 = os.path.join(HERE, "fig3_logmel.png")
FIG_ALIAS = os.path.join(HERE, "fig_aliasing.png")
FIG_WIN = os.path.join(HERE, "fig_windows.png")
FIG_MELFB = os.path.join(HERE, "fig_melfb.png")
FIG_REAL = os.path.join(HERE, "fig_real_logmel.png")
OUT_DOCX = os.path.join(os.path.dirname(HERE), "Proje_On_Raporu.docx")

FONT = "Times New Roman"

doc = Document()

# --- A4, kenar bosluklari
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.5)
sec.bottom_margin = Cm(2.5)
sec.left_margin = Cm(2.5)
sec.right_margin = Cm(2.5)

def set_font(run, size=12, bold=False, italic=False, color=(0, 0, 0)):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(*color)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts'); rpr.append(rfonts)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rfonts.set(qn(a), FONT)

# --- Normal stil
normal = doc.styles['Normal']
normal.font.name = FONT
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.0
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# --- Baslik stilleri
for name, size in [('Heading 1', 14), ('Heading 2', 13), ('Heading 3', 12)]:
    st = doc.styles[name]
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.italic = False
    st.font.color.rgb = RGBColor(0, 0, 0)
    st.paragraph_format.line_spacing = 1.0
    st.paragraph_format.space_before = Pt(10)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts'); rpr.append(rfonts)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs'):
        rfonts.set(qn(a), FONT)

def para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False,
         space_after=6, first_indent=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)
    r = p.add_run(text)
    set_font(r, size, bold)
    return p

def bullet(text, size=12):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(3)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    set_font(r, size)
    return p

def h(level, text):
    p = doc.add_heading(level=level)
    r = p.add_run(text)
    set_font(r, {1: 14, 2: 13, 3: 12}[level], bold=True)
    return p

def add_figure(path, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Cm(width_cm))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    r = c.add_run(caption)
    set_font(r, 10, italic=True)

def add_table(headers, rows, widths, caption=None, font_size=10.5):
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_before = Pt(6)
        c.paragraph_format.space_after = Pt(3)
        r = c.add_run(caption)
        set_font(r, 10.5, bold=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    hdr = table.rows[0].cells
    for i, htxt in enumerate(headers):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(htxt)
        set_font(r, font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(val)
            set_font(r, font_size)
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    # bosluk
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
    return table

def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ---------------------------------------------------------------- KAPAK
def cover():
    for _ in range(2):
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0)
    def center(text, size, bold=False, after=6):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text); set_font(r, size, bold)
        return p
    center("KARADENİZ TEKNİK ÜNİVERSİTESİ", 14, True, 2)
    center("MÜHENDİSLİK FAKÜLTESİ", 14, True, 2)
    center("BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", 14, True, 40)
    center("LOG-MEL TABANLI SES ANALİZİ VE", 20, True, 2)
    center("CNN-BiLSTM-CTC", 20, True, 2)
    center("İLE METNE DÖNÜŞTÜRME", 20, True, 40)
    center("SİNYALLER VE SİSTEMLER DERSİ DÖNEM PROJESİ", 14, True, 4)
    center("ÖN RAPOR", 14, True, 60)
    center("ÖĞRENCİ NUMARASI :  434389", 12, False, 6)
    center("ADI VE SOYADI     :  Zehra Nur Bayav", 12, False, 6)
    center("E-POSTA ADRESİ    :  zehranurbayav@gmail.com", 12, False, 6)
    for _ in range(6):
        p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0)
    center("ARALIK 2026", 12, True, 0)

cover()
page_break()

# ---------------------------------------------------------------- ICINDEKILER
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("İÇİNDEKİLER"); set_font(r, 14, bold=True)
p.paragraph_format.space_after = Pt(10)

def add_toc_field():
    p = doc.add_paragraph()
    r1 = p.add_run(); f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin'); r1._r.append(f1)
    r2 = p.add_run(); it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve')
    it.text = 'TOC \\o "1-3" \\h \\z \\u'; r2._r.append(it)
    r3 = p.add_run(); f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'separate'); r3._r.append(f2)
    r4 = p.add_run("İçindekiler tablosunu güncellemek için Word'de F9'a basın.")
    set_font(r4, 11, italic=True)
    r5 = p.add_run(); f3 = OxmlElement('w:fldChar'); f3.set(qn('w:fldCharType'), 'end'); r5._r.append(f3)

add_toc_field()

# Word acilista alanlari guncellesin
settings = doc.settings.element
uf = OxmlElement('w:updateFields'); uf.set(qn('w:val'), 'true'); settings.append(uf)

page_break()

# ---------------------------------------------------------------- 1
h(1, "1. Kullanılması Planlanan Algoritmalar ve Yazılım Mimarileri")
para("Bu bölümde, ses sinyalinden metin üretmeye yönelik önerilen Log-Mel tabanlı "
     "CNN-BiLSTM-CTC yaklaşımının kuramsal temeli, kullanılacak veri setleri, deney "
     "tasarımı ve yazılım mimarisi açıklanmaktadır. Projenin amacı, ham ses dalga formunun "
     "log-Mel spektrogramına dönüştürülmesi ve bu iki boyutlu gösterimin bir dizi modeli "
     "aracılığıyla karakter dizisine eşlenmesidir.")

h(2, "1.1 Önerilen Yöntemin Geliştirilmesi / Yeniden Kullanımı")
h(3, "1.1.1 Sinyal Modeli ve Literatür Taraması")
para("Projenin kuramsal temeli, ders kapsamında işlenen sürekli/ayrık zaman "
     "işaretleri ve dönüşümlerine dayanmaktadır. Mikrofon çıkışı sürekli zamanlı "
     "bir işaret x(t) olarak modellenir; sayısal işleme için bu işaret örneklenir. "
     "Örnekleme, x[n] = x(nTs) ve Ts = 1/fs olacak şekilde yapılır. Bu projede "
     "fs = 16 kHz (Ts = 62,5 µs) seçilmiştir. Nyquist ölçütü gereği fs > 2fmax "
     "olmalıdır; konuşma enerjisinin büyük bölümü 8 kHz altında olduğundan 16 kHz "
     "yeterlidir ve örnekleme öncesi bir alçak geçiren (anti-aliasing) filtre "
     "uygulanması öngörülür.")
add_figure(FIG_ALIAS, 14.5, "Şekil 1. Nyquist altında örnekleme ve aliasing (1 kHz işaret, "
           "fs = 1.5 kHz; örnekler 500 Hz'lik ters fazlı bir alias üretir).")
para("Sinyal, kısa zamanlı durağan kabulüyle çerçevelere ayrılır: "
     "xm[n] = x[n]·w[n − mH]; burada w pencere fonksiyonunu, H hop (çerçeve kayması) "
     "değerini gösterir. Bu işlem, derste işlenen bağımsız değişken dönüşümlerinden "
     "(zaman kaydırma/öteleme) doğrudan yararlanır. Zamanda pencere fonksiyonuyla "
     "çarpma, frekans tanımında evrişime (konvolüsyon) karşılık gelir: "
     "Xm(ω) = (1/2π) X(ω) * W(ω). Bu bağıntı, derste verilen "
     "y(t) = x(t) * h(t) = ∫x(τ)h(t−τ)dτ evrişim integralinin frekans eksenindeki "
     "karşılığıdır ve pencere seçiminin ana lob genişliği ile yan lob (spektral "
     "sızıntı) üzerinden çözünürlük–sızıntı ödünleşimini belirlemesini açıklar.")
add_figure(FIG_WIN, 14.5, "Şekil 2. Pencere fonksiyonlarının spektrumları: ana lob genişliği "
           "ve yan lob düzeyi (spektral sızıntı).")
para("Derste Laplace dönüşümü L{x(t)} = X(s) = ∫x(t)e^(−st)dt, s = σ + jω olarak "
     "tanımlanmıştır. Fourier dönüşümü, Laplace dönüşümünün sanal eksendeki "
     "(σ = 0, s = jω) özel hâlidir; yani X(jω) = X(s) ifadesinde s = jω alınır. Böylece dersin transfer "
     "fonksiyonu H(s) = Y(s)/X(s) çerçevesi, frekans yanıtı H(jω) üzerinden spektral "
     "analize bağlanır. Zaman öteleme özelliği f(t−a) ↔ e^(−as)F(s), STFT "
     "çerçevelerindeki zaman kaymasının spektrumda bir faz çarpanı olarak ortaya "
     "çıkmasını açıklar.")
para("Kısa zamanlı Fourier dönüşümü (STFT) ayrık biçimde "
     "X[m,k] = Σ(n=0..N−1) x[n]·w[n−mH]·e^(−j2πkn/N) olarak yazılır. Güç spektrumu "
     "|X[m,k]|², ders kapsamındaki kısa-zaman enerjisi/güç işareti kavramıyla "
     "ilişkilidir. Ardından Mel filtre bankası uygulanır: üçgen filtreler, frekans "
     "eksenini Mel ölçeğine ağırlıklı olarak izdüşürür (süperpozisyon/LTI mantığı). "
     "Son olarak logaritmik sıkıştırma ile L[m,k] = log(Mel gücü + ε) elde edilir ve "
     "CNN girdisi olan (n_mels × T) gösterimi oluşur. Elde edilen bu gösterim, tek kanallı "
     "bir görüntü (zaman–frekans düzlemi) olarak ele alınır; CNN katmanları bu düzlemdeki "
     "yerel doku ve kenar örüntülerini öğrenir. Özet hat şu şekildedir: "
     "x(t) → örnekleme → çerçeveleme + pencere → |STFT|² → Mel filtre bankası → log "
     "→ (n_mels × T). Deney A'da fs, pencere tipi, n_mels, hop ve n_fft değiştirilerek "
     "bu dönüşümlerin tanıma başarımına etkisi incelenecektir.")
add_figure(FIG_MELFB, 14.5, "Şekil 3. Üçgen Mel filtre bankası (n_mels = 64, 20–8000 Hz); "
           "düşük frekanslarda daha yoğun çözünürlük sağlar.")

_lp = doc.add_paragraph()
_lr = _lp.add_run("Literatür Taraması ve Aday Yöntemler")
set_font(_lr, 12, bold=True)
_lp.paragraph_format.space_before = Pt(6)
para("Otomatik konuşma tanıma (Automatic Speech Recognition, ASR), akustik sinyalin "
     "zamanla değişen içeriğini sınırlı sayıda sözcük veya karakter dizisine dönüştürme "
     "problemidir. Girdi ve çıktı uzunlukları birbirinden bağımsız ve değişken olduğundan, "
     "problem klasik sınıflandırmadan farklı olarak bir dizi etiketleme (sequence labeling) "
     "problemi olarak ele alınır.")
para("Geleneksel sistemlerde akustik öznitelik olarak Mel-frekans kepstrum katsayıları "
     "(MFCC) [4], akustik model olarak ise Gizli Markov Modeli–Gauss Karışım Modeli "
     "(HMM-GMM) kullanılmıştır [14]. Bu yaklaşımlar zorunlu hizalama ve el ile tasarlanmış "
     "öznitelikler gerektirdiğinden gürültü ve konuşmacı değişkenliğine karşı duyarlıdır.")
para("Derin öğrenmenin yaygınlaşmasıyla uçtan uca (end-to-end) modeller öne çıkmıştır; "
     "Deep Speech [10] ve Deep Speech 2 [11] bu yaklaşımın ölçeklenebilirliğini "
     "göstermiştir. Evrişimli sinir ağları (CNN) yerel spektral örüntüleri yakalarken [3], uzun kısa-dönemli "
     "bellek (LSTM) ağları zaman boyutundaki uzun bağımlılıkları modelleyebilir [2]. "
     "Hizalama problemini ortadan kaldıran Bağlantıcı Zamansal Sınıflandırma (Connectionist "
     "Temporal Classification, CTC) kaybı [1], tekrarlayan ağ çıktısını doğrudan etiket "
     "dizisine eşleyerek uçtan uca eğitimi mümkün kılar.")
para("Daha güncel yaklaşımlar arasında dikkat mekanizmalı kodlayıcı-kodçözücü modeller [5], "
     "Conformer [6] gibi evrişim ile dikkati birleştiren mimariler, kendi kendine denetimli "
     "ön-eğitim (wav2vec 2.0) [7] ve büyük ölçekli zayıf denetimli Whisper [8] modelleri "
     "sayılabilir. Bu modeller yüksek başarım sunmakla birlikte önemli miktarda veri ve "
     "hesaplama kaynağı gerektirir.")
para("Öznitelik cephesinde, insan işitme sistemine yakın frekans çözünürlüğü sağlayan Mel "
     "ölçeği öne çıkar. MFCC [4] spektrumu sıkıştırırken, log-Mel spektrogramı daha fazla "
     "spektral ayrıntıyı koruduğu ve CNN'ler için uygun iki boyutlu bir temsil oluşturduğu "
     "için modern sistemlerde tercih edilmektedir. Aday yöntemlerin karşılaştırması Tablo 1'de "
     "verilmiştir.")

add_table(
    ["Yöntem", "Avantajları", "Dezavantajları", "Uygunluk"],
    [
        ["HMM-GMM + MFCC [4], [14]", "Yorumlanabilir; az veriyle çalışır",
         "El ile öznitelik, zorunlu hizalama, gürültüye duyarlı", "Düşük"],
        ["CNN + CTC [1], [3]", "Hızlı ve sade", "Uzun bağlamı sınırlı modeller", "Orta"],
        ["CNN-BiLSTM + CTC [1]–[3]", "Yerel + bağlamsal modelleme, hizalamasız",
         "Eğitimi görece yavaş", "Yüksek (seçilen)"],
        ["Transformer / Conformer [5], [6]", "Çok yüksek başarım",
         "Büyük veri ve hesaplama gereksinimi", "Orta"],
        ["wav2vec 2.0 / Whisper [7], [8]", "Ön-eğitimli, yüksek başarım",
         "Ağır; ders kapsamı dışı kaynak ihtiyacı", "Düşük"],
    ],
    widths=[4.2, 4.2, 5.0, 2.6],
    caption="Tablo 1. Aday yöntemlerin karşılaştırılması.")

para("Bu değerlendirmelere göre; ders kapsamındaki sinyal işleme bilgisiyle (örnekleme, "
     "pencereleme, Fourier dönüşümü, Mel ölçeği) doğrudan ilişkilendirilebilen, hizalama "
     "gerektirmeyen ve görece küçük veri setleriyle eğitilebilen CNN-BiLSTM-CTC mimarisi "
     "aday yöntem olarak seçilmiştir. Mimari; CNN ile yerel spektral örüntüleri, BiLSTM ile "
     "zamansal bağlamı, CTC ile de hizalamasız dizi eşlemesini birleştirir.")

h(3, "1.1.2 Veri Setleri, Açıklamaları ve Seçilme Nedenleri")
para("Proje, hem ölçek hem de özgünlük gereksinimini karşılamak için üç veri kaynağını "
     "birleştirir: Mozilla Common Voice Türkçe (topluluk aynası üzerinden) [15], Google "
     "FLEURS Türkçe (tr_tr) [9] ve öğrencinin kendi topladığı kayıtlar. HuggingFace'teki "
     "resmî Common Voice depolarının veri içermemesi nedeniyle veri, erişilebilir bir "
     "topluluk aynasından alınmıştır.")
bullet("Google FLEURS Türkçe (tr_tr) [9]: Çok dilli okuma (read-speech) veri setinin Türkçe "
       "bölümü; train/validation/test dilimlerinden toplam yaklaşık 3.500 cümle, 16 kHz "
       "örnekleme, temiz transkript ve konuşmacı cinsiyet bilgisi içerir. Açık erişimli ve "
       "tekrarlanabilir olduğundan modelin genelleme yeteneği için ölçek sağlar; eğitimde "
       "yaklaşık 11 saatlik bir alt küme kullanılacaktır.")
bullet("Mozilla Common Voice Türkçe [15] (topluluk aynası): Farklı konuşmacı ve ortamlardan "
       "kısa cümleler; yaklaşık 20 saatlik, kalite filtreli (up_votes≥1, down_votes=0) "
       "20.700 klip. Kısa cümle yapısı nedeniyle kendi kayıtlarımızla uyumludur.")
bullet("Kendi kayıtlarımız: Üç konuşmacıdan (2 kadın, 1 erkek) toplam 200 klip; 40 ortak "
       "cümlenin temel (sessiz, yakın, normal hız) kayıtları, spk01 için gürültü/uzak/yavaş/"
       "hızlı koşulları ve spk03 için 20 görülmemiş cümle. 16 kHz mono WAV biçiminde; bu set, "
       "özgünlük bölümünün temelini oluşturur.")
para("Tüm sesler 16 kHz'e yeniden örneklenir, genlik normalize edilir ve sessiz bölgeler VAD "
     "ile kırpılır. Metinler küçük harfe dönüştürülür ve noktalama temizlenir; Türkçe "
     "alfabedeki 29 harf ile boşluktan oluşan bir karakter seti ve CTC boş (blank) etiketi "
     "tanımlanır. Değerlendirme konuşmacı bağımsız kurgulanır: spk01 temel kayıtları eğitimde, "
     "spk02 doğrulamada, spk03 testte kullanılır; spk03'ün 20 görülmemiş cümlesi içerik "
     "bağımsız test (test_unseen), koşul klipleri ise koşul testi (test_cond) için ayrılır. "
     "Açık veri (Common Voice ve FLEURS) eğitim kümesinde kullanılır.")

add_table(
    ["Veri seti", "İçerik", "Yaklaşık süre", "Kullanım amacı", "Seçilme nedeni"],
    [
        ["Common Voice TR [15]", "Kısa cümleler, çok konuşmacılı", "yaklaşık 20 saat (alt küme)",
         "Eğitim", "Kısa cümle uyumu, konuşmacı çeşitliliği"],
        ["FLEURS Türkçe (tr_tr) [9]", "Çok dilli okuma seti, transkriptli", "yaklaşık 11 saat (alt küme)",
         "Eğitim", "Açık erişim, temiz transkript, ölçek"],
        ["Kendi kayıtlarımız", "3 konuşmacı, 200 klip", "yaklaşık 15 dk",
         "Doğrulama + test", "Özgünlük, koşul ve konuşmacı karşılaştırması"],
    ],
    widths=[3.2, 4.0, 2.8, 3.0, 3.0],
    caption="Tablo 2. Kullanılması planlanan veri setleri.")

h(3, "1.1.3 Deneyler ve Performans Ölçüm Yöntemleri")
para("Önerilen yöntem aşağıdaki deneylerle sınanacaktır:")
bullet("Deney A – Öznitelik parametreleri: Mel kanal sayısı (40/64/80/128), pencere uzunluğu "
       "(20/25/30 ms), hop (10/15 ms) ve n_fft değerlerinin WER/CER üzerindeki etkisi "
       "incelenecektir.")
bullet("Deney B – Mimari karşılaştırması: Yalnız CNN+CTC, yalnız BiLSTM+CTC ve "
       "CNN-BiLSTM+CTC modelleri aynı veri üzerinde karşılaştırılacaktır.")
bullet("Deney C – Gürültü dayanıklılığı: Test setine farklı SNR düzeylerinde (20/10/5 dB) "
       "gürültü eklenerek başarım düşüşü ölçülecektir.")
bullet("Deney D – Konuşmacı/ortam etkisi: Kendi kayıtlarımızdaki farklı konuşmacı ve ortam "
       "koşulları ayrı ayrı değerlendirilecektir.")
para("Performans, sözcük hata oranı (Word Error Rate, WER) ve karakter hata oranı "
     "(Character Error Rate, CER) ile ölçülecektir: WER = (S + D + I) / N × 100 % ve "
     "CER = (S + D + I) / Nk × 100 %; burada S, D ve I sırasıyla ikame, silme ve ekleme "
     "sayılarını, N referans sözcük sayısını, Nk ise karakter sayısını gösterir. Eğitimde "
     "doğrulama kaybı izlenerek erken durdurma uygulanacak ve en iyi model test setinde "
     "değerlendirilecektir. Sonuçlar hem nicel (WER/CER tabloları) hem de nitel (hata "
     "örnekleri, karışan harf çiftleri) olarak raporlanacaktır.")
para("Ön doğrulama: Gerçekleştirilen yazılım hattında (i) beş örnekli aşırı öğrenme testinde "
     "CTC kaybı yaklaşık sıfıra inmiş ve CER = 0 elde edilmiş, (ii) elle yazılan STFT/Mel/log-Mel "
     "dönüşümü ile kütüphane çıktısı arasında korelasyon 1.0 bulunmuştur. Bu sonuçlar, önerilen "
     "sinyal işleme ve model hattının doğruluğunu desteklemektedir.")

h(2, "1.2 Yazılım Çözümü")
h(3, "1.2.1 Kullanım (Use-Case) Çizeneği")
para("Şekil 4, kullanıcı ile sistem arasındaki etkileşimi göstermektedir. Kullanıcı ses "
     "kaydı yükleyebilir veya kayıt alabilir; sistem sinyali ön işler, log-Mel özniteliklerini "
     "çıkarır, modeli eğitir, konuşmayı metne dönüştürür ve sonuçları değerlendirir. "
     "“Konuşmayı metne dönüştür” kullanım durumu, log-Mel öznitelik çıkarma adımını "
     "<<include>> ilişkisiyle içerir.")
add_figure(FIG1, 15.5, "Şekil 4. Ses-metin dönüştürme uygulamasının kullanım (use-case) çizeneği.")

h(3, "1.2.2 Yazılım Bileşen (Component) Çizeneği")
para("Şekil 5, önerilen yazılım mimarisini bileşenler düzeyinde göstermektedir. Akış; ses "
     "girişinden başlayarak ön işleme, log-Mel öznitelik çıkarma, CNN, BiLSTM ve CTC "
     "çözümleyici üzerinden metin çıktısına uzanır. Veri deposu, eğitim ve değerlendirme "
     "modülleri bu akışı beslemektedir.")
add_figure(FIG2, 16.0, "Şekil 5. Önerilen yazılımın bileşen (component) çizeneği.")
para("Gerçekleştirimde Python ekosistemi kullanılacaktır: PyTorch [12] (model ve eğitim), "
     "torchaudio, SciPy ve soundfile (ses okuma ve öznitelik çıkarma; literatürde yaygın librosa [13] ile aynı standart akış), NumPy (sinyal işleme), "
     "Matplotlib (spektrogram görselleştirme) ve pandas (deney sonuçlarının tablolanması). "
     "Eğitim GPU üzerinde yapılacak; modeller ve deney kayıtları sürüm kontrolüyle "
     "saklanacaktır.")

# ---------------------------------------------------------------- 2
h(1, "2. Özgünlük")
para("Projenin özgünlüğü, hazır bir modeli yalnızca çalıştırmaya değil; veri toplama, "
     "sinyal işleme parametrelerinin incelenmesi ve elde edilen sonuçların yorumlanmasına "
     "dayanır. Ödevde belirtilen özgünlük kriterleri aşağıda ayrı ayrı eşleştirilmiştir.")

h(2, "2.1 Geliştirilen Yöntemler ve Özgünlüğe Katkısı")
para("(a) Kendi kayıtlarımızın kullanımı: Proje kapsamında toplanacak kişisel ses veri seti, "
     "modele özgü bir veri kaynağı oluşturur ve modelin gerçek kullanım koşullarındaki "
     "davranışını gözlemlemeyi sağlar.")
para("(b) Farklı koşulların karşılaştırılması: Sessiz ve gürültülü ortam, farklı konuşmacılar, "
     "mikrofon mesafesi ve konuşma hızı gibi değişkenler sistematik olarak karşılaştırılarak "
     "modelin hangi koşullarda zayıfladığı ortaya konacaktır.")
para("(c) Log-Mel spektrogramının doğru elde edilmesi ve parametre etkisi: Örnekleme "
     "frekansı, pencereleme, hop uzunluğu, n_fft ve Mel kanal sayısı gibi parametrelerin "
     "spektrogram üzerindeki etkisi incelenecek; her parametre seti için WER/CER "
     "karşılaştırılacaktır. Şekil 6, bu gösterime bir örnek sunmaktadır.")
add_figure(FIG_REAL, 15.0, "Şekil 6. Gerçek bir kaydın (spk01, S01) dalga formu ve log-Mel "
           "spektrogramı (n_mels = 64, pencere = 25 ms, hop = 10 ms).")
para("(d) Sonuçların analizi ve yorumlanması: Model yalnızca çalıştırılmayacak; kayıp "
     "eğrileri, karışıklık örnekleri ve karışan Türkçe harf çiftleri (ör. ı/i, ş/s, ğ/g) "
     "incelenerek hataların kaynağı yorumlanacaktır.")
para("(e) Ses-metin dönüşümü ve değerlendirme: Eğitilen model, kendi kayıtlarımız üzerinde "
     "uçtan uca çalıştırılarak üretilen metinler referans metinlerle karşılaştırılacak ve "
     "WER/CER ile nicel olarak değerlendirilecektir.")
para("Bu adımların özgünlüğe katkısı Tablo 3'te özetlenmiştir.")

add_table(
    ["Özgünlük kriteri", "Uygulama", "Özgünlüğe katkısı"],
    [
        ["(a) Kendi kayıtları", "3 konuşmacı, 200 klip", "Özgün veri seti"],
        ["(b) Farklı koşullar", "Ortam, konuşmacı, mikrofon, hız", "Koşul duyarlılığı analizi"],
        ["(c) Log-Mel parametreleri", "n_mels, pencere, hop, n_fft taraması", "Sinyal işleme katkısı"],
        ["(d) Sonuç analizi", "WER/CER, hata örnekleri", "Yorumlama ve içgörü"],
        ["(e) Ses-metin dönüşümü", "Uçtan uca çıkarım + değerlendirme", "Bütünsel doğrulama"],
    ],
    widths=[4.2, 7.2, 4.6],
    caption="Tablo 3. Özgünlük kriterleri ve projeye katkıları.")

h(2, "2.2 Deneysel Sonuçlar")
para("Model önce yaklaşık 11 saatlik açık veri (FLEURS) ve kendi kayıtlarımızla sıfırdan "
     "eğitilmiş, ardından Common Voice TR (yaklaşık 20 saat) eklenerek oluşturulan yaklaşık 31 "
     "saatlik birleşik veriyle 3 epoch ince ayar yapılmıştır. Bu iki CNN-BiLSTM-CTC "
     "kontrol noktasının log-olasılık ortalamasıyla oluşturulan topluluk (ensemble) "
     "modeli, yaklaşık 24 bin cümlelik eğitim transkriptleriyle kurulan karakter n-gram "
     "dil modeli (order-6; alpha=0,5, beta=1,5, beam genişliği 20) ile çözülmüştür. "
     "Konuşmacı bağımsız test setinde (spk03) CER 0,088 ve WER 0,372; görülmemiş "
     "cümlelerden oluşan test_unseen setinde ise CER 0,121 ve WER 0,511 elde edilmiştir. "
     "Sonuçlar Tablo 4'te özetlenmiştir.")
add_table(
    ["Değerlendirme seti", "CER", "WER"],
    [
        ["test (spk03, konuşmacı bağımsız)", "0,088", "0,372"],
        ["test_unseen (görülmemiş cümleler)", "0,121", "0,511"],
        ["test_cond (koşul karşılaştırması)", "0,214", "0,602"],
    ],
    widths=[9.0, 2.5, 2.5],
    caption="Tablo 4. Deneysel sonuçlar (topluluk modeli, beam+LM: order-6, yaklaşık 24 bin cümle, alpha=0,5, beta=1,5).")
para("Tek kontrol noktası ve greedy çözümlemede test CER değeri yaklaşık 0,225 iken "
     "topluluk modeli ve ayarlanmış beam+LM ile 0,088'e düşmüştür. test cümleleri eğitim "
     "transkriptlerinde de yer aldığından dil modeli katkısı bu sette kısmen iyimserdir; "
     "içerik bağımsız test_unseen değeri (CER 0,121) en dürüst göstergedir. Gürültü "
     "dayanıklılığı deneyinde (test seti, greedy) CER, 20 dB'de 0,353; 10 dB'de 0,637; "
     "5 dB'de 0,775 olarak ölçülmüş ve SNR azaldıkça hata oranının beklendiği gibi "
     "arttığı gözlenmiştir.")

h(2, "2.3 Hazır Model (Whisper) ile Karşılaştırma")
para("Literatür düzeyindeki başarımı görmek ve önerilen yöntemin sınırlarını değerlendirmek "
     "için ön-eğitimli Whisper large-v3-turbo modeli aynı test kümelerinde çalıştırılmıştır "
     "(Tablo 5). Aynı normalizasyon ve metrikler kullanılmıştır. Whisper bu çalışmada "
     "yalnızca kıyas amacıyla kullanılmıştır.")
add_table(
    ["Test seti", "CNN-BiLSTM-CTC (topluluk)\n(CER / WER, birebir)", "Whisper large-v3-turbo\n(CER / WER, birebir)"],
    [
        ["test (spk03)", "0,088 / 0,372 (%22)", "0,005 / 0,012 (%98)"],
        ["test_unseen", "0,121 / 0,511 (%0)", "0,000 / 0,000 (%100)"],
        ["test_cond", "0,214 / 0,602 (%6)", "0,008 / 0,030 (%86)"],
    ],
    widths=[3.8, 6.2, 6.2],
    caption="Tablo 5. Hazır model (Whisper) ile önerilen CNN-BiLSTM-CTC modelinin karşılaştırması.")
para("Sonuçlar, ön-eğitimin ve büyük ölçekli verinin etkisini açıkça göstermektedir: Whisper "
     "görülmemiş cümlelerde dahi birebir cümle doğruluğunda %100'e ulaşırken, sıfırdan "
     "eğitilip yaklaşık 31 saatlik veriyle ince ayar yapılan ve iki kontrol noktasından "
     "topluluk hâline getirilen CNN-BiLSTM-CTC modeli %9–12 civarı karakter hatası "
     "vermektedir. Bu fark esas olarak ön-eğitimden kaynaklanmaktadır; ön-eğitimsiz ve "
     "küçük ölçekli eğitimin beklenen sınırıdır. Gelecek çalışmada ön-eğitim, daha fazla "
     "veri ve daha güçlü dil modeli ile bu açığın kapatılabileceği düşünülmektedir.")

# ---------------------------------------------------------------- 3
h(1, "3. Proje Takvimi")
h(2, "3.1 Kilometre Taşları ve Tarihler")
para("5 Ekim 2026'da verilen dönem projesi, Tablo 6'da verilen takvime göre yürütülmüş "
     "ve 17 Aralık 2026'da teslim edilmek üzere tamamlanmıştır; son teslim tarihi 21 "
     "Aralık 2026'dır. Her kilometre taşı ölçülebilir bir çıktı ile ilişkilendirilmiştir.")

add_table(
    ["Aşama", "Tarih aralığı", "Yapılacak iş", "Çıktı / kilometre taşı"],
    [
        ["1", "5–11 Ekim 2026", "Konu belirleme ve literatür taraması", "Problem tanımı, kaynak listesi"],
        ["2", "12–25 Ekim 2026", "ASR yöntemleri ve sinyal işleme altyapısı", "Yöntem seçimi (CNN-BiLSTM-CTC)"],
        ["3", "26 Ekim–8 Kasım 2026", "Veri seti araştırması ve DSP doğrulaması", "Veri planı, doğrulanmış log-Mel modülü"],
        ["4", "9–22 Kasım 2026", "Kendi ses kayıtlarının toplanması", "200 kliplik veri seti"],
        ["5", "23 Kasım–6 Aralık 2026", "Model eğitimi (FLEURS + kendi veri)", "İlk eğitilmiş model"],
        ["6", "7–13 Aralık 2026", "Common Voice, ince ayar ve topluluk", "Nihai model (ensemble)"],
        ["7", "14–15 Aralık 2026", "Deneyler, dil modeli ayarı ve Whisper kıyası", "WER/CER sonuçları"],
        ["8", "16 Aralık 2026", "Rapor yazımı ve düzeltmeler", "Rapor taslağı"],
        ["9", "17 Aralık 2026", "Son kontrol ve sisteme yükleme", "Teslim edilen rapor"],
    ],
    widths=[1.8, 4.4, 5.4, 4.4],
    caption="Tablo 6. Proje takvimi ve kilometre taşları.")

# ---------------------------------------------------------------- 4
h(1, "4. Referanslar")
refs = [
    "[1] A. Graves, S. Fernández, F. Gomez ve J. Schmidhuber, “Connectionist temporal "
    "classification: labelling unsegmented sequence data with recurrent neural networks,” "
    "Proc. ICML, 2006, ss. 369–376.",
    "[2] S. Hochreiter ve J. Schmidhuber, “Long short-term memory,” Neural Computation, "
    "c. 9, s. 8, ss. 1735–1780, 1997.",
    "[3] Y. LeCun, L. Bottou, Y. Bengio ve P. Haffner, “Gradient-based learning applied to "
    "document recognition,” Proceedings of the IEEE, c. 86, s. 11, ss. 2278–2324, 1998.",
    "[4] S. Davis ve P. Mermelstein, “Comparison of parametric representations for "
    "monosyllabic word recognition in continuously spoken sentences,” IEEE Trans. on "
    "Acoustics, Speech, and Signal Processing, c. 28, s. 4, ss. 357–366, 1980.",
    "[5] A. Vaswani vd., “Attention is all you need,” Advances in Neural Information "
    "Processing Systems (NeurIPS), 2017.",
    "[6] A. Gulati vd., “Conformer: Convolution-augmented transformer for speech "
    "recognition,” Proc. Interspeech, 2020.",
    "[7] A. Baevski, H. Zhou, A. Mohamed ve M. Auli, “wav2vec 2.0: A framework for "
    "self-supervised learning of speech representations,” NeurIPS, 2020.",
    "[8] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey ve I. Sutskever, “Robust "
    "speech recognition via large-scale weak supervision,” Proc. ICML, 2023.",
    "[9] Google Research, “FLEURS: Few-shot Learning Evaluation of Universal Representations "
    "of Speech,” https://huggingface.co/datasets/google/fleurs (erişim: Aralık 2026).",
    "[10] A. Hannun vd., “Deep Speech: Scaling up end-to-end speech recognition,” "
    "arXiv:1412.5567, 2014.",
    "[11] D. Amodei vd., “Deep Speech 2: End-to-end speech recognition in English and "
    "Mandarin,” Proc. ICML, 2016.",
    "[12] A. Paszke vd., “PyTorch: An imperative style, high-performance deep learning "
    "library,” NeurIPS, 2019.",
    "[13] B. McFee vd., “librosa: Audio and music signal analysis in Python,” Proc. SciPy, "
    "2015.",
    "[14] D. Povey vd., “The Kaldi speech recognition toolkit,” Proc. IEEE ASRU, 2011.",
    "[15] Mozilla, “Common Voice,” https://commonvoice.mozilla.org (erişim: Aralık 2026).",
]
for ref in refs:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.75)
    r = p.add_run(ref); set_font(r, 11)

# ---------------------------------------------------------------- Altbilgi: sayfa no
def add_page_number(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    f1 = OxmlElement('w:fldChar'); f1.set(qn('w:fldCharType'), 'begin')
    it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = 'PAGE'
    f2 = OxmlElement('w:fldChar'); f2.set(qn('w:fldCharType'), 'end')
    r._r.append(f1); r._r.append(it); r._r.append(f2)
    set_font(r, 10)

add_page_number(sec)

doc.save(OUT_DOCX)
print("Rapor kaydedildi:", OUT_DOCX)
