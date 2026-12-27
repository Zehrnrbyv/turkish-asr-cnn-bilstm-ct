# Kayıt Kılavuzu — 3 Konuşmacı (En Yüksek Puan Planı, 200 Klip)

- Temel cümleler: `data/sentence_list.txt` (S01–S40, herkes aynı)
- **Görülmemiş cümleler:** `data/sentence_list_ek.txt` (S41–S60, **yalnız spk03**)
- Plan: `data/kayit_plani.csv`
- Kişiye özel listeler: `data/lists/spk0X_kayit_listesi.txt`

## Görev dağılımı
| Konuşmacı | Cinsiyet | Kayıt | Klip |
|---|---|---|---|
| **spk01** | Kadın | 40 temel + 10 gürültü + 10 uzak + 10 yavaş + 10 hızlı | 80 |
| **spk02** | Erkek | 40 temel + 10 gürültü | 50 |
| **spk03** | Kadın | 40 temel + 10 gürültü + **20 farklı cümle** | 70 |

**Toplam 200 klip.**

## Bölmeler (otomatik)
- spk01 temel → `train`
- spk02 → `val`
- spk03 temel → `test` (konuşmacı bağımsız)
- spk03 görülmemiş cümleler → `test_unseen` (konuşmacı + içerik bağımsız)
- tüm gürültü + spk01 ek koşullar → `test_cond`

## Sıra
1. spk01: temel S01–S40 → gürültü S01–S10 → uzak S11–S20 → yavaş S21–S30 → hızlı S31–S40
2. spk02: temel S01–S40 → gürültü S01–S10
3. spk03: temel S01–S40 → gürültü S01–S10 → **farklı cümleler S41–S60**

## Koşullar
- **TEMEL:** sessiz oda, 15–20 cm, normal hız
- **GÜRÜLTÜ:** vantilatör/TV/pencere açık, normal hız
- **UZAK:** ~1 m
- **YAVAŞ / HIZLI:** sadece tempo
- **GÖRÜLMEMİŞ:** temel koşul, ama başka cümleler (S41–S60)

## Kurallar
Sessiz oda, 15–20 cm, biraz yüksek ses, kırpılma yok, cümle başı/sonu ~0.5 sn sessizlik,
cümleyi birebir oku, numara söyleme, hata olursa tekrar çek.

## Teslim
`data/raw/spk01/`, `data/raw/spk02/`, `data/raw/spk03/` klasörlerine sırayla atın
(mp4/m4a olur). Sonra `python build_manifest.py`.
