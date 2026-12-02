# Ön tasarım keşfi, vekil model, uzay daraltma ve çok sadakatli köprü: sonuçlar

Ön kayıt: [`kesif_onkayit.md`](kesif_onkayit.md), 2 Aralık 2026 12:16 +0300, ilk koşudan önce yazıldı. SHA-256
özeti [`kesif_onkayit.sha256`](kesif_onkayit.sha256) dosyasında (12:17:14 +0300). Bu belge yazılırken `sha256sum`
ile yeniden hesaplandı ve aynı çıktı. Ham kayıt [`kesif.json`](kesif.json) (oluşturma 12:46:07 +0300), test
koşularının çıktıları [`kesif_ilk_kosu.txt`](kesif_ilk_kosu.txt) ve [`kesif_kosu_2.txt`](kesif_kosu_2.txt).
§4'teki son eklemelerden sonra, aynı dört dosya CLI, API yüzeyi ve kütük testleriyle birlikte yeniden koşuldu:
[`kesif_kosu_3.txt`](kesif_kosu_3.txt) ("55 passed, 5 xfailed"). Tam test takımı koşulmadı.
Ölçülen kod, `bb78e79` (`main`) üstündeki commit edilmemiş çalışma ağacıdır; sonra `ff61a48` olarak commit edildi (dal `claude/surrogate-exploration`).

**Sonraki değişiklikler.** Kod bu ölçümden sonra değişti; ayrıntılar
[`kesif_saglamlik.md`](kesif_saglamlik.md)'de. `DesignSpace` ile `DesignVariable` `design_space` modülüne,
`Requirement` ve NROY hesapları `history_matching` modülüne taşındı. Üç kusur düzeltildi: L11'de aralık dışı ızgara
değeri, iyileştirme adımında başarı kesiminin uygulanmaması ve yanlış sınıflama olasılığının kuyrukta düzleşmesi.
Bu belgenin sayıları bugünkü kodla yeniden üretildi (2 Aralık 17:33,
[`kesif_yeniden_uretim.txt`](kesif_yeniden_uretim.txt)): süreler dışında hiçbir sayı değişmedi; kayda yalnız
`at_range_edge` alanı eklendi. Aşağıdaki test komutu bugün aynı dört dosyada daha çok test topluyor; dilimin güncel
test sayıları `kesif_saglamlik.md`'de.
Yeniden üretim depo kökünden yapılır; ölçüm yaklaşık iki dakika sürer:

```powershell
$env:PYTHONPATH = "src"; python docs/olcumler/kesif.py
```

```powershell
$env:PYTHONPATH = "src"; python -m pytest tests/toporlogy/test_surrogate.py tests/toporlogy/test_acquisition.py tests/toporlogy/test_exploration.py tests/toporlogy/test_exploration_runs.py
```

**Ortam.** Windows 11, 12 çekirdek (torch 6 iş parçacığı), Python 3.12.1, NumPy 2.2.6, SciPy 1.14.1,
torch 2.5.1+cu121 (hesaplar CPU'da).

## Özet

1. Ön kayıtlı 40 testin 35'i geçti, 5'i kaldı: S1, S7 (Branin), N2, C4, C6. Kalanlar eşik değiştirilmeden
   `xfail(strict=True)` yapıldı; ölçülen değerler test docstring'lerinde ve aşağıda (`kesif_kosu_2.txt`:
   "35 passed, 5 xfailed").
2. Vekil model ve edinim fonksiyonları ön kayıtlı doğruluk eşiklerini tuttu. Branin'de Q²_test 0,9997, Borehole'da
   (8-B) 0,9992. Eş-kriging, yalnız pahalı veriyle kurulan GP'nin RMSE'sini 26 kat düşürdü (0,195'e karşı 5,09).
   EGO, 5 tohumun ortancasında Branin minimumuna 0,0048 yaklaştı; aynı bütçeli maximin LHS'nin ortancası 1,017.
3. Kalan beş kontrol iki konuda toplanıyor. Birincisi küçük örneklemde vekilin kendi belirsizliğini yanlış
   tartması (S7, N2). İkincisi gizli kısıt sınırının yoklanması (C6). Ayrıntı §2'de.
4. Ön kayıt dışındaki MBB gösteriminde (§3), 30 ucuz ve 10 pahalı analizle hacim sınırının aralığı 0,25–0,60'tan
   0,367–0,380'e indi (yakın-optimal kutu). Doğrulanan en iyi tasarımın hacmi 0,3669, uyumu 296,8 (gereksinim
   ≤ 300). Ucuz analizlerin hiçbiri bu hacimde gereksinimi karşılamıyordu: ucuz analiz uyumu her eşte yukarı
   kaydırıyor ve köprü bunu düzeltti.

## 1. Kontrol durumu

| Kontrol | Konu | Durum |
|:---|:---|:---|
| S1 | gürültüsüz enterpolasyon | **FAIL**: hata çıktı aralığının 1,34e-6'sı (eşik 1e-6) |
| S2, S3 | kapalı biçimli LOO; REML gradyanı | PASS |
| S4a, S4b, S5, S6 | doğruluk, kapsama, gürültü tahmini | PASS (T1) |
| S7 | LOO RMSE / test RMSE | Branin **FAIL** (2,82); Borehole PASS (0,54) |
| S8a, S8b | eş-kriging RMSE ve ρ | PASS (T1) |
| S9 | reddedilen girdiler | PASS |
| A1–A6 | log-EI, olurluk, EGO, kısıtlı EGO, toplu seçim, hiperhacim | PASS |
| N1, N3, N4, N5 | daraltma, tarama, aday seçimi, makul olmayanlık formülü | PASS |
| N2 | ulaşılamaz gereksinim raporu | **FAIL**: rapor istisnasız ama `reachable = True` |
| C1, C2, C3, C5 | önbellek anahtarı, kod parmak izi, CLI uçtan uca, ret | PASS |
| C4 | iki sadakat sürücüsü | **FAIL**: üç koşuldan biri (en iyi doğrulanan %14 uzakta, eşik %5) |
| C6 | çöken analizden uzaklaşma | **FAIL**: çöken pay son dalgada 1/4, başlangıçta 4/16 |

Değeri `kesif.json`'dan yeniden hesaplanan kontroller (T1; tablolar `datawiz` `tablo.denetle` ile denetlendi,
0 bulgu). Kalan kontrollerin değeri testlerin içinde; geçtikleri `kesif_kosu_2.txt`'den okunur.

| kontrol | eşik (ön kayıt) | ölçülen | sonuç |
|:---|:---|:---|:---|
| S4a | Q²_test ≥ 0,97 | 0,9997 | geçti |
| S4b | Q²_test ≥ 0,98 | 0,9992 | geçti |
| S5 | ±1,96 içi pay ≥ 0,80 | 1,000 | geçti |
| S6 | oran ∈ [0,4; 2,5] | 0,970 | geçti |
| S7 Branin | LOO/test ∈ [0,5; 2] | 2,82 | KALDI |
| S7 Borehole | LOO/test ∈ [0,5; 2] | 0,54 | geçti |
| S8a | oran ≤ 0,25 | 0,038 | geçti |
| S8b | ρ ∈ [1,8; 2,2] | 1,996 | geçti |
| A3 | tohum 0 farkı ≤ 0,05 | 0,0115 | geçti |
| A3 | EGO ortanca < LHS ortanca | 0,0048 < 1,017 | geçti |
| A4 | fark / aralık ≤ 0,02 | 1,1e-06 | geçti |
| A6c | QMC ile MC farkı ≤ 4 SH | 0,74 SH | geçti |
| N1 | kalan pay ≥ 0,99 | 1,000 | geçti |
| N1 | NROY ≤ 2 × gerçek | 0,343 ≤ 0,655 | geçti |
| N3 | etkisiz ST ≤ 0,01 | en büyük 3,2e-06 | geçti |
| N3 | etkili ST ≥ 0,1 | x1 0,849 · x2 0,150 | geçti |

## 2. Kalan kontroller ve tanı

Değerler `kesif_ilk_kosu.txt`'deki assert satırlarından ve xfail gerekçelerinden alındı.

- **S1.** Gürültüsüz veride en büyük enterpolasyon hatası 2,72e-6, çıktı aralığı 2,03; oran 1,34e-6, eşik 1e-6.
  Neden: 1e-10 enterpolasyon nugget'ı ve R matrisinin koşullanması. Tasarımda hata payı ihmal edilir, ama eşik ön
  kayıtlı olduğu için kontrol kaldı sayılır. Çözüm yolu: koşullanmaya göre ölçeklenen eşik ya da uyarlamalı
  jitter, yeni ön kayıtla.
- **S7 (Branin).** 30 noktada LOO RMSE 2,28, test RMSE 0,81; oran 2,82. LOO, seyrek tasarımda kenar noktalarını
  dışarıda bırakınca kötümser kalıyor. Borehole'da (80 nokta) oran 0,54 ve kontrol geçti. Sonuç: küçük
  tasarımda raporlanan LOO Q² gerçek doğruluğu küçümseyebilir. Güvenlik yönünde bir hata, ama raporlanan
  "güvenilirlik" etiketi buna dayandığı için not edildi.
- **N2.** Gereksinim minimumun 10 altındayken 20 analizden sonra uzayın %0,38'i hâlâ elenmedi. Minimumlar
  yakınında vekilin standart sapması yaklaşık 3,3; makul olmayanlık 3'ün altında kalıyor. Sürücü istisna
  vermiyor, ama `reachable = True` diyor. Yani ulaşılamazlık 20 analizle kanıtlanamadı. Çözüm yolu: en az makul
  olmayan noktayı yoklayan dalga kuralı (kısmen `probe` olarak var) ya da daha büyük bütçe.
- **C4.** En iyi doğrulanan tasarım 0,4556, kısıtlı optimum 0,3985. Fark 0,057, optimumun %14'ü, f aralığının
  ise %0,02'si. Eşik "optimumun %5'i" sıfıra yakın bir optimumda çok dar kalıyor. Öteki iki koşul tuttu: pahalı
  analiz sayısı ≤ bütçe, doğrulanan adayların ≥ %60'ı olurlu.
- **C6.** Çöken pay son dalgada 1/4, başlangıç tasarımında 4/16, yani azalmadı. Sonraki çöken noktalar sınır
  yoklamaları (x₁ = 6,02 ve 6,26; çökme x₁ > 6'da). Başarı modeli P ≥ 0,5 eşiğiyle sınırın hemen ötesini hâlâ
  makul görüyor. Post hoc eklenen başarı kesimi (§4) bu sonucu değiştirmedi. Çözüm yolu: sınır payı (daha sıkı
  eşik), yeni ön kayıtla.

## 3. MBB gösterimi (ön kayıt dışı)

Kurulum: `examples/mbb2d.yaml` (60 × 20). İki değişken: hacim sınırı `constraints.0.upper` 0,25–0,60 ve filtre
yarıçapı `chain.0.rmin` 1,2–3,5. Amaç hacmi en aza indirmek, gereksinim uyum ≤ 300. Ucuz analiz
`run.max_iter=25`, pahalı analiz varsayılan ayarlar (300 iterasyon, tol 0,01). Bütçe 30 ucuz + 10 pahalı (7 köprü,
3 aday doğrulaması), tohum 0, geçici önbellek. Uyum eşiği 300, betikten önce yapılan iki pahalı yoklamaya göre
seçildi: hacim 0,3'te 445,5, hacim 0,5'te 219,75.

Koşular (`kesif.json` → `part2_mbb_demonstration`): 40 analiz, 0 çöken, 0 önbellekten. 30 ucuz analiz toplam
30,7 s sürdü (ortanca 0,98 s). 10 pahalı analiz toplam 48,7 s sürdü (ortanca 4,1 s, 78 ile 257 iterasyon). Duvar
saati 95,7 s; farkın çoğu GP kurulumu. Ucuz analizlerin hepsi "not converged" durumunda; bu, 25 iterasyonda
beklenen bir sonuç ve raporda sayılır.

**Daralma** (T2). Dalga satırındaki uzay payı, o dalganın seçiminden önceki veriyle hesaplanır. Son satırlar
eş-kriging vekiliyle hesaplanır.

| aşama | vekilin verisi | uzay payı | hacim üst sınırı | rmin |
|:---|:---|:---|:---|:---|
| 1 | 18 ucuz | %56,6 | 0,303 – 0,600 | 1,20 – 3,50 |
| 2 | 22 ucuz | %52,7 | 0,375 – 0,600 | 1,20 – 3,50 |
| 3 | 26 ucuz | %52,1 | 0,376 – 0,600 | 1,20 – 3,50 |
| son | 30 ucuz + 7 pahalı | %55,4 | 0,367 – 0,600 | 1,20 – 3,50 |
| yakın-optimal | 30 ucuz + 7 pahalı | %0,2 | 0,367 – 0,380 | 1,20 – 1,37 |

`tablo.denetle` burada iki BİLGİ satırı verdi ("aşama" ve "vekilin verisi" alfabetik sıralı). Satırlar aşama
sırasında olduğu için sıra değiştirilmedi.

- Elenmeyen bölge yalnız hacim yönünde daraldı. Uyum ≤ 300 gereksinimi hacim sınırını 0,367'nin üstüne itiyor;
  rmin bu ölçekte hiçbir aralığı elemiyor. Son satırda pay %52,1'den %55,4'e çıktı: pahalı (yakınsamış) analiz
  her köprü eşinde ucuzdan düşük uyum verdiği için daha çok tasarım gereksinimi karşılıyor görünüyor.
- Yakın-optimal kutu, verilen aralıkların %3,8'i × %7,3'ü (0,0132 / 0,35 ve 0,168 / 2,3).

**Adaylar** (T3, pahalı analizle koşuldu).

| # | hacim sınırı | rmin | tahmini uyum | hesaplanan uyum | z | hacim | iterasyon |
|:---|:---|:---|---:|:---|:---|:---|:---|
| 1 | 0,3669 | 1,200 | 298,20 ± 0,35 | 296,8 | -3,99 | 0,3669 | 80 |
| 2 | 0,3801 | 1,368 | 298,70 ± 1,92 | 296,0 | -1,36 | 0,3800 | 119 |
| 3 | 0,3786 | 1,256 | 291,80 ± 0,74 | 291,8 | -0,08 | 0,3786 | 102 |

Gözlemler:

1. **Köprü ucuz analizin yanlılığını düzeltti.** Yedi köprü eşinin hepsinde 25 iterasyonluk uyum, yakınsamış
   uyumdan 5,2 ile 21,8 arasında yüksek. Ucuz analizlerden 13'ü gereksinimi karşıladı; bunların en küçük hacmi
   0,3727. Doğrulanan en iyi tasarım 0,3669 hacimde uyum 296,8 verdi, yani bu noktaya yalnız ucuz analizle
   ulaşılmazdı. ρ hacim için 1,000, uyum için 1,001: fark çarpımsal değil, toplamsal δ terimi tarafından taşınıyor.
2. **Vekil bir adayda kendinden fazla emindi.** Aday 1'de hesaplanan uyum, tahminden 3,99 standart sapma
   uzakta. Hata bu kez güvenli yönde (hesaplanan değer daha düşük), ama 4σ'luk bir ıska. CLI bu durumda uyarı
   satırı basar (`surrogate_miss`). Köprü tanılamasındaki Q² değerleri (hacim 0,99999, uyum 0,967) yalnız 7
   noktalık LOO'dan geliyor.
3. **Duyarlılık.** Hacim neredeyse yalnız hacim sınırına bağlı (toplam Sobol 1,000; rmin 1,4e-7). Uyumda hacim
   sınırının toplam indeksi 0,907, rmin'inki 0,195. Bunlar vekil ortalamasının indeksleridir, analizin değil.
4. **Yakın-optimal bölge rmin'in alt sınırına dayanıyor** (birim koordinatta 0–0,073). En iyi tasarım verilen
   aralığın dışında olabilir. Bu gözlemden sonra raporlara `at_range_edge` alanı ve CLI uyarısı eklendi (§4).
   Bu alan `kesif.json`'da yok; değer, oradaki `near_optimal_box`'tan hesaplandı. Bugünkü kodla yeniden
   üretilen kayıtta alan var ve aynı sonucu veriyor: `chain.0.rmin`, alt sınır (`kesif_yeniden_uretim.txt`). Ancak rmin'i 1,2'nin altına
   indirmek filtreyi bir eleman boyutunun altına çeker ve dama tahtası desenine yol açabilir. Uyarı, aralığı
   genişletme önerisidir; mühendislik kararı kullanıcıdadır.
5. **Maliyet.** Aynı 40 analiz pahalı ayarla koşulsaydı yaklaşık 40 × 4,1 s ≈ 165 s sürerdi. Bu sayı ortanca
   süreden yapılan bir tahmin; koşulmadı. Ölçülen analiz süresi 79,4 s.

## 4. Sapmalar ve post hoc kararlar

- **Başarı kesimi (post hoc).** İlk test koşusundan sonra eklendi. Gizli kısıt modeli varken, dalga seçiminde
  P(başarı) < 0,5 olan havuz noktaları yeni koşu adayı olmaktan çıkarılır. Kesilen pay dalga kaydına
  `success_cut` olarak yazılır (`exploration.py`, `_Explorer.wave`). C6 sonucu değişmedi.
- **Ön kayıttan sonra, ilk test koşusundan önce** yapılan geliştirme değişiklikleri:
  - Yakın-optimal tolerans `max(|en iyi|, gözlenen amacın std'si)` ile ölçekleniyor. Az nokta kalırsa
    gevşetilmiş yedek devreye giriyor (`near_optimal_relaxed`).
  - Sürekli değişkenler aralığın 1/10 000'ine yuvarlanıyor (`RESOLUTION`).
  - Yeni nokta, var olanlara birim koordinatta 0,01'den yakın olamıyor (`MIN_SEPARATION`).
- **Geliştirme duman koşuları** ön kayıttan sonra ve testlerden önce koşuldu. Kayıt dosyası yok; sayılar bu
  oturumun konsol çıktısından doğrulandı.
  - Branin GP: Q²_test 0,9987, kapsama 1,0.
  - Forrester eş-kriging: ρ 1,9956; RMSE 0,195'e karşı 5,09.
  - N1 benzeri koşu: NROY 0,343, gerçek kabul payı 0,327, kalan pay 1,0.
  - Bir iki sadakatli duman koşusu daha yapıldı; sayısı dökümde bulunamadı.
- **`kesif.json`'dan sonra eklenenler.** Bunlar ölçülen sayıları değiştirmez:
  - `region["at_range_edge"]` alanı ve CLI uyarısı. Bunları sınayan, ön kayıtta olmayan bir test var:
    `test_range_edge_is_flagged_only_where_the_range_cuts_the_region`.
  - CLI'de koşu sayacı `[i/toplam]` biçiminde yazılıyor.
  - Ulaşılamaz sonuçta "closest … seen" satırı basılıyor.
  - Her vekil kurulumundan ve Sobol taramasından önce `callback`'e bir `{"stage": …}` bildirimi gidiyor; CLI
    bunu "fitting the surrogates on N runs ..." satırı olarak basıyor. Gerekçe: zaman damgalı bir CLI koşusunda
    son koşudan sonra 1,0 s, köprüde yaklaşık 1,5 s çıktısız bekleme ölçüldü. Bildirim dalga kaydına girmez.

## 5. Sınırlamalar

- Ön kayıt §6'da kapsam dışı bırakılanlar:
  - ≥ 3 amaç ve kategorik değişkenler.
  - Yerel olmayan çekirdekler ve d > 15 (KPLS / SAASBO yok).
  - Paralel yürütme: toplu seçim var, ama analizler sıralı koşuluyor.
  - Eş-kriging'de ρ belirsizliğinin tahmin varyansına katkısı.
- Önbellek `same-code` politikasında kaynak ağacının özetine bağlı, bu yüzden herhangi bir kaynak dosyası
  değişince her analiz yeniden koşulur. Bu oturumda `cli.py` düzenlendikten sonra aynı keşif 10 analizi yeniden
  koştu. Eski sonuçları bilerek kullanmak için `--reuse-any-code` var; böyle sonuçlar raporda ayrıca sayılır.
- N2 ve C6'nın gösterdiği zayıflıklar açık: küçük bütçede ulaşılamazlık kanıtlanamayabilir ve gizli kısıt
  sınırı birkaç kez yoklanabilir.
- MBB gösterimi tek bir problem, tek bir tohum ve 60 × 20 ağdır. Genelleme iddiası taşımaz.
