# Ön kayıt: keşif diliminin sağlamlaştırılması (testler, modülerlik, kaynakça)

Görev: kullanıcının 2 Aralık 2026 isteği: "temel testleri çok daha sağlam yap; hiçbir yerden su sızmasın; her
fonksiyon düzgün yazılsın, modülerlik zirveye ulaşsın; atıflar ve kaynakçalar". Kapsam:
- bir önceki turda eklenen keşif dilimi (`optimization.surrogate`, `optimization.acquisition`,
  `optimization.exploration`, `execution.exploration_runs`, CLI `explore`);
- bu dilimin testleri;
- dilimin kaynakları.

Deponun öteki kısımları kapsam dışı. Dal `claude/surrogate-exploration`, taban `ff61a48`.

Yazıldı: 2026-12-02, aşağıdaki kod değişikliklerinin ve yeni testlerin hiçbirinden önce. Değişiklikten önce iki çapa
alındı:
- **Kapsama.** Dört modülde dal kapsaması %83: 1226 deyimin 159'u ve 364 dalın 87'si kısmen ya da hiç
  çalışmıyor. Kayıt `coverage run --branch` ile alındı, raporu §6'da adı geçen sonuç belgesine kopyalanır.
- **Altın çıktılar.** Belirlenimci 9 durum çalıştırıldı (GP, doğrusal trendli SE çekirdekli GP, eş-kriging, log-EI,
  EHVI, çeşitli seçim, tek sadakat, iki sadakat, çöken analiz, iki amaç, bant gereksinimi). Bütün sayıları
  `kesif_saglamlik_altin_once.json` olarak saklandı (betik: `kesif_saglamlik_altin.py`; kapsama raporu: `kesif_saglamlik_kapsama_once.txt`).

Kurallar önceki ön kayıtla aynı. Tutmayan kontrol gevşetilmez: test strict xfail olarak kalır. Sonradan eklenen
kontrol "post hoc" etiketlenir. Bu dosya ilk koşudan sonra değiştirilmez; SHA-256 özeti
`kesif_saglamlik_onkayit.sha256` dosyasındadır.

## 1. Kaynaklar (bu ön kayıttan önce okunanlar)

Kayıt düzeyi: [`kesif_kaynaklar.py`](kesif_kaynaklar.py), 18 DOI için Crossref kaydını çekti. 18'inin de başlığı
beklenen sözcükleri içeriyor; çıktı `kesif_kaynaklar.json`.

İçerik düzeyi (metni bu oturumda okundu):
- Rasmussen & Williams (2006), GPML: eşitlik 4.17 (Matérn ν = 5/2) ve eşitlik 5.12 (LOO ortalaması ve varyansı,
  sıfır ortalamalı GP). Kaynak: gaussianprocess.org/gpml, bölüm 4 ve 5 PDF.
- Ament vd. (2023), arXiv 2310.20708v2, eşitlik 9: üç dallı `log_h`.
- Le Gratiet (2013), arXiv 1210.0686v3:
  - eşitlik 1–3 (AR(1) modeli) ve eşitlik 9–12 (özyinelemeli ortalama ve varyans);
  - iç içe tasarımın "gerekli değil ama tahmini kolaylaştırır" olduğu.
- Ginsbourger, Le Riche, Carraro (2008/2010), HAL hal-00260579, eşitlik 23: Kriging inananı.
- Surjanovic & Bingham, SFU Virtual Library of Simulation Experiments: Branin, Borehole, Forrester 2008 ve
  alt sadakat sürümü (R kodu sayfaları).

Bulgu: SFU'ya göre Forrester alt sadakat fonksiyonu A·f + B(x − 0,5) − C, varsayılan A = 0,5, B = 10, C = −5, yani
sabit +5. S8'in fonksiyonu sabiti −5 alıyor. S8 geçerli bir eş-kriging testi olarak kalır, ama "Forrester"
etiketi tam doğru değil. Kaynak sabitleriyle yeni bir kontrol eklenir (H8).

Yalnız kayıt düzeyinde kalanlar: Jones 1998, Schonlau 1998, Dubrule 1983, Harville 1977, Kennedy & O'Hagan 2000,
Le Gratiet & Garnier 2014, Loeppky 2009, Pukelsheim 1994, Vernon 2010, Emmerich 2006, Morris & Mitchell 1995,
Saltelli 2010, Zitzler & Thiele 1999, Forrester 2008 (kitap), Morris vd. 1993, Stein 1999, Roustant 2012. Bunlar
hakkındaki içerik cümleleri kaynakçada [H] (doğrulanmadı) etiketi taşır.

## 2. Okuyarak bulunan sızıntılar ve düzeltme planı

| # | Yer | Sızıntı | Düzeltme |
|:--|:---|:---|:---|
| L1 | `GaussianProcess.fit` | bütün y aynıysa REML log(0) üretir; "pozitif tanımlı değil" diye yanıltıcı hatayla çöker. Sürücüde `--require max_violation<=1e-3` ve hep 0 çıktısı bunu tetikler | sabit veri: sabit ortalama, sd 0, LOO artıkları 0 ve Q² = 1 olan model |
| L2 | `explore` | başarılı analiz sayısı d + 3'e ulaşmadan bütçe biterse, son GP kurulumu ham `ValueError` fırlatır ve yapılan koşuların kaydı kaybolur | `final["stopped"]` nedeni ile sonuç döner; CLI kaydı yazar, çıkış 1 |
| L3 | `explore` (köprü) | pahalı köprü koşularından 4'ten azı başarılıysa eş-kriging kurulumu ham hata verir | aynı biçimde `stopped` |
| L4 | `explore` | geçersiz `kernel`, `n_starts < 1`, `near_optimal <= 0`, `min_separation` ∉ [0, 1), `high_budget < 0`, sonsuz `cutoff`, tekrarlanan amaç çıktısı ancak analizler koşulduktan sonra ya da hiç yakalanmıyor | analizden önce `ValueError` |
| L5 | doğrulama satırı | tahmin sd = 0 ve hata 0 iken z = ∞ | z = 0 (hata 0), ±∞ (hata ≠ 0) |
| L6 | `log_probability_of_feasibility` | NaN `upper` ya da NaN `sd` sessizce NaN üretir | `ValueError` |
| L7 | hiperhacim fonksiyonları, EHVI | NaN girdi ve (2,) olmayan `ref` denetlenmiyor; EHVI, iyileşme kodunu kopyalıyor | doğrulama; EHVI `hypervolume_improvement_2d`'yi kullanır |
| L8 | `GaussianProcess.fit` | `cls.__new__` ile yarım nesne kuruluyor; doğrulama `__init__` ile `fit` arasında tekrarlanıyor | tek bir veri hazırlama fonksiyonu |
| L9 | `exploration.py` | 888 satır; uzay, gereksinim istatistiği, kayıt ve sürücü tek dosyada; `_Explorer` her işi yapıyor; iki amaçlı Pareto ayıklaması `acquisition.pareto_front_2d`'nin kopyası | §3 |
| L10 | `ExplorationResult` | evaluator dönüşü eşleme değilse `AttributeError` | açık `RuntimeError` |

## 3. Modül planı

- `optimization/design_space.py` (yeni): `DesignVariable`, `DesignSpace`, `select_diverse`, `VARIABLE_KINDS`,
  `RESOLUTION`, `MIN_SEPARATION`.
- `optimization/history_matching.py` (yeni): `Requirement`, `implausibility`, `log_probability_met` (eski özel
  `_log_pof`), `misclassification_probability`, `DEFAULT_CUTOFF`, bölge özetleri (kutu, kutu payı, aralık kenarı).
- `optimization/exploration.py`: `Objective`, `ExplorationRun`, `ExplorationResult`, `explore`, sürücü. `_Explorer`
  puanlama, bölge ve doğrulama işlerini saf fonksiyonlara bırakır.
- `acquisition.pareto_mask_2d` (yeni): Pareto ayıklamasının tek uygulaması.

Taşınan adların her kullanımı (src, testler, `docs/olcumler/kesif.py`, README) yeni modülden içe aktarılır. Eski
yolda takma ad bırakılmaz; API anlık görüntüsü bilerek yeniden yazılır.

## 4. Kontroller

| # | Kontrol | Eşik |
|:--|:---|:---|
| R0 | Yeniden yapılandırma eşdeğerliği: aynı altın betik değişiklikten sonra koşulur | ayrık alanlar (rol, durum, dalga, birim nokta, aday değerleri) birebir aynı; her sayı göreli 1e-9 + mutlak 1e-12 içinde. İstisna yalnız L1 ve L5'in değiştirdiği alanlar; altın durumlarda bunlar yoksa istisna boştur |
| K1 | Dal kapsaması: `design_space`, `history_matching`, `surrogate`, `acquisition`, `exploration`, `exploration_runs` | `coverage run --branch` ile dilimin testleri altında %100; `pragma: no cover` yok |
| M1 | El yapımı mutasyon: §5'teki 24 mutantın her biri kaynağın geçici bir kopyasına uygulanır ve dilimin hızlı testleri koşulur | her mutant en az bir testin kalmasına yol açar (24/24 öldürülür) |
| H1 | `DesignVariable` özellikleri (hypothesis, derandomize, 300 örnek): değer aralıkta; `value(unit(value(u))) == value(u)`; tamsayı değişken tamsayı; sürekli doğrusal değişken lower + k·(aralık/RESOLUTION) ızgarasında | tam |
| H2 | `select_diverse`: indisler farklı; her yeni seçim, seçilmişlere en küçük uzaklığı en büyük olan noktadır (kaba kuvvetle karşılaştırma) | tam |
| H3 | `pareto_front_2d`, `hypervolume_2d`: rastgele cepheler, bağımsız kaba kuvvet hiperhacim (koordinat sıkıştırmalı hücre toplamı) | göreli 1e-12; döndürülen her nokta baskılanmamış, döndürülmeyen her nokta baskılanmış ya da yinelenmiş |
| H4 | `hypervolume_improvement_2d` = HV(cephe ∪ y) − HV(cephe) | mutlak 1e-12 |
| H5 | `log_h` (log-EI'nin çekirdeği), mpmath 50 basamak: z ∈ [−1e6, 50], 2000 log aralıklı nokta + dal sınırları −1 ve −1e3'ün iki yanı | log h'de mutlak hata ≤ 1e-9 |
| H6 | EI, μ'de azalan, sd'de artan (rastgele çiftler) | tam (eşitlik dahil değil, ≥) |
| H7 | Makul olmayanlık: formülle eşit; çıktılar, sınırlar, sd ve δ birlikte a > 0 ile ölçeklenip b kadar kaydırılınca değişmez; sd artınca artmaz | göreli 1e-12 |
| H8 | Eş-kriging, SFU/Forrester sabitleri (A = 0,5, B = 10, C = −5), 11 ucuz + 4 pahalı, S8 ile aynı nokta ve test ızgarası | RMSE ≤ 0,25 × yalnız pahalı RMSE; ρ̂ ∈ [1,8; 2,2] |
| H9 | GP değişmezlikleri: (a) eğitim sırası permütasyonu; (b) y → a·y + b (a ≠ 0): ortalama → a·m + b, sd → abs(a)·sd; (c) girdiler ve sınırlar birlikte afin dönüşüm | göreli 1e-9 (fit dahil) |
| H10 | `condition()`, birleşik veriyle `with_hyperparameters` kurmaya eşit | göreli 1e-10 |
| H11 | Kapalı biçimli LOO, özel (custom) trendle n kez yeniden kurmaya eşit | göreli 1e-8 |
| H12 | `noise="none"` eş-kriging, pahalı eğitim noktalarında y_hi'yi verir | çıktı aralığının 1e-6'sı |
| F1 | Hata enjeksiyonu, vekil: NaN/Inf X ya da y, yanlış şekil, ters sınır, sınır dışı eğitim noktası, bilinmeyen çekirdek/trend, `custom` olmadan F, F'siz `custom`, negatif gürültü, `n_starts < 1` | `ValueError`, mesaj suçluyu adlandırır |
| F2 | Hata enjeksiyonu, edinim: NaN μ/sd/üst sınır/best/ref, yanlış şekil, 2'nin kuvveti olmayan n | `ValueError` |
| F3 | Hata enjeksiyonu, uzay ve hedefler: boş ad, bilinmeyen tür, ters/sonsuz aralık, pozitif olmayan log aralığı, tamsayı olmayan tamsayı sınırı, tekrarlanan değişken adı, sınırsız gereksinim, lower > upper, negatif δ, bilinmeyen yön | `ValueError` |
| F4 | `explore` L4 girdileriyle | `ValueError`; evaluator hiç çağrılmaz (sayaç 0) |
| F5 | Evaluator sözleşmesi: yanlış sayıda dönüş; eşleme olmayan dönüş | `RuntimeError`, mesaj evaluator'ü adlandırır |
| L1t | Sabit çıktı: `fit` başarılı, tahmin sabit, sd ≤ 1e-12·(1 + sabitin mutlak değeri), Q² = 1. `explore` hep 0 olan bir gereksinim çıktısıyla tamamlanır | tam |
| L2t | Bütçe d + 3 başarılı analize yetmez | `explore` istisnasız döner; `final["stopped"]` dolu, bütün analizler kayıtta; CLI çıkış 1 ve `exploration.json` yazılır |
| L3t | Köprüde 4'ten az başarılı pahalı analiz | aynı |
| L5t | sd = 0 ve hata 0 | z = 0 |
| D1 | Kaynakça bütünlüğü: dilim modüllerinin docstring'lerindeki her `[Anahtar]` atfı `kesif_kaynakca.md`'de var; kaynakçadaki her DOI `kesif_kaynaklar.json`'da başlığı eşleşmiş kayıtla duruyor | tam |

## 5. Mutantlar (anlamları; uygulama metni sonuç belgesinde)

1. Matérn 5/2'de r² katsayısı 5/3 → 5/4.
2. Kare üstel çekirdek exp(−r²/2) → exp(−r²).
3. REML log σ² teriminde (n − p) → n.
4. LOO artığı (Qy)ᵢ/Qᵢᵢ → (Qy)ᵢ.
5. LOO varyansı σ²/Qᵢᵢ → σ²·Qᵢᵢ.
6. Tahmin varyansından trend terimi çıkarılır.
7. Eş-kriging varyansı ρ²s²_alt → ρ·s²_alt.
8. ρ̂ ölçek dönüşümü olmadan (standart koordinattaki β₁).
9. `log_h` orta dalında 0,5·z·erfcx → z·erfcx.
10. `log_h` asimptotik dalında −3/z² → +3/z².
11. Olurluk olasılığında (u − μ)/s → (μ − u)/s.
12. Hiperhacim iyileşmesinde genişlik max(lo, y₁) → lo.
13. Makul olmayanlık paydasından δ çıkarılır.
14. Makul olmayanlıkta alt sınır aşımı (lower − μ) → (μ − lower).
15. Yanlış sınıflama olasılığı min(p, 1 − p) → p.
16. Tamsayı değişkende floor → round.
17. Sürekli ızgara adımı aralık/RESOLUTION → aralık/(RESOLUTION + 1).
18. `select_diverse`'te argmax → argmin.
19. Kriging inananı tahmin ortalaması yerine ortalama + sd ile koşullar.
20. Yapılandırma özeti `name` alanını dışarıda bırakmaz.
21. NROY kesimi I ≤ cutoff → I ≤ cutoff/3.
22. Yakın-optimal tolerans max(|best|, std) → |best|.
23. Aralık kenarı payı `lo ≤ margin` → `lo < 0`.
24. Gizli kısıt eşiği log 0,5 → log 0,05.

## 6. Kayıt

Sonuçlar `kesif_saglamlik.md` dosyasına yazılır, ham çıktılar aynı adlı `.json` ve `.txt` dosyalarına. Kaynakça
`kesif_kaynakca.md` dosyasında.
