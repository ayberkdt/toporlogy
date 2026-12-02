# Keşif diliminin sağlamlaştırılması: sonuçlar

Ön kayıt: [`kesif_saglamlik_onkayit.md`](kesif_saglamlik_onkayit.md) (SHA-256 `8c1367…5da3`, 2026-12-02 15:19'da
yeniden hesaplandı, değişmemiş). Dal `claude/surrogate-exploration`, taban `ff61a48`. Kaynakça:
[`kesif_kaynakca.md`](kesif_kaynakca.md). Ham kayıtlar bu klasörde, adları aşağıda geçiyor; tablolar
[`kesif_saglamlik_rapor.py`](kesif_saglamlik_rapor.py) ile kayıtlardan üretildi (`kesif_saglamlik.txt`,
`kesif_saglamlik.json`; datawiz `tablo.denetle`: 0 HATA, 2 BİLGİ, ikisi de bütün değerleri aynı olan sütundan).

## Özet

- Dilimin testleri 41'den 259'a çıktı: altı dilim dosyasında 233, D1 kaynakça testinde 26 (toplanan test, parametreler
  dahil; `ff61a48`'in dört test dosyası ile bu çalışma ağacı, `pytest --collect-only`). Hızlı küme (altı dosya):
  223 geçti, 10 strict xfail.
- **R0** geçti: 9 altın durumun 1135 sayısının hepsi bit bit aynı, 701 ayrık değer aynı
  ([`kesif_saglamlik_r0.txt`](kesif_saglamlik_r0.txt); son koşu 16:37, bütün kaynak değişikliklerinden sonra).
- **K1** ilk ölçümde tutmadı (%97,7). POST HOC testlerle dal kapsaması %100, `pragma: no cover` yok; son ölçüm
  17:06, yalnız altı dilim test dosyasıyla.
- **M1** ilk koşuda tutmadı (20/24; öldürmelerin 4'ü geçen bir strict xfail'den). POST HOC testlerle 24/24;
  strict xfail'ler çıkarılınca da 24/24 (16:49 ve 17:01, bütün kaynak değişikliklerinden sonra).
- Okuyarak ya da testle üç gerçek kusur bulundu, üçü de düzeltildi: L11'de aralık dışı ızgara değeri, iyileştirme
  adımında başarı kesiminin uygulanmaması ve yanlış sınıflama olasılığının kuyrukta düzleşmesi.
- Modülerlik (POST HOC): dilimde karmaşıklığı 10'u aşan fonksiyon kalmadı (tabanda 3; şimdi en büyük 9), içe
  aktarma döngüsü yok ([`kesif_moduler.txt`](kesif_moduler.txt)). Her genel ad belgeli. İkisini de CI'daki yeni bir
  ruff adımı denetliyor.
- Ruff depo genelinde 0 bulgu. Eski betiklerdeki 100 bulgu kapatıldı; sözdizim ağaçları HEAD ile aynı
  ([`ast_esdegerlik.txt`](ast_esdegerlik.txt)).

## Kontroller

| # | Sonuç | Not |
|:--|:---|:---|
| R0 | geçti | 1135 sayı bit bit aynı; L1 ve L5'in değiştirdiği alanlar altın durumlarda yok, istisna boş |
| K1 | ilk koşu tutmadı → POST HOC %100 | aşağıda |
| M1 | ilk koşu tutmadı (20/24) → POST HOC 24/24 | aşağıda |
| H1 | ilk koşu tutmadı → kod düzeltildi, geçti | karşı örnek lower = 1,488675251356426, u = 0 → değer 1,488675251356 < lower (12 ondalığa yuvarlama aralıktan çıkarıyordu); L11 düzeltmesi: `np.clip` |
| H2 | geçti | kaba kuvvet açgözlü maksimin |
| H3 | geçti | 300 rastgele cephe; tekrarlar ve bağlar dahil |
| H4 | geçti | mutlak 1e-12 |
| H5 | tutmadı, strict xfail | z = −4,2e3'ten aşağıda mutlak hata 1e-9'u aşıyor (en büyük 6,1e-5, z = −1e6): \|log h\| > 9e6'da bir double'ın son basamağı 1e-9'dan büyük. POST HOC H5b: göreli ≤ 1e-13 (ölçülen 2,0e-14), \|log h\| < 1e6'da mutlak ≤ 1e-9 (ölçülen 1,7e-10) |
| H6 | μ kısmı geçti; sd kısmı tutmadı, strict xfail | 20000 çiftin 3769'u, hepsi z > 7,5; en büyük ihlal 1,8e-15. POST HOC H6c: ihlal ≤ ε·(\|log s1\| + \|log s2\| + \|a\| + \|b\|), ölçülen payın 0,65'i |
| H7 | formül ve sd kısmı geçti; afin kısım tutmadı, strict xfail | ilk koşuda testin kendi referans formülünde işaret hatası vardı (sonsuz sınırlar), yalnız test düzeltildi. Afin: a = 0,01, b = 512'de sadeleşme. POST HOC H7c: yuvarlama sınırı 8ε(\|aμ\| + a\|sınır\| + 2\|b\|)/(a·sd_top) + 1e-12·I |
| H8 | geçti | SFU sabitleri (+5); ρ̂ = 1,996 |
| H9 | (a) geçti; (b), (c) tutmadı, strict xfail | (b) 1,5e-7 ortalama, 2,5e-6 sd: REML tepesi düz (log-olabilirlikler 4,7e-11 farklı). (c) ilk koşuda 0,90: testteki yayın hatası (`c * B` yerine `c[:, None] * B`); düzeltilince 8,2e-9 / 3,6e-8. POST HOC: sabit hiperparametrelerle (b) 4,2e-12, (c) 1,3e-11 / 2,7e-10 |
| H10–H12 | geçti | |
| F1–F5 | geçti | F4'te 26 durum, her birinde evaluator sayacı 0 |
| L1t, L2t, L3t, L5t | geçti | L2t ve L3t CLI üzerinden de (çıkış 1, kayıt yazılmış) |
| D1 | geçti | dilimin 22 atıf anahtarı; kaynakçada 20 DOI ve 3 arXiv kaydı, hepsinin başlığı eşleşmiş ([`kesif_kaynaklar.json`](kesif_kaynaklar.json), 2026-12-02 15:43) |

## M1: el yapımı mutasyon

Düzenek [`kesif_saglamlik_mutasyon.py`](kesif_saglamlik_mutasyon.py): her mutant `src`'nin geçici kopyasına uygulanır
(metin tam belirtilen sayıda eşleşmezse düzenek durur), dilimin hızlı testleri `-x` ile kopyaya karşı koşulur.
Mutasyonsuz kopya her koşudan önce geçmek zorunda; üç koşuda da geçti.

- **ilk** (14:39, [`kesif_saglamlik_mutasyon_ilk.txt`](kesif_saglamlik_mutasyon_ilk.txt)): 20/24. M02, M07, M21 ve
  M24 hayatta kaldı. M01, M09, M17 ve M19'u öldüren ilk test bir strict xfail'di (S1, C6, C4, C6): mutant onu
  geçirdi (XPASS(strict)). Bu bir değişikliği yakalar, yanlış değeri değil.
- **son** (16:49, [`kesif_saglamlik_mutasyon.txt`](kesif_saglamlik_mutasyon.txt)): POST HOC testlerden ve bütün kaynak
  değişikliklerinden sonra 24/24, XPASS(strict) öldürme 0.
- **xfailsiz** (17:01, [`kesif_saglamlik_mutasyon_xfailsiz.txt`](kesif_saglamlik_mutasyon_xfailsiz.txt); POST HOC
  varyant): kütükteki 10 strict xfail seçilmeden 24/24. Her öldürme, mutasyonsuz kodda geçen bir kontrolden geldi.

Aynı iki varyant 15:01/15:10 ve 15:59/16:11'deki koşularda da 24/24 vermişti. O koşular sonradan yapılan kaynak
değişikliklerinden önceydi; kayıtlarının üzerine yazıldı.

Hayatta kalanlar ve eklenen testler (hepsi POST HOC):
- M02 (kare üstel çekirdek): bu çekirdek dilimin hiçbir testinde koşmuyordu. `test_correlation_matches_its_formula_in_both_implementations`
  (iki çekirdek, kapalı biçimle göreli 1e-13; torch ve NumPy matrisleri 1e-15 içinde),
  `test_squared_exponential_gp_predicts_a_smooth_function` (ölçülen 1,8e-5, eşik 1e-4).
- M07 (eş-kriging varyansında ρ̂ s²_lo): `test_co_kriging_prediction_is_unchanged_when_the_cheap_outputs_are_rescaled`.
  Ucuz çıktılar 10 ile ölçeklenince ρ̂ 10'a bölünür, tahmin değişmez (ölçülen 1,6e-9 ortalama, 5,0e-8 sd; mutantla
  sd farkı 2,15; eşik 1e-6).
- M21 (NROY kesimi): `test_nroy_keeps_exactly_the_points_within_the_cutoff`.
- M24 (gizli kısıt eşiği): `test_no_new_run_where_failure_is_more_likely`, `test_refinement_keeps_the_success_cut`.
  Mutantın kaynak metni koşular arasında değişti: eşik `_likely_to_succeed` yardımcısına taşındı (aşağıda), anlamı
  aynı.

| # | Mutant | ilk: sonuç | ilk: ilk kalan test | son: sonuç | son: ilk kalan test | xfailsiz: sonuç | xfailsiz: ilk kalan test |
|---:|:---|:---|:---|:---|:---|:---|:---|
| 1 | Matérn 5/2: r² coefficient 5/3 -> 5/4 | XPASS(strict) | test_s1_interpolation_without_noise | öldü | test_correlation_matches_its_formula_in_both_implementations[matern52] | öldü | test_hidden_constraint_with_mostly_failing_analyses |
| 2 | squared exponential exp(-r²/2) -> exp(-r²) | kaldı | - | öldü | test_correlation_matches_its_formula_in_both_implementations[squared_exponential] | öldü | test_correlation_matches_its_formula_in_both_implementations[squared_exponential] |
| 3 | REML log σ² term (n - p) -> n | öldü | test_hidden_constraint_with_mostly_failing_analyses | öldü | test_c6_failed_analyses_are_kept_and_avoided | öldü | test_hidden_constraint_with_mostly_failing_analyses |
| 4 | LOO residual (Qy)_i / Q_ii -> (Qy)_i | öldü | test_h11_leave_one_out_with_a_custom_trend_is_n_refits | öldü | test_s2_closed_form_leave_one_out_equals_refitting[linear] | öldü | test_h11_leave_one_out_with_a_custom_trend_is_n_refits |
| 5 | LOO variance σ² / Q_ii -> σ² · Q_ii | öldü | test_s2_closed_form_leave_one_out_equals_refitting[constant] | öldü | test_s2_closed_form_leave_one_out_equals_refitting[linear] | öldü | test_s2_closed_form_leave_one_out_equals_refitting[linear] |
| 6 | prediction variance without the trend term | öldü | test_s2_closed_form_leave_one_out_equals_refitting[linear] | öldü | test_h11_leave_one_out_with_a_custom_trend_is_n_refits | öldü | test_hidden_constraint_with_mostly_failing_analyses |
| 7 | co-Kriging variance ρ² s²_lo -> ρ s²_lo | kaldı | - | öldü | test_co_kriging_prediction_is_unchanged_when_the_cheap_outputs_are_rescaled | öldü | test_co_kriging_prediction_is_unchanged_when_the_cheap_outputs_are_rescaled |
| 8 | ρ̂ without the scale change (β1 in standardised coordinates) | öldü | test_h8b_co_kriging_scale_factor_with_the_source_constants | öldü | test_co_kriging_prediction_is_unchanged_when_the_cheap_outputs_are_rescaled | öldü | test_h8b_co_kriging_scale_factor_with_the_source_constants |
| 9 | log_h middle branch 0.5·z·erfcx -> z·erfcx | XPASS(strict) | test_c6_failed_analyses_are_kept_and_avoided | öldü | test_a1b_log_ei_far_in_the_tail[-40.0-1e-06] | öldü | test_a3_ego_on_branin |
| 10 | log_h asymptotic branch -3/z² -> +3/z² | öldü | test_h5b_log_h_relative_error_against_mpmath | öldü | test_h5b_log_h_relative_error_against_mpmath | öldü | test_h5b_log_h_relative_error_against_mpmath |
| 11 | probability of feasibility (u - μ)/s -> (μ - u)/s | öldü | test_two_objectives_record_a_front | öldü | test_log_probability_met_is_the_sum_over_bounds | öldü | test_two_objectives_record_a_front |
| 12 | hypervolume improvement width max(lo, y1) -> lo | öldü | test_h4_improvement_is_the_hypervolume_difference | öldü | test_h4_improvement_is_the_hypervolume_difference | öldü | test_h4_improvement_is_the_hypervolume_difference |
| 13 | implausibility denominator without δ (shared total-sd helper) | öldü | test_n5_implausibility_formula | öldü | test_n5_implausibility_formula | öldü | test_log_probability_met_is_the_sum_over_bounds |
| 14 | implausibility lower excess (lower - μ) -> (μ - lower) | öldü | test_n5_implausibility_formula | öldü | test_n5_implausibility_formula | öldü | test_a4_constrained_ego |
| 15 | misclassification probability min(p, 1 - p) -> p (now: Φ(-|z|) -> Φ(-z)) | öldü | test_misclassification_is_largest_where_the_side_is_uncertain | öldü | test_misclassification_with_zero_spread | öldü | test_misclassification_tail_against_mpmath |
| 16 | integer variable floor -> round | öldü | test_exhausted_integer_space_ends_the_waves | öldü | test_exhausted_integer_space_ends_the_waves | öldü | test_exhausted_integer_space_ends_the_waves |
| 17 | continuous grid step range/RESOLUTION -> range/(RESOLUTION + 1) | XPASS(strict) | test_c4_two_fidelity_driver | öldü | test_c4_two_fidelity_driver | öldü | test_h9a_training_order_does_not_matter |
| 18 | select_diverse argmax -> argmin | öldü | test_h2_select_diverse_is_the_greedy_maximin | öldü | test_h2_select_diverse_is_the_greedy_maximin | öldü | test_l3t_cli_keeps_the_record_when_the_bridge_fails |
| 19 | Kriging believer conditions on mean + sd instead of the mean | XPASS(strict) | test_c6_failed_analyses_are_kept_and_avoided | öldü | test_c6_failed_analyses_are_kept_and_avoided | öldü | test_hidden_constraint_with_mostly_failing_analyses |
| 20 | configuration summary keeps the 'name' field | öldü | test_c1_cache_key_and_hit | öldü | test_c1_cache_key_and_hit | öldü | test_c1_cache_key_and_hit |
| 21 | NROY cut I <= cutoff -> I <= cutoff/3 | kaldı | - | öldü | test_final_region_when_no_design_is_likely_to_meet_the_requirements[objectives1] | öldü | test_nroy_keeps_exactly_the_points_within_the_cutoff |
| 22 | near-optimal tolerance max(|best|, std) -> |best| | öldü | test_n4_candidates_are_good_and_spread | öldü | test_n4_candidates_are_good_and_spread | öldü | test_n4_candidates_are_good_and_spread |
| 23 | range-edge margin lo <= margin -> lo < 0 | öldü | test_region_summaries | öldü | test_range_edge_is_flagged_only_where_the_range_cuts_the_region | öldü | test_region_summaries |
| 24 | hidden-constraint threshold log 0.5 -> log 0.05 | kaldı | - | öldü | test_no_new_run_where_failure_is_more_likely | öldü | test_no_new_run_where_failure_is_more_likely |

datawiz tablo.denetle: 2 bulgu

Sonuç sütunu: `öldü` (mutasyonsuz kodda geçen bir test kaldı), `XPASS(strict)` (ilk kalan test geçen bir strict xfail),
`kaldı` (hayatta kaldı). Mutant metinleri, çıkış kodları ve süreler `.json` kayıtlarında.

## K1: dal kapsaması

Komut: `python -m coverage run --branch --include=<altı modül> -m pytest <dilim testleri> -m "not slow"` (pytest-cov
torch ile çalışmıyor). İlk ölçüm 14:28'de yapıldı ([`kesif_saglamlik_kapsama_ilk.txt`](kesif_saglamlik_kapsama_ilk.txt)), son
ölçüm 17:06'da ([`kesif_saglamlik_kapsama.txt`](kesif_saglamlik_kapsama.txt); altı dilim test dosyası, 223 geçti,
10 strict xfail). 15:14'teki ara ölçüm de %100'dü; o koşuda D1 kaynakça testi de vardı (246 = 220 + 26). Değişiklikten önceki çapa beş dosyada
%83'tü ([`kesif_saglamlik_kapsama_once.txt`](kesif_saglamlik_kapsama_once.txt); `design_space` ve
`history_matching` o zaman yoktu).

| Modül | ilk: dal kapsaması (%) | ilk: kaçan deyim | ilk: eksik dal | son: dal kapsaması (%) | son: kaçan deyim | son: eksik dal |
|:---|---:|---:|---:|---:|---:|---:|
| exploration_runs.py | 90.7 | 12 | 9 | 100.0 | 0 | 0 |
| acquisition.py | 100.0 | 0 | 0 | 100.0 | 0 | 0 |
| design_space.py | 100.0 | 0 | 0 | 100.0 | 0 | 0 |
| exploration.py | 98.8 | 2 | 6 | 100.0 | 0 | 0 |
| history_matching.py | 100.0 | 0 | 0 | 100.0 | 0 | 0 |
| surrogate.py | 97.0 | 6 | 6 | 100.0 | 0 | 0 |

datawiz tablo.denetle: 0 bulgu

İlk ölçümde kaçan 20 deyim ve 21 dal kapandı:
- Testle (POST HOC): kare üstel çekirdek (iki uygulama), tek nokta girdisi, tek boyutlu trend vektörü, NaN dönen REML
  (enjeksiyon), sonlu olmayan olabilirlik; `_final_region`'da "NROY dolu ama hiçbir nokta büyük olasılıkla uygun
  değil" (tek ve iki amaç); yalnız gereksinimli iki sadakat; `run_outputs`'ta eksik ve sayı olmayan değerler;
  bilinmeyen önbellek ilkesi, tamamlanmamış önbellek girdisi, yarım kalmış klasörün temizlenmesi; yapılandırma hatası,
  geri çağırmasız başarısız koşu, varsayılan çözücü; çözümleyicilerin üç ret yolu.
- Ölü dal olarak kaldırıldı: `_Explorer.run`'da boş girdi (çağıranların hiçbiri boş dizi vermiyor),
  `_has_duplicates`'te iki satırdan az (veri hazırlığı en az p + 2 ≥ 3 satır şart koşuyor).
- Kopya giderildi: `ConfigEvaluator.one` yapılandırmayı kendi satırıyla çözüyordu; artık çağrılmayan
  `resolved()` yöntemini kullanıyor (davranış aynı).

## Sonradan bulunanlar (POST HOC)

1. **L11, ızgara değeri aralık dışı (düzeltildi).** H1'in ilk koşusu buldu: sürekli doğrusal değişkende
   `round(lower + k·adım, 12)` alt sınırın altına düşebiliyordu. Değer artık `[lower, upper]`'a kırpılıyor. R0 yine
   bit bit aynı (altın durumlarda bu sınır vakası yok).
2. **İyileştirme adımı başarı kesimini uygulamıyordu (düzeltildi).** Dalga, P(başarı) < 0,5 olan havuz noktalarını
   ayıklıyordu; ama seçilen noktanın çevresinde yerel bulut arayan `refine` bu kesimi uygulamıyordu, modül notundaki
   "P < 0,5 olan nokta seçilmez" sözü bu yolda tutmuyordu. Kesim tek yardımcıda (`_likely_to_succeed`) ve iki yerde
   uygulanıyor. Gerçek senaryoda bu sızıntı görülmedi: dört sınır konumunda düzeltmesiz kod da sınırı geçmedi, çünkü
   iyileştirme puanı log P(başarı)'yı zaten taşıyor (geçiş log 0,2 ≈ −1,6 kaybettiriyor). Doğrudan test
   (`test_refinement_keeps_the_success_cut`) düzeltmesiz kodda noktayı u1 = 0,5447'ye, düzeltmeyle ≤ 0,5'e götürüyor.
   R0 yine bit bit aynı.
3. **Yanlış sınıflama olasılığı kuyrukta düzleşiyordu (düzeltildi).** `min(p, 1 − p)`, |z| ≳ 8'de 1 − p'nin
   yuvarlanmasıyla sıfıra iniyordu. Puan `TINY` tabanında log 1e-300'de sabitleniyor, "daralt" seçimi o bölgede
   havuz sırasına düşüyordu. Olasılık artık Φ(−|z|) (`ndtr`); log'u, yeni genel fonksiyon
   `log_misclassification_probability` ile `log_ndtr`'den geliyor. İki biçim, 1 − p yuvarlanmadığı sürece aynı
   değeri verir. `test_misclassification_tail_against_mpmath`: |z| ≤ 1e4'te sınırın iki yanında mpmath'e (50 basamak)
   göre göreli hata ≤ 1e-13 ve puan kesin azalan. İlk denenen başka bir yazım C4 senaryosunun seçimlerini
   değiştirmişti, geri alınmıştı. Bu yazımla R0 bit bit aynı, C4 senaryosu da `ff61a48` koduyla satır satır aynı:
   40 değerlendirme, aynı ρ̂ ([`kesif_saglamlik_c4.txt`](kesif_saglamlik_c4.txt), betik
   [`kesif_saglamlik_c4.py`](kesif_saglamlik_c4.py)). Ön kayıttaki hiçbir eşik değişmedi; C4, C6 ve N2 strict xfail
   olarak kaldı.
4. **Kaynak cümlesi düzeltildi.** `history_matching` docstring'i Pukelsheim'ın 4/81 sınırının "kayıttan alındığını"
   söylüyordu; Crossref kaydında özet yok. Cümle [H] (doğrulanmadı) olarak yeniden yazıldı.
5. **CLI iletisi.** Durdurma cümlesi "a surrogate of 1 variables" diyordu; tekil/çoğul düzeltildi.
6. **Test hataları.** H7'nin ve H9c'nin ilk koşu başarısızlıkları testteki hatalardandı (yukarıda); yalnız testler
   düzeltildi, eşikler değişmedi.

Kaynak değişikliklerinin kayıtlara göre sırası: 5 numaralı ileti değişikliği ilk mutasyon koşusu sürerken yapıldı
(yalnız metin; hiçbir mutant yerine ve teste dokunmuyor). 2 numaralı düzeltme ve ölü dalların kaldırılması ilk koşuyla
ikinci koşu arasında yapıldı. Ardından `resolved()` değişikliği, 3 numaralı düzeltme, modülerlik bölmesi ve geniş ruff taramasının düzeltmeleri geldi. Son
iki mutasyon koşusu, K1 son ölçümü ve R0 son koşusu bunların hepsinden sonra yapıldı; zamanları tablolarda ve
kayıtlarda. Mutant metinlerinden ikisi bu arada yeni koda uyarlandı: M15 `Φ(−|z|)` → `Φ(−z)`, M24 eşik
`_likely_to_succeed`'de. İkisinin anlamı aynı kaldı ve düzenek her metnin tam bir kez eşleştiğini denetliyor.

## Modülerlik (POST HOC)

Ön kayıtta modülerlik ölçüsü yoktu; bu bölüm sonradan eklendi. Ölçümü [`kesif_moduler.py`](kesif_moduler.py) yapıyor
(kayıt `kesif_moduler.json`, `kesif_moduler.txt`), taban olarak `ff61a48`'i (`git show`) çalışma ağacıyla karşılaştırıyor.
Her fonksiyonun döngüsel karmaşıklığı ruff'ın C901 kuralından okunuyor [McCabe1976]. Eşik 10; bu değerin makaleye
atfı kaynakçada [H] olarak işaretli. Betik, eşiği aşan bir fonksiyon ya da dilim modülleri arasında bir içe aktarma
döngüsü bulursa 1 ile çıkıyor; son koşuda 0 ile çıktı.

| Modül | taban: satır | taban: en büyük karmaşıklık | şimdi: satır | şimdi: fonksiyon | şimdi: en uzun fonksiyon (satır) | şimdi: en büyük karmaşıklık | şimdi: 10'u aşan |
|:---|---:|---:|---:|---:|---:|---:|---:|
| design_space | — | — | 208 | 16 | 21 | 6 | 0 |
| history_matching | — | — | 196 | 14 | 16 | 7 | 0 |
| surrogate | 436 | 16 | 505 | 32 | 50 | 9 | 0 |
| acquisition | 165 | 5 | 199 | 15 | 17 | 5 | 0 |
| exploration | 888 | 15 | 834 | 54 | 64 | 8 | 0 |
| exploration_runs | 254 | 7 | 266 | 21 | 25 | 7 | 0 |

datawiz tablo.denetle: 0 bulgu

- Tabanda eşiği üç fonksiyon aşıyordu: `surrogate.fit` (16), `exploration.explore` (15) ve `final_region` (11).
  Bu adımdan önce çalışma ağacında iki aşım kalmıştı: `_check_inputs` (17; argüman denetimleri `explore`'dan tek
  fonksiyona taşınmıştı) ve `_final_region` (11). `kesif_moduler.txt` sonraki koşuyla üzerine yazıldığı için bu ara
  ölçüm sonradan geri kuruldu: bölmeden önceki iki fonksiyonun birebir metni çalışma ağacının kopyasına geri konup aynı
  ruff komutuyla ölçüldü. Sonuç ilk koşuyla aynı satırlarda aynı değerler: 356'da 11, 615'te 17
  ([`kesif_moduler_bolme_oncesi.txt`](kesif_moduler_bolme_oncesi.txt), kopya
  `kesif_moduler_bolme_oncesi_exploration.py.txt`).
- İki fonksiyon davranış değiştirmeden bölündü. `_check_inputs` artık `_check_problem`, `_check_counts` ve
  `_check_settings`'i aynı hata sırasıyla çağırıyor. `_final_region`'ın tek amaçlı seçimi `_near_optimal_set`'e, iki
  amaçlı seçimi `_pareto_set`'e taşındı.
- Bütün ruff kurallarıyla (`--select ALL`) ek bir tarama yapıldı. Proje kurallarıyla çelişen ya da alanın gösterimine
  aykırı olanlar (matematik adları N803/N806, σ ve μ gibi Unicode harfler RUF002, istisna metni TRY003/EM) dışında
  anlamlı bulgular düzeltildi:
  - 38 genel sınıf, yöntem ya da fonksiyonun docstring'i eksikti (D101 2, D102 27, D103 1, D105 4, D107 4); hepsi
    eklendi.
  - `predict`'in `latent` bayrağı artık yalnız anahtar sözcükle veriliyor (FBT; bütün çağıranlar zaten öyle
    veriyordu).
  - 1,96 adlı sabit `Z95` oldu (PLR2004).
  - REML'deki sonlu olmayan değer artık `try` içinde `raise` ile değil `_finite` yardımcısıyla atılıyor (TRY301).
    Bu, `fit`'in karmaşıklığını 10'dan 9'a indirdi. İlk denenen biçim onu 11'e çıkarmıştı; aşağıdaki kapı yakaladı.
  - `os.replace` yerine `Path.replace` kullanılıyor.
  - İki tembel içe aktarmanın gerekçesi yorum olarak yazıldı (PLC0415).
  - `_Stop` adı (N818) korundu: hata değil, akış denetimi.
- En büyük değer şimdi 9 (`surrogate.fit`). Bölmeden ve bu düzeltmelerden sonra R0 yine geçti: 1135 sayı bit bit aynı
  (16:37).
- Geri kaymayı önlemek için CI'a bir kapı eklendi (`.github/workflows/tests.yml`, adım "Ruff (exploration slice
  gate)"). Altı modülde `ruff --select C901,D1` en fazla 10 karmaşıklıkla koşuyor; yerelde aynı komut 0 bulgu verdi.
  Depo genelinde 87 fonksiyon 10'u aştığı için kural genele açılmadı; hiçbiri bu dilimde değil.
- İçe aktarma çizgesinde döngü yok. `design_space`, `surrogate` ve `acquisition` dilimden hiçbir modülü içe aktarmıyor.
  `history_matching` → `acquisition`, `design_space`; `exploration` → bu dördü; `exploration_runs` → `design_space`,
  `exploration`, `history_matching`.
- En uzun fonksiyon `explore`: 64 satır, docstring dahil (tabanda 112).

## CLI yüzeyi: UX yasa denetimi

Değişen yüzey `python -m toporlogy explore` çıktısının son bloğu: (1) keşif durduğunda `RESULT … stopped`, `RUNS`,
`NEXT` satırları ve çıkış kodu 1; (2) yalnız pahalı veriyle modellenen çıktının ρ'su `-`. Ölçüm, L2t ve L3t
senaryolarının gerçek CLI çıktısından alındı (sahte çözücüyle, `--budget 8`, 1 değişken).

GÖREV BÜTÇESİ — explore durdu bloğu (yüzey: cli)
- Birincil görev: neden durduğunu anla, sonra kaybolmayan kayıtla devam et.
- Birincil eylem: `NEXT` satırındaki komut (tek).
- Eylem / görünüm ≤ 5, planlanan 1. Seçenek kümesi yok. Form alanı yok.
- Geri bildirim: her analiz için bir ilerleme satırı (`[k/N]`), yüzey kurulumundan önce `fitting the surrogates on n
  runs ...` satırı.
- Stil bütçesi: tek etiket sütunu (14 karakter), renk yok.
- Sisteme yüklenen karmaşıklık: kayıt (`exploration.json`, `samples.csv`) durmadan önce yazılır; önbellek biten
  koşuları yeniden kullanır, kullanıcı hiçbir şeyi elle kurtarmaz.

YASA DENETİMİ — explore durdu bloğu · 2026-12-02 · denetleyici: koşmadı (yüzey: cli)

Sonuç: 20/20 yasa ölçüldü ya da kapsam dışı yazıldı · 0 HATA · 0 UYARI · karar: TESLİM

| #  | Yasa | Ölçüm (sayı/gözlem) | Eşik | Durum |
|:---|:---|:---|:---|:---|
| 1  | Hick | blokta 1 eylem (`NEXT`) | ≤ 5 | geçti |
| 2  | Fitts | kapsam dışı: CLI, işaretçi hedefi yok | — | kapsam dışı |
| 3  | Jakob | `RESULT`/`RUNS`/`NEXT` etiketleri komutun başarılı çıkışıyla aynı sırada ve aynı sütunda; çıkış kodu 1 = başarısız (POSIX geleneği) | 0 sapma | geçti |
| 4  | Seçim Yükü | seçim sunulmuyor; tek önerilen sonraki adım | ≤ 5 ya da varsayılan | geçti |
| 5  | Yakınlık | ilerleme satırları 2 boşluk girintili; sonuç bloğu bir boş satırla ayrık | grup arası > grup içi | geçti |
| 6  | Benzerlik | 3 etiket, hepsi büyük harf ve 14 karakter sütunda; durdurma ile başarı bloğu aynı biçimde | tek biçim | geçti |
| 7  | Tekdüze Bağlılık | bir sonucun bütün satırları ardışık; ara satır yok | 0 bölünme | geçti |
| 8  | Ortak Bölge | kapsam dışı: CLI, çerçeve yok | — | kapsam dışı |
| 9  | Prägnanz | süs karakteri, çerçeve, renk 0 | 0 | geçti |
| 10 | Von Restorff | vurgulu tek satır `RESULT` (ilk sözcük "exploration stopped") | 1 | geçti |
| 11 | Miller | blok 3 satır; `RUNS` satırında 4 sayaç | ≤ 7 | geçti |
| 12 | Sıra Konumu | ilk satır neden (`RESULT`), son satır eylem (`NEXT`) | birincil görevler başta ve sonda | geçti |
| 13 | Doherty | her analizden sonra bir satır; vekil kurulumundan önce bir satır; L2t'de son ilerleme satırından sonucun yazılmasına kadar vekil kurulmadan durulur | gösterge | geçti |
| 14 | Zeigarnik | `[k/N]` sayacı her satırda (L3t: `[12/13]`, durma 12'de) | ≥ 3 adımda gösterge | geçti |
| 15 | Zirve-Son | başarısız son ekran da tasarlandı: neden + kayıt yolu + sonraki komut; ham traceback yok | 3/3 (başarı, durma, hata) | geçti |
| 16 | Parkinson | kapsam dışı: form yok | — | kapsam dışı |
| 17 | Tesler | kullanıcıdan istenen yeni girdi 1 (`--out <new folder>`: sistem eski kaydı ezmemek için yeni klasör ister); öteki argümanlar `...` ile "aynısı" | her girdiye gerekçe | geçti |
| 18 | Postel | çıktı tek biçim: yol işletim sisteminin biçiminde, sayılar tam sayı | normalizasyon | geçti |
| 19 | Occam | blok 3 satır; durdurma nedeni tek cümle | ≤ gerekli | geçti |
| 20 | Pareto | 3 satırın 3'ü birincil göreve (neden, kayıt, devam) | ≥ %60 | geçti |

Önce/sonra izi: durdurma cümlesi "a surrogate of 1 variables" diyordu (sayı uyumu bozuk); şimdi "1 variable" /
"d variables". Riskler: blok uzun yollarda terminal genişliğini aşabilir (L2t'de geçici klasör yoluyla `NEXT` 215, `RUNS` 137 karakter);
satır kırılmaz, kopyalanabilirlik için bilerek tek satır bırakıldı.

## Son koşu

2026-12-02 17:06, bütün değişikliklerden sonra. Koşulan dosyalar: dilimin altı test dosyası (yavaşlar dahil),
`test_kesif_kaynakca`, `test_catalog_ledger`, `test_api_surface`, `test_architecture`, `test_uq` ve `test_cli`.
Sonuç: **295 geçti, 11 strict xfail, 0 başarısız** ([`kesif_saglamlik_son_kosu.txt`](kesif_saglamlik_son_kosu.txt)).
16:19'daki bir koşuda bir başarısızlık vardı: `test_rendered_risk_matrix_is_current`. `test_history_matching.py`'ye
eklenen iki test, risk matrisinin U ve AN satırlarındaki sayıları değiştirmişti (358 → 360, 470 → 472).
`docs/vv_risk_kapsam.md` `_vv_layers.py --write` ile yeniden üretildi, sonra bütün küme yeniden koşuldu (16:25'te de 295 geçti, 11 strict xfail; bu son koşu ondan sonraki kaynak
düzeltmelerini de kapsıyor).

API anlık görüntüsü yeniden yazıldı; eskisiyle tek farkı yeni `history_matching.log_misclassification_probability`
(`latent`'in yalnız anahtar sözcükle verilmesi görüntüyü değiştirmedi).
Ruff, depo geneli: 0 bulgu (`python -m ruff check .`); CI'daki ruff adımı da artık bütün depoyu denetliyor.
Daha önce `src` ve `tests` dışında kalan 100 bulgu, bu çalışmanın değiştirmediği 12 eski ölçüm betiğindeydi; hepsi
kapatıldı. Biçim bulguları satır bölerek ve içe aktarmaları ayırarak düzeltildi. Gerçek bir kusur olmayan bulgular
gerekçeli `noqa` aldı: döngü içinde tanımlanıp aynı turda çağrılan fonksiyon (B023), `sys.path` ayarından sonraki
içe aktarmalar (E402), PATH'teki git (S603/S607). Dosyalar artık `with` ile açılıyor (SIM115). Davranışın
değişmediğini [`ast_esdegerlik.py`](ast_esdegerlik.py) gösteriyor: 12 dosyanın sözdizim ağacı HEAD ile aynı.
Normalleştirilen tek şeyler şunlar: ad başına bir içe aktarma, `zip(..., strict=False)`, tek kullanımlık
`with open(...) as fh` ve modül docstring'inin satır bölümü. Negatif kontrol (`surrogate.py`) farkı yakaladı
([`ast_esdegerlik.txt`](ast_esdegerlik.txt)). Bu betiklerin hiçbiri bir SHA dosyasında sabitli değil; iki SHA
dosyasının denetimi (`sha256sum -c`) geçti.

`kesif_saglamlik_altin.py`'deki SIM115 için dosyaya dokunulmadı, çünkü SHA'sı ön kayıtta sabitli. Muafiyet
gerekçesiyle `pyproject.toml`'da duruyor.

Bir yan etki oldu ve geri alındı. Doğrulama için koşulan `docs/foundations/scripts/status.py`, izlenen
`docs/foundations/status.json` ile `STATUS.md`'yi yeniden yazdı (HEAD, dal, tarih). İki dosya HEAD hâline döndürüldü.
Mypy: 197 kaynak dosyada sorun yok.

Sıra denetimi: dilim kaynaklarının son değişikliği 16:35:57'de (`surrogate.py`). R0 (16:37), iki mutasyon koşusu
(16:37'de başlayıp 16:49 ve 17:01'de bitti), K1 ve son koşu (17:06) bundan sonra yapıldı
([`kesif_saglamlik_sira.txt`](kesif_saglamlik_sira.txt)).
