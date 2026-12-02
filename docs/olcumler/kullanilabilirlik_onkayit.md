# Kullanılabilirlik: kalınlık, `converged`, fizik durumlu sürdürme, paralel keşif, çok kısıtlı OC/SiMPL — ön kayıt (KU)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Eşikler ilk koşudan sonra değişmez; tutmayan kontrol
strict xfail olarak kalır. Bu kayıttan önce yalnız modüller içe aktarıldı ve ruff / mypy koştu (test koşusu yok).

## Neden (README ve STATUS'taki eksikler)

| # | Eksik (kaynak) | Değişiklik |
|:---|:---|:---|
| KU1 | `fem.mesh.problem.ElasticProblem` / `HeatProblem` negatif kalınlığı kabul ediyor (STATUS next unit) | `_Linear.__init__`: kalınlık sonlu ve > 0, yoksa ValueError |
| KU2 | "`Result.converged` … does not include constraint feasibility" (README) | `converged` = `termination == "design_change"` **ve** `feasible` |
| KU3 | "Checkpoints hold the optimisation state, not the physics' own state … not guaranteed to be bit for bit" (README) | fizik `checkpoint_state()` / `restore_checkpoint_state()` sağlarsa checkpoint'e yazılır; `NonlinearElasticity` sağlar (sıcak başlangıç, monoton kesme tabanı, son kesmeler, model dönemi ve günlüğü, çözüm sayaçları) |
| KU4 | keşif koşuları sırayla | `ConfigEvaluator(workers=k)`, CLI `explore --workers k`: bir dalganın önbellekte olmayan koşuları k süreçte (spawn, ana sürecin torch iş parçacığı sayısıyla); arama, kayıt ve satırlar ana süreçte, nokta sırasıyla. `__main__.py` korumalı (spawn edilen işçi CLI'yi yeniden koşmasın) |
| KU5 | "OC and SiMPL handle exactly one constraint" (README) | m ≥ 2 hacim türü kısıtta çarpanlar koordinat koordinat (`optimizers/_multipliers.py`, doğrusal olmayan Gauss–Seidel; yakınsama kanıtı iddia edilmiyor); m = 1 yolu değişmedi |

## Kontroller (`tests/toporlogy/test_usability.py`)

| # | Kontrol | Eşik |
|:---|:---|:---|
| KU1a | `ElasticProblem` ve `HeatProblem` (Q4 dikdörtgen ağ) kalınlık 0, −1, NaN, inf ile | ValueError |
| KU1b | kalınlık 2,5'in K'si = 2,5 × kalınlık 1'in K'si | ‖Δ‖ ≤ 1e-14 ‖K‖ |
| KU2a | MBB 30 × 10, MMA, x0 = 0,9, hacim ≤ 0,3, tol = 1 (ilk iterasyonda "design_change"): döndürülen tasarım uygun değil | `termination == "design_change"`, `feasible` False, `converged` False |
| KU2b | aynı, hacim ≤ 0,95 (uygun) | `converged` True |
| KU2c | `max_iter` ile biten koşu | `converged` False |
| KU3a | `test_model_epoch.py`'nin doğrusal olmayan SVK problemi, MMA, 30 iterasyon: 12'de kesilip yeni Study'de sürdürülen koşu kesintisize karşı | x, amaç, iterasyon sayısı, geçmiş (süre hariç) bit düzeyinde aynı |
| KU3b | negatif kontrol: fizik durumu yazılmadan (aynı kesme) sürdürülen koşu kesintisizden farklı | x bit düzeyinde aynı değil |
| KU3c | fizik durumu olan checkpoint, durumu olmayan fiziğe yüklenirse | ValueError |
| KU4a | `examples/mbb2d.yaml` 30 × 10, `run.max_iter` 15: dört nokta (biri yinelenen) `workers=2` ile, `workers=1`'e karşı (ayrı önbellekler) | satır sırası, durum, kaynak ("run" / "cache"), `stats` aynı; çıktılar (`seconds` hariç) bit düzeyinde aynı |
| KU4b | `workers` 0, True, 1,5 ve `workers=2` + özel `runner` | ValueError |
| KU5a | OC, MBB 30 × 10, iki bölge hacmi (sol yarı ≤ 0,4, sağ yarı ≤ 0,6; yoğunluk süzgeci r = 1,5 ile bağlı), 60 iterasyon: her adımdan sonra iki kısıt | max_j g_j ≤ 1e-3 (göreli) ve `n_unconverged` = 0 |
| KU5b | KU5a'nın son amacı, aynı problemin MMA amacına karşı | OC ≤ 1,05 × MMA |
| KU5c | süzgeçsiz (kısıtlar ayrık değişkenlerde): her OC adımında döngü sayısı | ≤ 2 |
| KU5d | SiMPL, KU5a'nın problemi, 60 iterasyon: her adımdan sonra kısıtlar; son amaç | max_j g_j ≤ 1e-6, `n_unconverged` = 0, amaç ≤ 1,05 × MMA |
| KU5e | iki kısıttan biri hacim türü değil (∂g/∂x < 0) | OC ve SiMPL ValueError ("volume-like") |
| KU5f | tek kısıt yolu değişmedi: `test_simpl.py` ve OC regresyonu (`pytest -m baseline`) | geçer |

**Öngörüler (ölçüt değil):** KU3b farklı çıkar (sıcak başlangıç Newton'un ilk tahminini değiştirir); KU4a bit düzeyinde
aynı; KU5b ve KU5d farkı %1 civarı; KU5a çoğu adımda 2–5 döngü. KU2 değişikliği bazı mevcut testlerin `converged`
beklentisini bozabilir; bozarsa ayrıca raporlanır.

## Kapsam dışı

KU3 yalnız `checkpoint_state` sağlayan fizikler için; J2 malzeme geçmişi (her çözümde sıfırdan kurulur) ve başka
fiziklerin iç önbellekleri yazılmaz. KU4 süreç havuzu her dalgada yeniden kurulur (spawn maliyeti); özel `runner`
paralel çalışmaz. KU5'te bağlı kısıtlar için yakınsama garantisi yok; tükenen döngüler `n_unconverged`'da sayılır.

## Sonuç (2026-12-02)

İlk koşu: `docs/olcumler/kullanilabilirlik_ilk_kosu.txt` (20 geçti, 1 kaldı: KU5c). Eşik değişmedi.

| # | Ölçülen | Durum |
|:---|:---|:---|
| KU1a | 0, −1, NaN, inf: iki problemde ValueError | geçti |
| KU1b | göreli fark 1,47e-16 (elastik), 1,33e-16 (ısı) | geçti |
| KU2a | `design_change`, `feasible` False, en büyük ihlal 1,833, `converged` False | geçti |
| KU2b / KU2c | `converged` True / False | geçti |
| KU3a | 30 iterasyon, 4 model dönemi değişimi; x, amaç, geçmiş bit düzeyinde aynı | geçti |
| KU3b | fizik durumu olmadan max \|Δx\| = 0,3445 | geçti (öngörüldüğü gibi farklı) |
| KU3c | ValueError | geçti |
| KU4a | `stats` iki yolda {'runs': 3, 'cache': 1, 'other_code': 0, 'failed': 0, 'not_ok_status': 4}; kaynaklar run, run, cache, run; çıktılar aynı | geçti |
| KU4b | dört geçersiz giriş ValueError | geçti |
| KU5a | en kötü g 0, `n_unconverged` 0, adım başına 2–3 döngü | geçti |
| KU5b | OC 345,2857, MMA 344,3939 (1,0026) | geçti |
| KU5c | ilk koşu: test hatası (aşağıda); ikinci koşu döngü sayısı [2] (`kullanilabilirlik_ku5c_ikinci.txt`) | geçti (testin tasarım zinciri düzeltildikten sonra) |
| KU5d | en kötü g 0, `n_unconverged` 0, SiMPL 345,0521 (1,0019 × MMA) | geçti |
| KU5e | OC ve SiMPL ValueError ("volume-like") | geçti |
| KU5f | `kullanilabilirlik_ku5f_regresyon.txt`: `-m baseline` 8 geçti (sapma 0,00e+00); `test_simpl.py` + `test_result_contract.py` 25 geçti (ikinci komut: birinci komuttaki `-m baseline` bu iki dosyayı seçmemişti) | geçti |

**İlk koşudan sonra değişenler (yalnız testler; eşik ve üretim kodu değişmedi):**

- KU5c testi süzgeçsiz zinciri `T.Chain([])` ile kurmuştu; bu zincir 30 × 10 tasarımı düzleştirmiyor ve SIMP
  boyut hatası verdi (ilk koşu günlüğü, `RuntimeError: The size of tensor a (300) must match the size of tensor b
  (10)`). Zincir, süzgeçli durumdaki gibi `Embed` + `Passive` ile kuruldu (süzgeç yok). Kontrolün kendisi değişmedi.
- KU2'nin öngörülen yan etkisi: `test_result_contract.py`'de uygun olmayan tasarımda `design_change` duruşunun
  `converged` True olduğunu bekleyen test, False bekleyecek biçimde yeniden adlandırıldı; B-06 testi
  `converged is feasible` bekliyor.
- KU5'in yan etkisi: `test_simpl.py::test_validation` "exactly one constraint" reddini bekliyordu; şimdi iki
  kısıtlı ama biri hacim türü olmayan girişin "volume-like" reddini bekliyor.
