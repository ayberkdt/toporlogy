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
