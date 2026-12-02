# Takipçi basınç (follower pressure) — ön kayıt (FL)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Eşikler ilk koşudan sonra değişmez; tutmayan kontrol
strict xfail olarak kalır. Bu kayıttan önce yalnız modüller içe aktarıldı, ruff / mypy koştu ve FL0'ın parmak izi
değişiklik öncesi kodla (3e9049b, ayrı worktree) yazıldı (test koşusu yok).

## Neden

README "Known limitations": "Dead loads only; no contact or follower loads." Büyük yer değiştirmede basınç deforme
yüzeye dik kalır (basınçlı kap, akışkan yükü); ölü yük bunu yapmaz.

## Ne eklendi

- `fem/follower.py` `FollowerPressure(domain, facets, p)`: 2-D doğru kenar, 3-D çift doğrusal yüz; kuvvet ve yük
  rijitliği kapalı biçimde (modül notları), `on_selection(domain, selector, p)` seçimin tam yüzey yüzlerini dış
  normale göre yönlendirir. u = 0'da `Pressure(normals="faces")` ile aynı düğüm yükü.
- `NonlinearElasticity(..., follower=[...])`: R = f_int − λF − λ Σ f_p(u), tanjant K_T − λ Σ ∂f_p/∂u (tam, simetrik
  değil, seyrek LU, artık tam matrisle denetlenir); adjoint transpoze tanjantla. Yalnız sonlu şekil değiştirme, iç
  değişkensiz model, tek yük durumu; `continuation_problem` ve `merit: energy` reddedilir.
- YAML: `nonlinear_elasticity` fiziğinde `follower_where` (seçici) ve `follower_p` (kuvvet/uzunluk²; tek bölge).

## Kontroller (`tests/toporlogy/test_follower.py`)

| # | Kontrol | Eşik |
|:---|:---|:---|
| FL0 | takipçi yük olmadan varsayılan yol: `test_model_epoch` Study değerlendirmesi (f0, df0), 2-D SVK ve 3-D neo-Hooke konsol çözümü ve adjoint gradyanı, `baseline/fl_fingerprint_3e9049b.json`'a karşı | bit düzeyinde aynı |
| FL1 | u = 0'da takipçi düğüm yükü = `Pressure(normals="faces")` aynı seçimde (2-D 8 × 3 ve 3-D 4 × 2 × 2, sağ yüz ve bütün yüzey) | max \|Δ\| ≤ 1e-14 max \|f\| |
| FL2 | yük rijitliği merkezi farka karşı (rastgele u, genlik 0,1 h, adım 1e-6; 2-D ve 3-D, bütün yüzey) | max \|Δ\| ≤ 1e-7 max \|K\| |
| FL3 | nesnellik: deforme konum katı döndürülünce (2-D 0,7 rad; 3-D eksen (1, 2, 3), 0,9 rad) yüz kuvvetleri aynı döndürmeyle döner | ≤ 1e-12 max \|f\| |
| FL4 | kapalı yüzey (bütün dış yüz), rastgele u: net kuvvet ve yük rijitliğinin simetrisi; negatif kontrol: açık yüzey (yalnız sağ yüz) simetrik değil | \|Σf\| ≤ 1e-12 p A; ‖K − Kᵀ‖ ≤ 1e-12 ‖K‖ (max norm); açık: ‖K − Kᵀ‖ ≥ 0,1 ‖K‖ |
| FL5 | 2-D düzlem gerilme SVK şerit 8 × 3, ν = 0,3, E = 1, sağ kenarda p = −0,2 (çekme): homojen gerilme, λ₁ yarı analitik çözüme (λ₁ (λ₁² − 1)/2 = −p λ₂, λ₂ = √(1 − ν (λ₁² − 1)), brentq) karşı; sağ kenarın u_x'i düzgün | \|λ₁ − λ₁,ref\| ≤ 1e-10 λ₁,ref; yayılım ≤ 1e-10 L |
| FL5b | negatif kontrol: aynı basınç ölü yük olarak | \|λ₁,ölü − λ₁\| ≥ 1e-3 λ₁ |
| FL6 | 3-D SVK çubuk 6 × 2 × 2, x = L yüzünde p = −0,2: λ₁ E₁₁ = −p λ₂², λ₂ = √(1 − 2ν E₁₁) | \|λ₁ − λ₁,ref\| ≤ 1e-10 λ₁,ref |
| FL7 | tasarım gradyanı: 2-D SVK konsol 12 × 4, üst yüzde p = 0,05, rastgele E ∈ [0,5, 1], J = uç u_y toplamı; adjoint 5 elemanda merkezi farka (adım 1e-6) karşı | max göreli fark ≤ 1e-6 |
| FL7b | negatif kontrol: adjoint transpoze yerine tanjantın kendisiyle çözülürse | göreli fark ≥ 1e-3 |
| FL8 | reddler: küçük şekil değiştirme modeli, J2 (iç değişkenli), `merit: energy`, iki yük durumu, `continuation_problem`, başka ağdaki yük | ValueError |
| FL9 | YAML: `test_model_epoch` yapılandırması + `follower_where: {type: plane, axis: y, at: max}`, `follower_p: 0.002`, 3 iterasyon: bir takipçi yük, 16 üst kenar, sonlu amaç; `follower_p` seçicisiz | koşar; ConfigError |

**Öngörüler (ölçüt değil):** FL5 λ₁ ≈ 1,153, ölü yük ≈ 1,160 (fark ~%0,6). FL7b farkı %1 civarı. FL2 3-D'de kuvvet u'da
ikinci dereceden olduğundan merkezi fark yuvarlama düzeyinde (~1e-10).

## Kapsam dışı

Takipçi yüklü yol izleme (`continuation_problem`), yol bağımlı modeller, birden çok yük durumu, düzgün olmayan
basınç, temas. Akışkan-yapı etkileşimi yok: p sabit ve yük katsayısıyla ölçeklenir.

## Sonuç (2026-12-02)

İlk koşu (`takipci_yuk_ilk_kosu.txt`): test modülü içe aktarılamadı (`toporlogy.configuration.errors` yok;
`ConfigError` `configuration.registry`'de). Hiçbir kontrol koşmadı. İçe aktarma düzeltildi, eşik ve kod
değişmedi. İkinci koşu (`takipci_yuk_ikinci_kosu.txt`): 15 geçti, 1 kaldı (FL7).

| # | Ölçülen | Durum |
|:---|:---|:---|
| FL0 | Study f0/df0, 2-D SVK ve 3-D neo-Hooke U ve adjoint gradyanı parmak iziyle bit düzeyinde aynı | geçti |
| FL1 | dört durumda ≤ 1e-14 | geçti |
| FL2 | 3,68e-10 (2-D), 5,16e-10 (3-D) | geçti |
| FL3 | ≤ 1e-12 | geçti |
| FL4 | kapalı: asimetri 0 (2-D), 7,4e-16 (3-D); açık: 2,00 / 1,88 | geçti |
| FL5 / FL5b | λ₁ 1,152972193467 = referans (12 basamak); ölü yük 1,159704852765; yayılım 7,8e-15 | geçti |
| FL6 | λ₁ 1,147038295369 = referans; yayılım 6,3e-15 | geçti |
| FL7 / FL7b | p = 0,05'te Newton yük katsayısı 0,1801'de duruyor; değerlendirilemedi | strict xfail |
| FL8 | altı ret ValueError | geçti |
| FL9 | bir takipçi yük, 16 kenar, 3 iterasyon sonlu amaç; seçicisiz `follower_p` ConfigError | geçti |

**FL7 tanısı** (`takipci_yuk_tani.txt`, aynı konsol ve E): ölü basınç da p = 0,05'te (0,5675) ve 0,02'de (0,6498)
duruyor; takipçi 0,1801 ve 0,4503'te. p = 0,005 ve 0,002'de ikisi de tam yüke ulaşıyor (uç u_y −3,64 / −1,44
takipçi, −3,86 / −1,49 ölü). Ön kayıttaki yük bu konsol için çok büyük seçilmiş (doğrusal uç sehimi boyun ~2,7
katı); sorun takipçi koduna özgü değil.

**İlk koşudan sonra eklenen (post hoc):** `test_fl7_posthoc_design_gradient_at_a_load_the_solver_reaches`, aynı
eşiklerle p = 0,005: adjoint 7,19e-10, transpozesiz 8,61e-2 (`takipci_yuk_fl7_posthoc.txt`). Ön kayıtlı FL7 strict
xfail (`NonlinearConvergenceError`) ve `docs/vv_kutugu.json`'da.

**Sonradan düzeltilen (2026-12-02, STEP turunun regresyon koşusunda bulundu, `step_cikti_regresyon.txt`):**
`test_architecture.py::test_internal_imports_follow_the_layer_rules` kırıldı: `FollowerPressure.on_selection`
fizik katmanından (`fem.follower`) sınır katmanını (`boundary`, `boundary.part`) içe aktarıyordu. Bu turun FL
regresyon koşusu mimari testini içermediği için kaçtı. Seçiciden yüz kuran kod değişmeden
`boundary.loads.follower_pressure(domain, where, p, name)`'e taşındı; `on_selection` kaldırıldı, bütün çağıranlar
(YAML fiziği, testler) güncellendi. Sayısal davranış aynı; FL testleri taşımadan sonra yeniden koşuldu
(`step_cikti_regresyon2.txt`).
