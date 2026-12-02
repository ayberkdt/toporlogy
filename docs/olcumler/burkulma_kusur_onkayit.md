# Burkulmada kusur duyarlılığı ve burkulma sonrası yol: ön kayıt (IM)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Kod: `src/toporlogy/solvers/imperfection.py`
(`ImperfectProblem`, `imperfection_load`, `mode_amplitude`, `southwell`, `first_limit_point`,
`imperfection_study`); kaynaklar `koiter_1945`, `southwell_1932` (`references/_structures.py`, ikisinin de metni
okunmadı). Eşikler ilk koşudan sonra değişmez; tutmayan kontrol strict xfail olarak kalır. Bu kayıttan önce yalnız
modülün içe aktarılması denendi (yol izlenmedi, ölçüm yok).

## Neden

README "Known limitations / Buckling": "Linear bifurcation only; no imperfection or post-buckling path", "Not
provided: … post-buckling". Depoda geometrik doğrusal olmayan çözüm (`NonlinearElasticity`), yay boyu
(`arc_length`) ve kritik nokta tespiti (`find_critical`, `locate_critical`) var; kusurlu yapının yolu bunlardan
kurulur.

## Yöntem

* **Kusur.** Mod biçiminde yük kusuru: q_imp = (a/λ_cr) K₀ φ̂, φ̂ = φ / max|φ|, yükle orantılı uygulanır
  (R' = R − λ q_imp). Doğrusal yanıtı λ'da (λ/λ_cr) a φ̂: a, kusurun kritik yükte tek başına verdiği en büyük yer
  değiştirme.
* **Okumalar.** Mod genliği δ = φ̂ᵀx / φ̂ᵀφ̂; Southwell doğrusu δ/λ = δ/λ_cr + a/λ_cr (en küçük kareler, bir yük
  penceresinde); ilk `limit` türü kritik nokta ve onun λ/λ_cr'si (kusur azaltma katsayısı).

## Problemler

* **Model A** (`test_bifurcation.py` `Polynomial`, `catallanma_onkayit.md` §2): U = ½k_a e² + ½k_r u² + (β/6)u³,
  e = v + u²/(2L), L = 1, k_a = 100, k_r = 1, β = 3; λ_cr = 1, φ = (1, 0), asimetrik çatallanma. K₀ = diag(k_r, k_a)
  olduğundan q_imp = (a, 0) ve denge kesin olarak λ(u) = (u + 1,5u²)/(u + a). a < 0 için sınır noktası
  1,5u² + 3au + a = 0'ın negatif kökü u* = (3|a| − √(9a² + 6|a|))/3, λ_max = λ(u*). Kapalı biçim (önceden hesaplandı):

  | a | λ_max | u* |
  |---:|---:|---:|
  | −1e-4 | 0,975803265524 | −0,0080656 |
  | −1e-3 | 0,925482260095 | −0,0248392 |
  | −1e-2 | 0,783220746415 | −0,0722598 |

  Bu üç noktada log(1 − λ_max) – log|a| eğimi 0,476 (Koiter'in asimetrik çatallanma için asimptotik 1/2'si).
  a > 0 için dλ/du > 0 her u > 0'da: sınır noktası yok.
  Ayarlar: `ArcLengthSettings(ds=0.01, rtol=1e-12, eta_tol=0.0, max_steps=500)` (`test_bifurcation.py` `CF`),
  `TangentSpectrum("dense")`; a < 0'da |u| > 0,5'te durur, a > 0'da λ ≥ 1,2'de.
* **FE kolon** (`test_bifurcation.py` `_column(80)`): 4 × 80 Q4, ν = 0, alt kenar ankastre, üstte birim basma
  bileşkesi, SVK düzlem gerilme; λ_lin ve φ `LinearBuckling(...).modes(..., 4)`'ün ilk modu (`nl.free` üzerinde).
  Mükemmel kolonun doğrusal olmayan çatallanması λ_lin'e 5,3e-4 yakın (FC1). Simetrik kararlı çatallanma.
  Ayarlar: `ArcLengthSettings(ds, ds_max=40·ds, max_steps=1000)`, ds = `_column`'unki,
  `TangentSpectrum("sparse")`; a = 0,01; λ ≥ 1,005 λ_lin ya da δ ≥ 20 (= L/4) olunca durur.

## Kontroller (`tests/toporlogy/test_imperfection.py`)

| # | Kontrol | Eşik |
|:---|:---|:---|
| IM0 | q_imp = 0 ile `ImperfectProblem` sarılı problemle aynı yolu verir (model A, a yerine sıfır yük) | bit düzeyinde |
| IM1 | FE kolon: K₀⁻¹ q_imp = (a/λ_cr) φ̂ | göreli ≤ 1e-12 |
| IM2 | model A: bulunan ilk sınır noktasının λ'sı kapalı biçime karşı, a ∈ {−1e-4, −1e-3, −1e-2}; tür `limit` | göreli ≤ 1e-8 |
| IM3 | model A: bulunan λ_max'larla log(1 − λ_max) – log\|a\| eğimi | [0,45, 0,55] |
| IM4 | FE kolon: Southwell, λ ∈ [0,5, 0,95] λ_lin noktaları: \|λ_S/λ_lin − 1\| ve \|a_S/a − 1\| | ≤ 1e-2 ve ≤ 0,1 |
| IM5 | kararlı yol: FE kolon yolu λ ≥ 1,005 λ_lin'e ulaşır (adım sınırı ya da δ sınırıyla değil), sınır noktası yok, δ kesin artan; model A a = +1e-3: λ ≥ 1,2'ye ulaşır, sınır noktası yok | tam |
| IM6 | sözleşme: a = 0 ya da sonsuz, λ_cr ≤ 0, φ sıfır ya da yanlış boyut, q_imp yanlış boyut, Southwell'e 3'ten az nokta | ValueError |
| IM7 | yola bağımlı problem (malzeme deposu `store` dolu) sarıldığında da kritik nokta adımında reddedilir | ValueError |

**Öngörüler (ölçüt değil):** IM4'te λ_S/λ_lin − 1 ≈ FC1'in farkı (1e-3'ten küçük); IM5'te kolon ucu
δ ≈ 10–15'te λ = 1,005 λ_lin'i geçer (Koiter: λ/λ_cr − 1 ≈ (π²/8)(δ/2L)²); yolun 1000 adıma sığıp sığmayacağını
bilmiyorum.

## Kapsam dışı (README'de kalır)

Yerelleşmiş modlara karşı düzenleme (`exclude` tekil yerelleşmeyi taşıyor, kaldırmıyor) bu birimde yok. Kusurlu yol
bir analiz aracıdır: optimizasyon yanıtı değil, YAML girişi yok.

## Sonuç (2026-12-02; ön kayıt `6f051d2`'de, ilk koşudan önce)

İlk koşu (`burkulma_kusur_ilk_kosu.txt`): 8 passed, 3 failed.

| # | Durum | Ölçülen |
|:---|:---|:---|
| IM0 | PASS | bit düzeyinde |
| IM1 | **FAIL** (strict xfail) | ileri göreli hata 2,63e-10 > 1e-12 |
| IM2 a = −1e-2 | PASS | 5,2e-15 |
| IM2 a = −1e-3 | PASS | 9,6e-13 |
| IM2 a = −1e-4 | **FAIL** ilk koşuda → PASS (değişiklikten sonra) | ilk koşu: `locate_critical`'ın kısıtlı çözümü yakınsamadı; değişiklikten sonra 6,45e-12 |
| IM3 | **FAIL** ilk koşuda (IM2'ye bağlı) → PASS | 0,4761 |
| IM4 | PASS | 5 nokta; λ_S/λ_lin − 1 = −5,13e-4, a_S/a − 1 = −8,28e-4 |
| IM5 | PASS | kolon 66 nokta, λ/λ_lin 1,00516'da δ = 11,67, sınır noktası yok, δ kesin artan; model A a = +1e-3 λ 1,205'e kadar sınır noktası yok |
| IM6, IM7 | PASS | |

Tanı (post hoc, `burkulma_kusur_tani.txt`):

* **IM1.** cond₁(K₀) ≈ 2,2e7 (4 × 80 kolon), geri hata 5,9e-17: ileri hata çözümün yuvarlaması. Ön kayıtlı eşik koşul
  sayısını hesaba katmamış. Post hoc (`test_im1_posthoc_backward_error`): geri hata ≤ 1e-14, ileri hata ≤ 1e-8.
* **IM2 a = −1e-4.** Yol sınır noktasına hiç varmadı: ds = 0,01'lik ikinci adım u = −1e-4, λ = 0,5'ten tamamlayıcı
  yola (u = +5,9e-4, λ = 1,2) atladı; bulunan "kritik nokta" iki yol arasındaki bir indeks değişimiydi. Küçük kusurda
  iki yol arasındaki uzaklık ~√|a| ölçeğinde, ön kayıtlı adım ondan büyük.

**İlk koşudan sonra değişen (eşikler değişmedi):** `imperfection_study`, mod genliğinin işaret değiştirmesini (x = 0'dan
başlayan yolda δ, a'nın işaretini korur) tamamlayıcı yola atlama sayar; adımı 4'e bölerek yeniden izler (en çok
`refine` = 4 kez), atlama sürerse `ContinuationError` (`branch_jump`). Sonuçta `settings` ve `refinements` var. Test
bir gerek koşul: işareti aynı bir yola atlama görülmez; δ Öklid izdüşümü olduğundan temel yolun φ̂ üzerindeki izdüşümü
sıfır değilse çok küçük a'da yanlış alarm verebilir (modül notları). Post hoc kontrol `test_branch_jump_is_detected_and_refined`:
ön kayıtlı adımla `refine = 0` atlamayı reddeder, varsayılanla a = −1e-4 bir incelmeden sonra (ds = 0,0025) yolu bulur.

İkinci koşu (`burkulma_kusur_ikinci_kosu.txt`): 12 passed, 1 xfailed (IM1; `docs/vv_kutugu.json`).

Öngörüler: IM4 doğru (−5,1e-4, FC1'in farkıyla aynı mertebe). IM5 doğru (δ = 11,7, öngörü 10–15); yol 66 noktaya sığdı.
