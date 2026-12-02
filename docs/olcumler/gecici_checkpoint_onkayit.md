# Geçici fiziklerde bellek sınırlı adjoint (checkpoint): ön kayıt (CK)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Kod: `TransientHeat.march`,
`Newmark.march`, `TransientHeatPhysics.time_integral`, `NewmarkPhysics.time_integral`, fizik seçeneği
`checkpoint_every` (Python ve YAML), `optimization/transient.py` yanıt dalları, `fem/grid_spd.py` `_Solve`'un çözümü
`ctx.u` özniteliği yerine `save_for_backward` ile tutması. Eşikler ilk koşudan sonra değişmez; tutmayan kontrol strict
xfail olarak kalır. Bu kayıttan önce yalnız modüller içe aktarıldı (koşu yok) ve **değişiklikten önceki kodla**
(`7e5ea6b`) parmak izi yazıldı: `tests/toporlogy/_ck_fingerprint.py` → `baseline/ck_fingerprint_7e5ea6b.json`.

## Neden

README "Known limitations / Transient" ve `optimization/transient.py`: "the graph holds every step, no
checkpointing". Bellek adım sayısıyla doğrusal büyüyor.

## Yöntem

* Yanıt yürüyüş sırasında biriktirilir (geçmiş saklanmaz): J = Σ_n w_n vᵀx_n.
* `checkpoint_every` = m: adımlar m'lik kesimlerde `torch.utils.checkpoint.checkpoint` (non-reentrant) altında
  koşar; ileri geçişten sonra yalnız kesim sınırlarındaki durumlar tutulur, her kesim geri geçişte yeniden koşar.
  Tutulan bellek O(N/m + m) durum, bedeli bir ileri yürüyüş daha.
* `GridSPD` çözümü autograd'ın saklanan tensörü olmadan checkpoint onu bırakamaz (öznitelikte duran dizi graf
  düğümüyle yaşar); bu yüzden `save_for_backward`'a taşındı. Değerler aynı: CK0 bit düzeyinde.
* Ölçülen bellek: ileri geçiş sırasında autograd'a saklanan tensörlerin bayt toplamı
  (`torch.autograd.graph.saved_tensors_hooks`, `test_checkpoint_adjoint.py` D3b'nin ölçüsü). Geri geçişteki tepe
  (bir kesimin yeniden koşusu) **ölçülmüyor**; O(m) durum olarak yalnız kuramsal.

## Kontroller (`tests/toporlogy/test_transient_checkpoint.py`)

Problemler: `test_transient_study.py`'nin `heat_cfg(2)` (12 × 6, N = 12), `heat_cfg(3)` (6 × 3 × 3) ve `dyn_cfg(2)`
(N = 30); tasarım x = 0,2 + 0,7·U(0, 1), tohum 2.

| # | Kontrol | Eşik |
|:---|:---|:---|
| CK0 | `checkpoint_every` verilmeden heat2d, heat3d, dyn2d Study değeri ve gradyanı, ve doğrudan bir `GridSPD` çözümünün J, dc, dr'si `ck_fingerprint_7e5ea6b.json` ile | bit düzeyinde |
| CK1 | `checkpoint_every` = m ∈ {1, 3, 8, N, N + 5} ile Study değeri ve gradyanı varsayılana karşı (heat2d, dyn2d; heat3d yalnız m = 4) | değer göreli ≤ 1e-14, gradyan ‖Δ‖/‖g‖ ≤ 1e-12 |
| CK2 | saklanan bayt, ileri geçiş: heat2d ve dyn2d N = 64, m = 8, varsayılan yanıt yoluna (geçmiş + toplam) karşı | ≤ 0,25 × varsayılan |
| CK3 | ölçekleme: N = 64 → 128, varsayılan yolun saklanan baytı; m = 8 yolunun saklanan baytı (heat2d) | ikisi de oran ∈ [1,8, 2,2] |
| CK4 | bir Study değerlendirmesinde (değer + gradyan) `GridSPD` çözüm sayısı: m = 8 ≤ 2 × varsayılan; `n_factorizations` artışı varsayılanla aynı; `n_runs` her iki yolda 1 artar | tam |
| CK5 | geçersiz `checkpoint_every` (0, −2, 2,5, True, "4") fizik kurucusunda ve YAML'da açık hata | ValueError / ConfigError |

**Öngörüler (ölçüt değil):** CK2 oranı ≈ 1/8 ile 1/4 arası (kesim sınırları + toplamın skaler düğümleri); CK1
değer farkı toplama sırasından (≤ birkaç ulp), gradyan farkı ~1e-15.

## Kapsam dışı

Kesim uzunluğu kullanıcının; otomatik seçim (√N) ve diske yazma yok. Geri geçiş tepe belleği ölçülmüyor.
