# 3-D lif yönü tasarımı — ön kayıt (FA)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Eşikler ilk koşudan sonra değişmez; tutmayan kontrol
strict xfail olarak kalır. Bu kayıttan önce yalnız modüller içe aktarıldı, ruff / mypy koştu ve FA0'ın parmak izi
değişiklik öncesi kodla (9d57efc; kaynak ağacı o sırada HEAD ile aynıydı) yazıldı (test koşusu yok).

## Neden

README "Known limitations": "The fibre angle is a design block in 2-D only; 3-D orientation design is not
implemented." Katalog kuralı `angle_3d` UNSUPPORTED.

## Ne eklendi

- `core/material_field.py`: `fibre_constants(C6)` (eksen 1 etrafında enine izotrop ya da izotrop faz; başka simetri
  ValueError) ve `stiffness_along(sabitler, A)`: Spencer gösterimi, C yalnız A = a ⊗ a'ya bağlı (açı, a'nın işareti,
  lif etrafındaki eksen takımı girmez).
- `design/orientation.py`: 3-D'de açı bloğu iki değişken taşır (azimut θ, yükseliş φ); zincir açı değil A alanını
  yayımlar. `OrientationTensorFilter`: A'nın altı bileşeni yoğunluk süzgecinin koni ağırlıklarıyla süzülür, en büyük
  özdeğerden (torch `eigvalsh`) kapalı biçimde P = ã ⊗ ã kurulur (özvektörsüz; iki küçük özdeğerin çakışması türevi
  bozmaz).
- `design/phases.py` `TensorPhases`: 3-D'de `rotate: true` fazlara `stiffness_along`.
- YAML: `embed.angle` 3-D'de `elevation_bounds`, `elevation_start`, `keep_elevation`; örnek
  `examples/research/fiber_angle_cantilever3d.yaml`.

## Kontroller (`tests/toporlogy/test_angle3d.py`)

| # | Kontrol | Eşik |
|:---|:---|:---|
| FA0 | 2-D açı yolu: `fiber_angle_cantilever2d.yaml` ve `fiber_matrix_angle_cantilever2d.yaml` (12 × 6) değerlendirmesi (f0, df0, g, dg), `baseline/fa_fingerprint_9d57efc.json`'a karşı | bit düzeyinde aynı |
| FA1 | a = e₁'de `stiffness_along` = malzeme çerçevesindeki C (enine izotrop, eksen 0; ve izotrop faz) | ≤ 1e-14 max \|C\| |
| FA2 | 20 rastgele a: `stiffness_along` = R e₁ = a olan iki farklı dönmeyle (lif etrafında 0,8 rad farklı) `rotate4` | ≤ 1e-13 max \|C\| |
| FA3 | eksen dışı modül: lifle ψ açısı yapan d yönünde 1/(d d : S(a) : d d), malzeme çerçevesi uyumundan kapalı biçime (1/E = S11 c⁴ + (2S12 + S66) s² c² + S22 s⁴) karşı, 10 (a, d) çifti | ≤ 1e-12 göreli |
| FA4 | süzgeç: (a) düzgün alan → P = a ⊗ a; (b) a / −a dama tahtası → aynı P; (c) rastgele alanda P² = P, tr P = 1; (d) P'nin ekseni NumPy `eigh`'in en büyük özvektörü | (a, b) ≤ 1e-14; (c, d) ≤ 1e-12 |
| FA5 | 3-D konsol 6 × 3 × 3, enine izotrop faz, yoğunluk + yön (eleman), rastgele x: df0 merkezi farka (adım 1e-6) karşı, iki yoğunluk, iki azimut, iki yükseliş girdisi; süzgeçsiz ve rmin 1,5 | max \|Δ\| ≤ 1e-6 max \|fd\| |
| FA5b | aynı, süzgeçli, düzgün hizalı başlangıçta (süzülmüş Ã tam rank 1: iki sıfır özdeğer) | sonlu ve ≤ 1e-6 |
| FA6 | 3-D çubuk 8 × 2 × 2, tek global yön (θ, φ) = (35°, 20°), uç yüzde düzgün çekme, yalnız katı cisim mesnetleri: uyum = F² L / (A E(ψ)) (homojen durum, kapalı biçim FA3 formülüyle) | ≤ 1e-10 göreli |
| FA7 | yalnız yön tasarımı (density false), 3-D konsol 12 × 3 × 3, uçta −z yükü, başlangıç θ = 30°, φ = 45°, rmin 1,5, MMA 40 iterasyon: son uyum, bütün lifler x boyunca olan tasarımın uyumuna karşı; ortalama P_xx | c_son ≤ c(x); ortalama P_xx ≥ 0,9 |
| FA8 | reddler: 3-D'de ortotrop (enine izotrop olmayan) dönen faz; bütün dönen fazlar izotrop; 2-D'de yükseliş anahtarı; 3-D'de π'den farklı period | ValueError |
| FA9 | YAML örneği (`fiber_angle_cantilever3d.yaml`, ağ 8 × 2 × 2'ye küçültülmüş) 3 iterasyon: sonlu amaç, tasarım vektörü [yoğunluk \| azimut \| yükseliş] | koşar, uzunluk 3 × n_design |

**Öngörüler (ölçüt değil):** FA2 ~1e-15; FA5 ~1e-8; FA7 ortalama P_xx ~0,95, c_son c(x)'in biraz altında (mesnet ve
yük yakınında eğik lifler).

## Kapsam dışı

Ortotrop (üç farklı eksenli) fazın tam çerçeve tasarımı (lif etrafındaki dönme yok), faz başına ayrı yön, 3-D yön
alanının VTU / sonuç dosyasına yazılması, lif sürekliliği / üretilebilirlik kısıtları.

## Sonuç (2026-12-02)

İlk koşu (`aci3d_ilk_kosu.txt`): 11 geçti, 2 kaldı (FA6, FA7).

| # | Ölçülen | Durum |
|:---|:---|:---|
| FA0 | iki 2-D örneğin f0, df0, g, dg değerleri parmak iziyle bit düzeyinde aynı | geçti |
| FA1 | enine izotrop ve izotrop faz ≤ 1e-14 | geçti |
| FA2 | 1,02e-15 | geçti |
| FA3 | 1,02e-15 | geçti |
| FA4 | (a)–(d) | geçti |
| FA5 | süzgeçsiz 6,63e-8; rmin 1,5: 3,04e-8 | geçti |
| FA5b | 1,06e-8, gradyan sonlu | geçti |
| FA6 | ilk koşu 5,21e-10 (test hatası, aşağıda); düzeltmeden sonra 5,12e-14 (`aci3d_ikinci_kosu.txt`) | geçti (test düzeltmesinden sonra) |
| FA7 | c_son 93,95 ≤ c(x) 113,8; ortalama P_xx 0,8693 < 0,9 | uyum yan tümcesi geçti; hizalama strict xfail |
| FA8 | dört ret ValueError | geçti |
| FA9 | örnek 8 × 2 × 2'de 3 iterasyon, n_var = 3 n_design | geçti |

**İlk koşudan sonra değişenler (yalnız testler; eşik ve üretim kodu değişmedi):**

- FA6: testin referansı lif yönünü `torch.tensor(th)` ile, yani float32 kurmuştu; ψ ~1e-8 hatalı çıktı. Tanı
  (`aci3d_fa6_tani.txt`): sonlu eleman uyumu float64 kapalı biçime uyuyor; aynı float32 yönle kurulan Spencer S(a)
  kapalı biçimden 2,9e-8 sapıyor; sağ yüzde u_x yayılımı ≤ 2,5e-13 L (homojen durum). Referans float64'e çekildi.
- FA7 iki teste bölündü: uyum yan tümcesi (`test_fa7_direction_only_design_beats_fibres_along_x`, geçiyor) ve
  hizalama yan tümcesi (strict xfail, `docs/vv_kutugu.json`). Öngörü yanlıştı: uyum optimumu lifleri mesnet ve yük
  yakınında x'ten çeviriyor, uyum yine de bütün liflerin x boyunca olduğu tasarımdan %17 düşük.
- Gözlem: FA7'de MMA alt probleminin duali 4 adımda yakınsamadı (`MMASubproblemWarning`). Yön-yalnız tasarımın tek
  kısıtı (hacim ≤ 1) sabit ve gradyanı sıfır; kurulumun özelliği, kontrol bunu ölçmüyor.
