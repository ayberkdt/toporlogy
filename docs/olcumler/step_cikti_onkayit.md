# STEP çıktısı (faceted B-rep) — ön kayıt (ST)

Yazıldı: 2026-12-02, koddan sonra, testlerin ilk koşusundan önce. Eşikler ilk koşudan sonra değişmez; tutmayan kontrol
strict xfail olarak kalır. Bu kayıttan önce yalnız modüller içe aktarıldı, ruff / mypy koştu ve ST0'ın parmak izi
değişiklik öncesi kodla (1c10ea2; kaynak ağacı o sırada HEAD ile aynıydı) yazıldı; parmak izi iki kez üretildi, iki
dosya aynı çıktı (belirlenimci). Yazıcının kendisi bu kayıttan önce hiç çalıştırılmadı.

## Neden

README "Known limitations": "**Not provided:** ... STEP or other B-rep output (STL/PLY/OBJ only)."
`post/export.py` modül notu STEP'i yazmamayı "üçgen başına bir düzlem yüz, kocaman ve kullanışsız" gerekçesiyle
seçmişti.

## Ne eklendi

- `post/step.py` `write_step(path, V, F, length_unit="mm", name=None)`: ISO 10303-21, şema AUTOMOTIVE_DESIGN (AP214).
  Gövde (kenarla bağlı kabuk) başına bir `FACETED_BREP`; yüzler `PLANE` üstünde `FACE_SURFACE`, sınırlar `POLY_LOOP`.
  Aynı düzlemde kenarla bağlı üçgenler tek yüzde birleşir (dış döngü + delikler için iç döngüler); eğri bölgede yüz
  başına bir üçgen kalır. Koordinatları tam eşit köşeler önce birleştirilir, hiçbir nokta taşınmaz.
- Reddler (ValueError): kapalı ve manifold olmayan yüzey, hacmi ≤ 0 kabuk (iç boşluk ya da içe dönük üçgenler;
  `BREP_WITH_VOIDS` yazılmaz), dejenere üçgen, sonlu olmayan koordinat, m / cm / mm / um / km dışı birim.
- `export_result(..., length_unit=)` ve "step" biçimi; YAML `post: export` `formats: [.., step]`, birim
  `length_unit` ya da `units.length`.
- Bağımsız okuyucu: `tests/toporlogy/_step_occ_reader.py`, gmsh 4.15.2 (OpenCASCADE) ayrı bir yorumlayıcıda
  (`TOPORLOGY_STEP_READER`; bu oturumda scratchpad'deki ayrı venv). Paketin kendi ortamına gmsh kurulmadı.

## Kontroller (`tests/toporlogy/test_step_export.py`)

Durumlar: bitmiş küre (16³, R 5,5) ve eş eksenli kesin delikli boru (14 × 14 × 10) (`finalize`); voksel blok 5 × 5 × 2
ortasından boydan boya 1 × 1 delikli; iki ayrık 2 × 2 × 2 voksel küp.

| # | Kontrol | Eşik |
|:---|:---|:---|
| ST0 | küre ve boru için `export_result` STL / PLY / OBJ dosyalarının SHA-256'sı, `baseline/st_fingerprint_1c10ea2.json`'a karşı | bit düzeyinde aynı |
| ST1 | dosya yapısı (kendi ayrıştırıcımız): başlık / son, her veri satırı `#n=...;`, kimlikler tek ve 1..N ardışık, her `#ref` tanımlı | dört durumda geçer |
| ST2 | geri okuma: (a) yazılan noktalar birleştirilmiş köşeler, bit düzeyinde; (b) döngülerin işaretli alan toplamı = yüzey alanı; (c) diverjans hacmi = `enclosed_volume`; (d) döngü noktalarının düzleme uzaklığı; dış döngü pozitif, iç döngüler negatif alan | (a) tam; (b, c) ≤ 1e-10 göreli; (d) ≤ 1e-9 köşegen |
| ST3 | kapalılık: her yönlü döngü kenarı tam bir kez, tersi de var | dört durumda geçer |
| ST4 | OpenCASCADE okuması: hacim sayısı = gövde sayısı; yüzey sayısı = yazılan yüz sayısı; hacim (GProp) = `enclosed_volume`; sınır kutusu | hacim ≤ 1e-9 göreli; kutu ≤ 1e-5 köşegen |
| ST5 | birim: delikli blok mm, cm, m ile; OpenCASCADE hacim oranları (mm'ye çevirerek okur) | cm/mm = 1e3, m/mm = 1e9, ≤ 1e-9 göreli |
| ST6 | birleştirme: delikli blok tam 10 yüz, 2'si birer iç döngülü, 1 brep; iki küp 12 yüz, 0 iç döngü, 2 brep | tam |
| ST7 | gözlem (ölçüt değil): küre ve boruda yüz / üçgen sayısı ve dosya boyutu | — |
| ST8 | reddler: açık yüzey, manifold olmayan kenar (köşegen iki voksel), iç boşluk (3³ blok, merkez boş), içe dönük üçgenler, "in" birimi, NaN; `export_result` step birimsiz ve "iges"; `export` adımı birimsiz step, "iges", `units.length: in` | ValueError |
| ST9 | `export` post adımı: `units.length: mm` ile [stl, step] → dosyalar yazılır, ST1-ST3 geçer; `length_unit: m` birimsiz yapılandırmada; okuyucu varsa OpenCASCADE hacmi mm'de V, m'de 1e9 V | ST1-ST3; ≤ 1e-9 göreli |

ST4, ST5 ve ST9'un OpenCASCADE yarısı `TOPORLOGY_STEP_READER` yoksa atlanır; kayıtlı koşu onu ayarlayarak yapılır.

**Öngörüler (ölçüt değil):** küre: yüz sayısı ≈ üçgen sayısı (eğri yüzey); boru: kesin delik eğri, uç yüzler
yoğunluktan geldiği için tam düzlem olmayabilir; OpenCASCADE hacim farkı ~1e-13.

## Kapsam dışı

Düzgün (NURBS) yüzey uydurma, iç boşluklu katı (`BREP_WITH_VOIDS`), açık yüzey (`SHELL_BASED_SURFACE_MODEL`),
inç / fit birimleri, renk / katman / montaj, AP242 PMI. Ticari bir CAD programıyla açma denenmedi; bağımsız okuma
yalnız OpenCASCADE.

## Sonuç (2026-12-02)

İlk koşu (`step_cikti_ilk_kosu.txt`, `TOPORLOGY_STEP_READER` ayrı venv'deki gmsh 4.15.2): 14 geçti, 0 kaldı. Kod ve
test ilk koşudan sonra değişmedi.

| # | Ölçülen | Durum |
|:---|:---|:---|
| ST0 | küre ve boru STL / PLY / OBJ SHA-256'ları parmak iziyle aynı | geçti |
| ST1 | dört durumda yapı ve referanslar | geçti |
| ST2 | noktalar bit düzeyinde; alan farkı ≤ 5,6e-16; hacim farkı ≤ 5,7e-14 (boru), 2,2e-15 (küre); düzlem uzaklığı ≤ 2,4e-10 (boru; köşegen ~17,1, eşik ~1,7e-8; OpenCASCADE sınır kutusundan, tolerans payı dahil) | geçti |
| ST3 | dört durumda her yönlü kenar bir kez, tersi var | geçti |
| ST4 | OpenCASCADE: küre 1 hacim, 18 236 yüz, 699,2666; boru 1 hacim, 17 465 yüz, 454,3831; delikli blok 1 hacim, 10 yüz, 48; iki küp 2 hacim, 6 + 6 yüz, 8 + 8; hacimler ≤ 1e-9; sınır kutusu OpenCASCADE toleransı (1e-7) kadar geniş | geçti |
| ST5 | mm 48, cm 4,8e4, m 4,8e10 | geçti |
| ST6 | delikli blok (10, 2, 1); iki küp (12, 0, 2) | geçti |
| ST7 | küre: 18 236 yüz / 18 236 üçgen, 6,05 MB; boru: 17 465 yüz / 17 472 üçgen, 5,81 MB (~330 bayt / üçgen; ikili STL 50 bayt / üçgen) | gözlem |
| ST8 | bütün reddler ValueError | geçti |
| ST9 | `export` adımı mm ile [stl, step], birimsiz yapılandırmada `length_unit: m`; OpenCASCADE 454,3831 ve 4,543831e11 | geçti |

**Öngörülerle karşılaştırma:** küre yüz = üçgen (öngörüldüğü gibi). Borunun uç yüzleri tam düzlem değil: 17 472
üçgenden yalnız 7 çift birleşti, yani yoğunluktan gelen düz görünen yüzler yazıcının 1e-9 toleransında düzlem değil.
Bitmiş bir parçanın STEP'i bu yüzden pratikte üçgen başına bir yüz taşır ve ikili STL'nin ~6,6 katı büyüklüktedir;
birleştirme tam düzlem yüzlerde işe yarar (bu kayıtta ölçülen: voksel yüzeyi); kesin düzlem `Keep` / `Cut` yüzleri denenmedi. Bu README'deki
sınırlamaya yazıldı.

**Regresyon** (`step_cikti_regresyon.txt`; dışa aktarma, post, temel çizgi, anlık görüntü, mimari dosyaları): 137
geçti, 11 xfail, 1 atlandı, 2 kaldı. (1) `test_catalog_ledger.py`: ST4/ST5'in `skipif` noktası kütükte yoktu;
`docs/vv_kutugu.json`'a eklendi. (2) `test_architecture.py`: önceki turun `fem.follower` → `boundary` içe aktarması
(STEP koduyla ilgisiz; düzeltme ve kaydı `takipci_yuk_onkayit.md`'de). İkinci koşu: `step_cikti_regresyon2.txt`.
