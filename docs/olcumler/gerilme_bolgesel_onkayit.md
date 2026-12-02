# Bölgesel gerilme toplaması ve robust gerilme: ön kayıt (RS, RR, RY, E)

Yazıldı: 2026-12-02, koddan sonra, testlerin ve deneyin ilk koşusundan önce. Kod:
`src/toporlogy/optimization/stress_regions.py`, YAML `stress` yanıtının `regions`, `clustering`, `realisations`
seçenekleri (`configuration/components/responses.py`), bir girdiden birden çok kısıt (`configuration/build.py`
`_constraint`). Eşikler ilk koşudan sonra değişmez; tutmayan kontrol strict xfail olarak kalır. Bu kayıttan önce
yalnız bir duman denemesi yapıldı: dört çeşidin kurulup başlangıç tasarımında bir kez değerlendirilmesi (kısıt
adları ve g değerleri; optimizasyon yok, ölçüm yok).

## Neden

README "Known limitations / Stress": bölgesel toplama yok, robust (aşınmış / genişlemiş) gerilme yok, bu depodaki
hiçbir gerilme tasarımı 0/1 tasarımda sınırı tutturmadı (L-bracket: 0/1 ham tepe 1,039 ve 1,016 × σ_lim,
`gerilme.md` §3.6, `gerilme_yukyolu.json`).

## Yöntem

* **Bölgeler.** Alanın ilk ekseni (elemanlar) n bölgeye ayrılır, her bölge ayrı toplanır, her biri bir kısıt.
  `stress_level`: elemanlar sütunlar (yük durumu, gerçekleşme) üzerindeki en büyük değerlerine göre sıralanır,
  sıra n ardışık eşit gruba kesilir; gradyanlı her değerlendirmede yeniden kurulur, çizgi aramada sabit tutulur
  [Holmberg 2013; gruplama kuralı bu kütüphanenin]. `spatial`: eleman merkezlerinde k-means, en uzak nokta başlangıcı,
  sabit.
* **Gerçekleşmeler.** `RealisationField` alanı seçilen gerçekleşmelerde (her biri kendi durum çözümü) değerlendirip
  sütun olarak yan yana koyar; tek toplam bütün gerçekleşmeleri kapsar [da Silva 2019; metin okunmadı].

## Birim kontrolleri (`tests/toporlogy/test_stress_regions.py`)

| # | Kontrol | Eşik |
|:---|:---|:---|
| RS1 | k-means bölgeleri bir bölüntü: her eleman tam bir bölgede; aynı girdiyle iki çağrı aynı | tam eşitlik |
| RS2 | n = 1 (iki kümeleme de) = düz `Aggregated`: değer ve gradyan | bit düzeyinde (fark 0) |
| RS3 | her bölge kısıtının gradyanı merkezi farka karşı (gruplar sabit, h = 1e-6) | göreli ≤ 1e-6 |
| RS4 | `stress_level`: bölge 0'ın en büyük değeri alanın en büyük değeri; bölge boyları en çok 1 farklı | tam |
| RS5 | gradyansız değerlendirme `stress_level` gruplarını değiştirmez | aynı tensörler |
| RS6 | geçersiz girdi açık hatayla: n = 0, n > eleman sayısı, bilinmeyen kümeleme | ValueError |
| RR1 | `RealisationField(alan, ("intermediate",))` zincir projeksiyon → passive ile bitiyorsa düz alanla aynı | bit düzeyinde |
| RR2 | üç gerçekleşmeli alanın toplamının gradyanı merkezi farka karşı (h = 1e-6) | göreli ≤ 1e-6 |
| RR3 | geçersiz gerçekleşme adı ve yinelenen ad açık hatayla | ValueError |
| RY1 | YAML `regions: 4` → `stress_0` … `stress_3` dört kısıt; `name: s` → `s_0` … `s_3` | tam |
| RY2 | YAML `regions` ile `stress` amaç olarak verilirse ConfigError | hata |
| RY3 | YAML `regions` ve `realisations` olmadan `stress` eski yol: değer ve gradyan bit düzeyinde aynı (`stress_lbracket2d`, başlangıç tasarımı) | fark 0 |

## Deney E: L-bracket (`examples/research/stress_lbracket2d.yaml`)

Dört çeşit; başka hiçbir anahtar değişmez:

| Çeşit | Değişiklik |
|:---|:---|
| A | yok (taban) |
| B | `regions: 4, clustering: stress_level` |
| C | `realisations: [eroded, intermediate, dilated]` (robust bloğu yok: varsayılan η_e 0,75, η_d 0,25) |
| D | B + C |

Ölçüm `tests/toporlogy/_lbracket_stress.py`'nin taban ölçümüyle aynı tanım: dönen x̄ ve onun 0,5'te eşiği; ham katı
von Mises / σ_lim, eleman merkezinde, x̄ > 0,5 elemanlarda, dışlama kutusu dışında. Betik
`docs/olcumler/gerilme_bolgesel.py`, kayıt `gerilme_bolgesel.json`.

**Ölçüt (her çeşit için ayrı):** "0/1 tasarımda sınırı tutturur" = 0/1 ham tepe ≤ 1,00 **ve** tek parça kapısı PASS.

**Öngörüler (ölçüt değil, sonuçla birlikte raporlanır):**

* E-A: taban kayıttaki sayıları verir (0/1 1,039; kapı PASS) — aynı kod yolu (RY3).
* E-B: 0/1 tepe A'dan küçük; sınırı tutturup tutturmayacağını bilmiyorum.
* E-C: aşınmış tasarımın gerilmesi kısıtta olduğu için 0/1 tepe ≤ 1,00 tutar (öngörü: evet).
* E-D: C kadar ya da daha iyi; hacim C'den büyük değil.

Tekillik uyarısı geçerli: L köşesi inceltmede tekil (`gerilme.md` §3.4); bu ağdaki uygunluk bir yakınsama iddiası
değildir.

## Sonuç (2026-12-02; ön kayıt `be9189d`'de, ilk koşudan önce)

### Birim kontrolleri

İlk koşu (`gerilme_bolgesel_ilk_kosu.txt`): 11 passed, 4 failed.

| # | Durum | Ölçülen |
|:---|:---|:---|
| RS1 | PASS | |
| RS2 spatial | PASS | değer ve gradyan bit düzeyinde |
| RS2 stress_level | **FAIL** ilk koşuda → PASS (değişiklikten sonra) | g aynı; gradyan ~1e-14 göreli farklı: n = 1'de bile dizin sıralı (permütasyonlu), toplama sırası değişiyor. Kod değişti (aşağıda); eşik değişmedi |
| RS3 spatial | **FAIL** (strict xfail) | merkezi fark h = 1e-6: 2,07e-5 |
| RS3 stress_level | **FAIL** (strict xfail) | 3,86e-6 |
| RS4, RS5, RS6 | PASS | |
| RR1 | PASS | bit düzeyinde |
| RR2 | **FAIL** (strict xfail) | 5,33e-6 |
| RR3, RY1, RY2, RY3 | PASS | |

RS3 / RR2 tanısı (post hoc, `gerilme_bolgesel_fd_tani.txt`): değişmemiş düz gerilme kısıtı aynı ölçümle h = 1e-6'da
2,53e-6 veriyor ve hata h küçüldükçe büyüyor (1e-5'te 1,0e-7, 1e-7'de 4,5e-5): h = 1e-6 yuvarlama bölgesinde.
Ön kayıtlı adım yanlış seçildi (aynı ders: `faz_aci_onkayit.md` MA2). Post hoc, deponun Richardson denetimiyle
(h = 1e-3, `test_stress.py`) ve aynı eşikle: RS3 spatial 3,50e-8, stress_level 1,82e-8, RR2 1,73e-8
(`test_rs3_posthoc_richardson`, `test_rr2_posthoc_richardson`).

**İlk koşudan sonra değişen (eşikler değişmedi):** `Regions.current` gerilme düzeyi gruplarının içinde dizinleri
doğal sırasına koyuyor (üyelik sıraya göre, toplama sırası düz toplamdaki gibi). İkinci koşu
(`gerilme_bolgesel_ikinci_kosu.txt`): 15 passed, 3 xfailed (RS3 ×2, RR2; `docs/vv_kutugu.json`).

### Deney E (`gerilme_bolgesel.py` → `gerilme_bolgesel.json`, `gerilme_bolgesel.txt`; kod `be9189d` + yukarıdaki değişiklik)

| Çeşit | 0/1 ham tepe / σ_lim (merkez) | gri tepe | 0/1 hacim | kapı | ölçüt | 0/1 integration-point tepe | 0/1 uyum / dolu parça | süre |
|:---|---:|---:|---:|:---|:---|---:|---:|---:|
| A taban | 1,0386 | 1,0212 | 0,374 | PASS | tutmadı | 1,360 | 2,50 | 21 s |
| B bölge 4 | 1,0205 | 1,0184 | 0,393 | PASS | tutmadı | 1,499 | 2,47 | 32 s |
| C gerçekleşmeler | **0,6514** | 0,7703 | 0,410 | PASS | **tuttu** | 0,901 | 1,95 | 36 s |
| D bölge + gerçekleşmeler | **0,8436** | 0,9044 | 0,310 | PASS | **tuttu** | 1,275 | 2,73 | 58 s |

Öngörüler: E-A doğru (taban kayıt 1,039 ile aynı). E-B kısmen: tepe A'dan küçük (1,0205 < 1,0386), sınır tutmadı.
E-C doğru. E-D doğru: tuttu ve hacmi C'den küçük (0,310 < 0,410); A'dan da küçük.

Okuma ve sınırlar:

* Dört koşu da `max_iter`'de (120) bitti; optimizerin kendi `feasible` bayrağı dördünde de False. C ve D'de toplam
  kısıt (aşınmış gerçekleşme dahil) 1,029 ve 1,008: sınırın hemen üstünde kalan aşınmış tasarım, eşiklenmiş
  ara tasarımı sınırın altına itiyor. Ölçüt ön kayıttaki gibi 0/1 tasarımın merkez gerilmesi.
* Sonuç çıktı türüne bağlı (`gerilme.md` §3.3): integration-point tepesiyle C tutuyor (0,901), D tutmuyor (1,275).
* B'de bölgeler 1–3'ün değerleri 0,26 / 0,06 / 0,0001: kısıtın yükünü bölge 0 taşıyor; dört bölgeli P-norm bu
  problemde tek bölgeden belirgin farklı değil.
* L köşesi tekil (`gerilme.md` §3.4); bu ağdaki uygunluk yakınsama iddiası değildir. Tek problem, tek ağ.
