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
