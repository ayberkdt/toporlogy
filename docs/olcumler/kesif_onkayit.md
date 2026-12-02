# Ön kayıt: ön tasarım keşfi, vekil model, uzay daraltma ve çok sadakatli köprü

Görev: kullanıcının 2 Aralık 2026 isteği: ön tasarımda tasarım uzayını az sayıda koşuyla keşfetmek, istenen
geometri aralığını daraltmak ve seçilen adayları final (ince ağ) analizine taşımak. Dal
`claude/surrogate-exploration`, taban `main` = `bb78e79`.

Yazıldı: 2026-12-02 12:16 +0300 (`date` çıktısı). Bu dosya yeni modüllerin ilk satırından ve ilk test koşusundan önce
yazıldı; koşudan sonra değiştirilmez. Sonuçlar `kesif.md` dosyasına yazılır. Bu dosyanın SHA-256 özeti, ilk test
koşusundan önce `kesif_onkayit.sha256` dosyasına yazılır (commit yapılmadığı için kanıt bu özettir).

Kurallar: tutmayan ön kayıtlı kontrol gevşetilmez; test `xfail(strict=True)` olarak kalır, ölçülen değer docstring'e
ve `kesif.md`'ye yazılır. Sonradan eklenen her kontrol "post hoc" etiketlenir. Testlerdeki bütün fonksiyonlar
analitik ve SENTETİKTİR (Branin, Borehole, Forrester, Ishigami türü); bir ölçüme dayanmaz.

## 0. Tasarım kararları

### 0.1 İş akışı (üç aşama)

1. **Keşif** (ucuz model: kaba ağ, az iterasyon): maximin Latin hiperküpü ile başlangıç, ardından dalgalar. Her
   dalgada her çıktıya bir Gauss süreci (GP) uydurulur; gereksinimlerden (ör. uyum ≤ c) **makul olmayanlık**
   (implausibility) hesaplanır ve uzay "henüz elenmemiş" (NROY) bölgeye daraltılır; yeni noktalar yalnız NROY içinden
   seçilir: yarısı iyileştirme (log beklenen iyileşme, kısıtlı), yarısı belirsizliği en büyük yer (sınırı inceltme).
2. **Köprü** (pahalı model: ince ağ): NROY içindeki keşif noktalarından iç içe (nested) bir alt küme pahalı modelde
   koşulur; Kennedy–O'Hagan AR(1) eş-kriging (özyinelemeli biçim) ucuz modeli düzeltir; NROY ve aday bölge düzeltilmiş
   tahminle yeniden hesaplanır.
3. **Final**: yakın-optimum ve NROY kesişiminden birbirinden uzak k aday seçilir, pahalı modelde **gerçekten**
   koşulur; tahmin ile gerçek değer standartlaştırılmış hatayla karşılaştırılır. Bir sonuç yalnız gerçek koşudan
   PASS/FAIL alabilir; vekil tahmini hiçbir zaman sonuç diye raporlanmaz (README'deki kuralın aynısı).

### 0.2 Modern sistemlerden alınanlar (hafızadan; bu oturumda kaynak okunmadı)

- Kriging/GP, ARD Matérn 5/2, REML: DiceKriging / SMT / BoTorch'un varsayılanlarına yakın.
- Kapalı biçimli birini-dışarıda-bırak (LOO) hatası: Dubrule (1983) formülü; Q² ve standart hata kapsaması.
- Log-EI: Ament vd. (2023) "Unexpected improvements to expected improvement" (BoTorch `LogEI`); sayısal olarak
  kararlı log h(z), z → −∞'da asimptotik açılım.
- Kısıtlı EI = EI × olurluk olasılığı (Schonlau 1997 / Gardner 2014); olurlu nokta yoksa yalnız olurluk olasılığı.
- Toplu seçim: Kriging inananı (Ginsbourger vd. 2010).
- İki amaçlı: beklenen hiperhacim iyileşmesi (EHVI, Emmerich), yarı-Monte Carlo ile.
- Uzay daraltma: tarihçe eşleme (history matching; Craig vd. 1996, Vernon vd. 2010), 3σ kuralı Pukelsheim (1994):
  tek tepeli her dağılımda P(|X−μ| ≥ 3σ) ≤ 4/81.
- Çok sadakat: Kennedy–O'Hagan (2000) AR(1), Le Gratiet (2013) özyinelemeli eş-kriging, iç içe tasarım.
- Örneklem büyüklüğü: Loeppky, Sacks, Welch (2009) "n = 10d" kuralı.
- Duyarlılık: GP ortalaması üzerinde Sobol indisleri (depodaki `uq.sobol_indices` yeniden kullanılır).
- Gizli kısıt (çöken koşu): 0/1 göstergesine GP regresyonu; bir sınıflandırıcı değil, sezgisel (heuristic) olarak
  etiketlenir.

### 0.3 Modüller (yalnız yeni dosya; mevcut koda dokunulan yer: CLI'ye `explore` komutu)

- `optimization/surrogate.py`: `GaussianProcess` (birim küpe ölçekleme, sabit / doğrusal / kullanıcı trendi,
  REML ile hiperparametre, torch autograd gradyanı + L-BFGS-B çok başlangıç, nugget tahmini), kapalı biçimli LOO,
  tanılama (Q², RMSE, %95 kapsama, `trustworthy`), `condition` (aynı hiperparametrelerle veri ekleme),
  `CoKriging` (iç içe tasarım zorunlu).
- `optimization/acquisition.py`: log-EI, olurluk olasılığı, kısıtlı log-EI, 2-B hiperhacim, EHVI (yarı-MC).
- `optimization/exploration.py`: `DesignVariable` (sürekli / tamsayı / log ölçek), `DesignSpace` (maximin LHS),
  `Requirement`, makul olmayanlık, NROY örnekleme ve kutusu, yakın-optimum bölge, çeşitli aday seçimi, `explore`
  sürücüsü (tek ve iki sadakat), sonuç kaydı (JSON).
- `execution/exploration_runs.py`: `RunCache` (çözülmüş yapılandırmanın ve kaynak kodun SHA-256'sı ile; aynı analiz
  hiçbir keşifte ikinci kez çözülmez), `ConfigEvaluator` (nokta → `--set` geçersiz kılmaları → koşu → çıktılar).
- CLI: `python -m toporlogy explore CONFIG --var KEY=LO:HI[:int|:log] ...`.

### 0.4 Topoloji optimizasyonuna özgü kararlar

- TO çıktısı parametrenin düzgün fonksiyonu değildir (farklı yerel optimumlar): nugget her zaman tahmin edilir; bu
  "gürültü" GP'nin ayırt ettiği şeydir. Saf enterpolasyon yalnız açıkça `noise="none"` ile.
- Yakınsamamış ya da hata veren koşu atılmaz: kayıtta durur; çıktı GP'lerine yalnız sonlu çıktılı koşular girer,
  çöken koşular gizli kısıt GP'sine girer.
- Önbellek anahtarı kaynak kodu da içerir; kod değişince eski sonuç varsayılan olarak yeniden kullanılmaz
  (`reuse="any-code"` ile kullanılır ve raporda sayılır).

## 1. Tolerans gerekçesi

Cebirsel özdeşlikler (LOO kapalı biçimi = yeniden uydurma, EHVI sıfır belirsizlik sınırı) float64'te 1e-8 göreli
(koşullanma sayısı 1e6'ya kadar olan korelasyon matrislerinin çözümü). Gradyan: merkezi fark, göreli 1e-5.
Doğruluk eşikleri (Q², boşluk) bu tür problemler için yayımlanmış tipik değerlerin altında bırakıldı; hepsi sabit
tohumla deterministik. Kapsama eşikleri, ML/REML hiperparametreli GP'nin bilinen aşırı güveni nedeniyle %95 değil
%80 alt sınırla yazıldı.

## 2. Vekil model (S)

| # | Kontrol | Referans / bağımsız taraf | Eşik |
|:--|:---|:---|---:|
| S1 | Gürültüsüz veri, `noise="none"`, 2-B, 15 nokta | eğitim verisi | max\|μ(xᵢ)−yᵢ\| / aralık(y) ≤ 1e-6; sd(xᵢ) ≤ 1e-3 σ |
| S2 | Kapalı biçimli LOO (ortalama ve varyans), 3-B, 20 nokta, sabit ve doğrusal trend, nugget > 0 | aynı hiperparametre ve σ² ile n kez yeniden kurma | göreli ≤ 1e-8 |
| S3 | REML log-olabilirliğinin gradyanı (autograd) | merkezi fark | göreli ≤ 1e-5 |
| S4a | Branin, 30 maximin LHS | 1000 Sobol test noktası | Q²_test ≥ 0,97 |
| S4b | Borehole (8-B), 80 maximin LHS | 1000 test noktası | Q²_test ≥ 0,98 |
| S5 | Branin S4a: standartlaştırılmış test hatası | ±1,96 içinde kalan pay | ≥ 0,80 |
| S6 | 2-B, 100 nokta, gürültü σₙ = 0,05·std(f) | tahmin edilen gürültü varyansı / gerçek | ∈ [0,4; 2,5] |
| S7 | S4a ve S4b: LOO RMSE / test RMSE | — | ∈ [0,5; 2] |
| S8a | Forrester çok sadakat: 11 ucuz, 4 pahalı (iç içe {0; 0,4; 0,6; 1}) | 201 test noktası; yalnız pahalı GP | eş-kriging RMSE ≤ 0,25 × yalnız-pahalı RMSE |
| S8b | Aynı | ρ (yapı gereği 2) | ρ̂ ∈ [1,8; 2,2] |
| S9 | Reddedilenler | sonlu olmayan y, sınır dışı x, boyut uyumsuzluğu, iç içe olmayan eş-kriging tasarımı, n < p + 2 | hata |

## 3. Edinim (A)

| # | Kontrol | Referans | Eşik |
|:--|:---|:---|---:|
| A1a | log-EI, z ∈ [−5; 5] | doğrudan σ(zΦ(z) + φ(z)) (scipy.stats) | göreli ≤ 1e-12 (log değil, EI değeri) |
| A1b | log-EI, z ∈ {−10, −20, −40} | asimptotik açılım φ(z)/z²·(1 − 3/z² + 15/z⁴ − 105/z⁶) | log farkı ≤ 1e-6 (z = −10 için 1e-4); sonlu |
| A2 | Olurluk olasılığı ve kısıtlı log-EI | Φ çarpımı; olurlu nokta yokken log-PoF | göreli ≤ 1e-12 |
| A3 | EGO, Branin, 10 başlangıç + 20 (tek tek) | küresel min 0,397887 | en iyi gözlem − min ≤ 0,05; ve 5 tohumun ortancasında aynı bütçeli maximin LHS'den iyi |
| A4 | Kısıtlı EGO: Branin, kısıt x₁ + x₂ ≥ 10 (birim olmayan Branin koordinatı), 10 + 25 | 400×400 ızgarada olurlu minimum | en iyi olurlu gözlem − ızgara min ≤ 0,02 × aralık(f) |
| A5 | Kriging inananı q = 4 | sıralı seçim | 1. nokta sıralı seçimle aynı; çiftler arası min uzaklık (birim) > 1e-3 |
| A6a | 2-B hiperhacim | 2000×2000 ızgara sayımı | ≤ 1e-3 göreli |
| A6b | EHVI, sd → 1e-12 | deterministik hiperhacim iyileşmesi | göreli ≤ 1e-8 |
| A6c | EHVI yarı-MC (n = 4096) | bağımsız düz MC, n = 2·10⁵ | fark ≤ 4 SH(düz MC) |

## 4. Daraltma ve aday (N)

| # | Kontrol | Referans | Eşik |
|:--|:---|:---|---:|
| N1 | Branin, gereksinim f ≤ 20, saf daraltma, bütçe 40 | 20000 Sobol noktada gerçek f | gerçekten kabul edilebilir noktaların son NROY'da kalan payı ≥ 0,99; NROY payı ≤ 2 × gerçek kabul payı |
| N2 | Ulaşılamaz gereksinim (f ≤ min f − 10) | — | istisna değil, `reachable = False` ve en küçük makul olmayanlık > 3 raporu |
| N3 | y = sin(2πx₁) + x₂² + 0·(x₃, x₄, x₅), 60 nokta | — | etkisiz değişkenlerin ST ≤ 0,01; etkili ≥ 0,1; tarama listesi tam olarak {x₃, x₄, x₅} |
| N4 | Aday seçimi, k = 5 | yakın-optimum havuz | her aday P(iyi) ≥ 0,5; min çift uzaklığı ≥ havuzdan rastgele 5'lilerin (200 deneme) ortancası |
| N5 | Makul olmayanlık formülü | elle: max(0, μ−üst, alt−μ)/√(sd² + uyumsuzluk²) | ≤ 1e-14 |

## 5. Sürücü, önbellek, CLI (C)

| # | Kontrol | Referans | Eşik |
|:--|:---|:---|---:|
| C1 | Önbellek anahtarı | aynı çözülmüş yapılandırma farklı yazım sırası → aynı anahtar; farklı değer → farklı; isabette çözücü çağrılmaz (sayaç) | tam |
| C2 | Kod parmak izi değişimi | `same-code` → ıska; `any-code` → isabet ve raporda sayılır | tam |
| C3 | CLI uçtan uca: mbb2d 30×10, 2 değişken, bütçe 8 + 2 aday | — | çıkış kodu 0 ya da 1, `exploration.json` ve `samples.csv` yazılır; aynı önbellekle ikinci koşu **0** yeni çözüm |
| C4 | İki sadakat sürücüsü, analitik ucuz/pahalı çift (2-B) | yoğun ızgarada gerçek kısıtlı optimum | pahalı değerlendirme sayısı ≤ bütçe; doğrulanan adayların ≥ %60'ı gerçekten olurlu; en iyi doğrulanan aday gerçek optimumun %5'i içinde |
| C5 | Reddedilenler | yapılandırmada olmayan yol, alt ≥ üst, bütçe < başlangıç tasarımı, bilinmeyen çıktı adı | `ConfigError` / `ValueError`, koşu başlamadan |
| C6 | Çöken koşu | bir bölgede hata veren analitik model | kayıtta "failed", istatistik/GP çökmez, sonraki dalgalar o bölgeden uzaklaşır (son dalgada çöken nokta oranı ilk dalgadakinden küçük) |

## 6. Kapsam dışı (söylenir, ölçülmez)

Çok amaçlı için ≥ 3 amaç; kategorik değişkenler; yerel olmayan (non-stationary) çekirdekler; yüksek boyut (d > 15;
KPLS / SAASBO gibi yöntemler eklenmedi); paralel koşu yürütmesi (toplu seçim var, yürütme sıralı); eş-kriging'de ρ
belirsizliğinin tahmin varyansına katkısı (Le Gratiet'in tam formülü yerine eklenti yaklaşımı).
