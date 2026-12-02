# Keşif dilimi kaynakçası

Bu liste `design_space`, `history_matching`, `surrogate`, `acquisition`, `exploration` ve `exploration_runs`
modüllerinin docstring'lerinde geçen her `[Anahtar]` atfını ve testlerin dayandığı kaynakları toplar. Künyeler
`docs/olcumler/kesif_kaynaklar.py` ile çekilen kayıtlardan yazıldı (`kesif_kaynaklar.json`, çekim 2026-12-02;
DOI'ler için Crossref, arXiv için özet sayfasındaki `citation_*` etiketleri). Betik başlığı eşleşmeyen ya da
bulunamayan kaydı çıkış kodu 1 ile bildirir; son koşu: 19 DOI ve 3 arXiv kaydı, 0 uyuşmazlık.

Düzey etiketleri neyin okunduğunu söyler:

- **[Ö]** içerik okundu; koddaki eşitlik ya da cümle kaynakla karşılaştırıldı (yeri yazılı).
- **[K]** yalnız kayıt doğrulandı (başlık, yazar, cilt, sayfa); içerik bu çalışmada okunmadı.
- **[H]** koddaki içerik cümlesi doğrulanmadı; genel bilgiden ya da ikincil kaynaktan aktarıldı.

Bir girdinin künyesi [K] düzeyinde, koddaki bir cümlesi [H] düzeyinde olabilir; ikisi ayrı yazılır.

## Docstring atıfları

- **[Ament2023]** Ament, S.; Daulton, S.; Eriksson, D.; Balandat, M.; Bakshy, E. (2023). Unexpected Improvements to
  Expected Improvement for Bayesian Optimization. arXiv:2310.20708v2 (ilk sürüm 2023-10-31, v2 2024-01-18).
  https://arxiv.org/abs/2310.20708v2
  Düzey [Ö]: eşitlik 9, `log h(z)`'nin üç dalı (z > −1 doğrudan; kuyrukta ölçekli tamamlayıcı hata fonksiyonu
  erfcx ile; en uçta asimptotik seri). Kod `acquisition.log_expected_improvement`; seriye geçiş eşiği −1e3
  kodun kendi sabitidir (`SERIES_BELOW`), kaynakla karşılaştırması 50 basamaklı mpmath testidir (H5, H5b).

- **[Craig1996]** Craig, P. S.; Goldstein, M.; Seheult, A. H.; Smith, J. A. (1996). Bayes Linear Strategies for
  Matching Hydrocarbon Reservoir History. *Bayesian Statistics 5*, Oxford University Press, s. 69–96.
  https://doi.org/10.1093/oso/9780198523567.003.0004
  Düzey [K]. "History matching" ve olasılık dışılık (implausibility) kurgusunun kaynağı olarak anılır; kod
  `history_matching.implausibility`. Kurgunun ayrıntısı bu çalışmada okunmadı.

- **[Dubrule1983]** Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood. *Journal of the
  International Association for Mathematical Geology* 15(6), 687–699. https://doi.org/10.1007/BF01033232
  Düzey [K]. Eğilimli (universal) Kriging için kapalı biçimli birini-dışarıda-bırak, Q = R⁻¹ − R⁻¹F(FᵀR⁻¹F)⁻¹FᵀR⁻¹.
  Formül kaynaktan değil, F = 0 özel hâlinin [RasmussenWilliams2006] eş. 5.12 ile çakışmasından ve özel
  trendle n kez yeniden kurmayla karşılaştıran testten (H11, `tests/toporlogy/test_surrogate.py`) güvence alır.

- **[Emmerich2006]** Emmerich, M. T. M.; Giannakoglou, K. C.; Naujoks, B. (2006). Single- and multiobjective
  evolutionary optimization assisted by Gaussian random field metamodels. *IEEE Transactions on Evolutionary
  Computation* 10(4), 421–439. https://doi.org/10.1109/TEVC.2005.859463
  Düzey [K]. Beklenen hiperhacim iyileşmesi (EHVI). Kod onu iki amaç için Sobol QMC ile tahmin eder
  (`acquisition.expected_hypervolume_improvement`); doğruluk kaynakla değil, kesin iyileşmeyle karşılaştıran
  testle (H4) ölçüldü.

- **[Forrester2008]** Forrester, A. I. J.; Sóbester, A.; Keane, A. J. (2008). *Engineering Design via Surrogate
  Modelling: A Practical Guide*. Wiley. https://doi.org/10.1002/9780470770801
  Düzey [K]. Genelleştirilmiş en küçük kareler β ile Kriging (`surrogate`). Testlerdeki "Forrester" fonksiyonu
  ve alt sadakat sürümünün sabitleri kitaptan değil SFU kütüphanesinden okundu (aşağıda [SFU]).

- **[Ginsbourger2010]** Ginsbourger, D.; Le Riche, R.; Carraro, L. (2010). Kriging Is Well-Suited to Parallelize
  Optimization. *Computational Intelligence in Expensive Optimization Problems* (Adaptation Learning and
  Optimization), Springer, s. 131–162. https://doi.org/10.1007/978-3-642-10701-6_6
  Künye [K]; içerik [Ö], ön baskı HAL hal-00260579 (2008) üzerinden: eşitlik 23, Kriging inananı (her model,
  partide seçilmiş noktalarda kendi ortalamasıyla koşullanır). Kod `exploration._Surrogates.believe`.

- **[GramacyLee2011]** Gramacy, R. B.; Lee, H. K. H. Optimization Under Unknown Constraints. arXiv:1004.4027
  (ilk sürüm 2010-04-22, son 2010-07-05). https://arxiv.org/abs/1004.4027
  Künye [K] (arXiv kaydı). Anahtardaki 2011 yılı, eserin bildiri kitabı sürümüne (Bayesian Statistics 9) göre
  verildi; o sürümün künyesi bu çalışmada doğrulanmadı [H]. İçerik okunmadı: kod yalnız "gizli kısıt" adını
  ödünç alır; 0/1 başarı göstergesine GP oturtmak kaynağın yöntemi değil, sezgisel bir kestirimdir (docstring
  bunu söyler).

- **[Harville1977]** Harville, D. A. (1977). Maximum Likelihood Approaches to Variance Component Estimation and to
  Related Problems. *Journal of the American Statistical Association* 72(358), 320–338.
  https://doi.org/10.1080/01621459.1977.10480998
  Düzey [K]. Kısıtlı (REML) olabilirlik, σ² ve β dışarı profillenmiş. Koddaki ifade kaynakla karşılaştırılmadı;
  autograd türevi merkezi farklarla (S3) ve y → a·y + b sonrası yeniden kurmanın aynı REML değerine göreli 1e-9
  içinde ulaşması (H9b'nin POST HOC ek kontrolü) sınandı.

- **[Jones1998]** Jones, D. R.; Schonlau, M.; Welch, W. J. (1998). Efficient Global Optimization of Expensive
  Black-Box Functions. *Journal of Global Optimization* 13(4), 455–492. https://doi.org/10.1023/A:1008306431147
  Düzey [K]. Beklenen iyileşme EI = sd·(z Φ(z) + φ(z)). Kapalı biçim 50 basamaklı mpmath referansıyla
  karşılaştırıldı (H5, H5b).

- **[KennedyOHagan2000]** Kennedy, M. C.; O'Hagan, A. (2000). Predicting the output from a complex computer code
  when fast approximations are available. *Biometrika* 87(1), 1–13. https://doi.org/10.1093/biomet/87.1.1
  Düzey [K]. Crossref kaydında yalnız "Kennedy, M." yazar olarak geçiyor; ikinci yazar kayıtta eksik, künyedeki
  O'Hagan yaygın atıftan alındı [H]. Öz-bağlanımlı model f_hi = ρ f_lo + δ (`surrogate.CoKriging`).

- **[LeGratiet2013]** Le Gratiet, L. Recursive co-kriging model for Design of Computer experiments with multiple
  levels of fidelity. arXiv:1210.0686v3 (ilk sürüm 2012-10-02, v3 2013-01-10). https://arxiv.org/abs/1210.0686v3
  Düzey [Ö]: eşitlik 1–3 (AR(1) modeli), eşitlik 9–12 (özyinelemeli ortalama ve varyans); iç içe tasarımın model
  için gerekli olmadığı ama kestirimi kolaylaştırdığı cümlesi. [LeGratietGarnier2014]'ün ön baskısıdır.

- **[LeGratietGarnier2014]** Le Gratiet, L.; Garnier, J. (2014). Recursive co-kriging model for design of computer
  experiments with multiple levels of fidelity. *International Journal for Uncertainty Quantification* 4(5),
  365–386. https://doi.org/10.1615/Int.J.UncertaintyQuantification.2014006914
  Düzey [K]. Dergi sürümü; eşitlik numaraları ön baskıdan ([LeGratiet2013]) verildi, dergi sürümünde farklı
  olabilir.

- **[Loeppky2009]** Loeppky, J. L.; Sacks, J.; Welch, W. J. (2009). Choosing the Sample Size of a Computer Experiment:
  A Practical Guide. *Technometrics* 51(4), 366–376. https://doi.org/10.1198/TECH.2009.08040
  Künye [K]; "n = 10·d" kuralı [H] (yaygın aktarım; makale okunmadı). Kod `exploration._initial_size`
  başlangıç tasarımını min(max(10·d, d + 3), max(d + 3, ⌊3·bütçe/5⌋)) alır.

- **[MorrisMitchell1995]** Morris, M. D.; Mitchell, T. J. (1995). Exploratory designs for computational experiments.
  *Journal of Statistical Planning and Inference* 43(3), 381–402. https://doi.org/10.1016/0378-3758(94)00035-T
  Düzey [K]. Maksimin ölçütü; kod onu rastgele Latin hiperküpleri arasından seçmede kullanır, makalenin tavlama
  eniyilemesini uygulamaz (`design_space.DesignSpace.maximin_lhs`).

- **[Pukelsheim1994]** Pukelsheim, F. (1994). The Three Sigma Rule. *The American Statistician* 48(2), 88–91.
  https://doi.org/10.1080/00031305.1994.10476030
  Künye [K]; "tek tepeli her dağılımda 3σ dışı olasılık ≤ 4/81" cümlesi [H]: makale okunmadı, Crossref kaydında
  özet yok. Kod `history_matching.DEFAULT_CUTOFF = 3`.

- **[RasmussenWilliams2006]** Rasmussen, C. E.; Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*.
  MIT Press. http://gaussianprocess.org/gpml/ (yazarların açık PDF'i; DOI yok)
  Düzey [Ö], bölüm 4 ve 5: eşitlik 4.17 (Matérn ν = 5/2), §4.2.1 (Stein'ın kare üstel çekirdeği fiziksel süreçler
  için gerçekçi bulmadığı aktarımı), eşitlik 5.12 (sıfır ortalamalı GP için LOO ortalaması ve varyansı).

- **[Roustant2012]** Roustant, O.; Ginsbourger, D.; Deville, Y. (2012). DiceKriging, DiceOptim: Two R Packages for the
  Analysis of Computer Experiments by Kriging-Based Metamodeling and Optimization. *Journal of Statistical Software*
  51(1). https://doi.org/10.18637/jss.v051.i01
  Düzey [K]. Universal Kriging ve tahmin varyansındaki eğilim terimi için modern bir uygulama örneği olarak anılır.

- **[Saltelli2010]** Saltelli, A.; Annoni, P.; Azzini, I.; Campolongo, F.; Ratto, M.; Tarantola, S. (2010). Variance
  based sensitivity analysis of model output. Design and estimator for the total sensitivity index. *Computer Physics
  Communications* 181(2), 259–270. https://doi.org/10.1016/j.cpc.2009.09.018
  Düzey [K]. Sobol indisleri; kod mevcut `toporlogy.optimization.uq.sobol_indices`'i yeniden kullanır.

- **[Schonlau1998]** Schonlau, M.; Welch, W. J.; Jones, D. R. (1998). Global versus local search in constrained
  optimization of computer models. *New Developments and Applications in Experimental Design*, IMS Lecture Notes –
  Monograph Series, s. 11–25. https://doi.org/10.1214/lnms/1215456182
  Düzey [K]. Kısıtlı EI = EI × P(uygun). Kod log uzayında toplar
  (`acquisition.log_constrained_expected_improvement`).

- **[Stein1999]** Stein, M. L. (1999). *Interpolation of Spatial Data: Some Theory for Kriging*. Springer Series in
  Statistics. https://doi.org/10.1007/978-1-4612-1494-6
  Künye [K]; koddaki cümle (kare üstel çekirdeğin sonsuz düzgünlüğünün fiziksel süreçler için gerçekçi olmadığı)
  kitaptan değil [RasmussenWilliams2006] §4.2.1'deki aktarımdan alındı ve docstring bunu söyler.

- **[Vernon2010]** Vernon, I.; Goldstein, M.; Bower, R. G. (2010). Galaxy formation: a Bayesian uncertainty analysis.
  *Bayesian Analysis* 5(4), 619–669. https://doi.org/10.1214/10-BA524
  Düzey [K]. Dalgalar hâlinde history matching ve NROY bölgesi. Kod tek çıktılı olasılık dışılık kullanır; çok
  değişkenli olasılık dışılığı uygulamaz.

- **[ZitzlerThiele1999]** Zitzler, E.; Thiele, L. (1999). Multiobjective evolutionary algorithms: a comparative case
  study and the strength Pareto approach. *IEEE Transactions on Evolutionary Computation* 3(4), 257–271.
  https://doi.org/10.1109/4235.797969
  Düzey [K]. Hiperhacim göstergesi. Kodun iki boyutlu hiperhacmi kaba kuvvet ızgara toplamıyla karşılaştırıldı
  (H3).

## Testlerin dayandığı kaynaklar

- **[SFU]** Surjanovic, S.; Bingham, D. Virtual Library of Simulation Experiments: Test Functions and Datasets. Simon
  Fraser University. https://www.sfu.ca/~ssurjano/
  Düzey [Ö]: Branin, Borehole, Forrester (2008) ve alt sadakat sürümü sayfaları (R kodu). Alt sadakat fonksiyonu
  A·f + B(x − 0,5) − C, varsayılan A = 0,5, B = 10, C = −5; testlerde H8a/H8b bu sabitleri kullanır.

## Ölçüm betiklerinin dayandığı kaynaklar

- **[McCabe1976]** McCabe, T. J. (1976). A Complexity Measure. *IEEE Transactions on Software Engineering* SE-2(4),
  308–320. https://doi.org/10.1109/TSE.1976.233837
  Düzey [K] (künye; `kesif_kaynaklar.json`, 2026-12-02 15:43) ve [H] (eşik). Döngüsel karmaşıklık
  (cyclomatic complexity). [`kesif_moduler.py`](kesif_moduler.py) her fonksiyonun değerini ruff'ın C901 kuralıyla
  ölçer ve 10'u eşik alır. Bu eşiğin makalede önerildiği genel olarak bilinir, ama makalenin metni bu oturumda
  okunmadı; ruff'ın C901'i `mccabe` paketinden türettiği de ruff belgelerinden bilinir, burada kontrol edilmedi.

## Ön kayıtta listelenip modüllerde atıf almayan

- Morris, M. D.; Mitchell, T. J.; Ylvisaker, D. (1993). Bayesian Design and Analysis of Computer Experiments: Use of
  Derivatives in Surface Prediction. *Technometrics* 35(3), 243–255. https://doi.org/10.1080/00401706.1993.10485320
  Kayıt [K] olarak denetlendi (`kesif_kaynaklar.json`, anahtar `Morris1993`); dilimin hiçbir docstring'inde
  atıf yok.
