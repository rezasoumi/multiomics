# Shared Representation Training Results — Filtered KIRC

**Disease key:** `kirc_filt`  
**Data:** `data/KIRC/data_filtered/` — gene/meth **top-1000**, miRNA **top-503** by variance (BRCA-matched widths). Labels: `data/KIRC/label.csv` (same as raw).  
**Confirmed load shapes in all logs:** `(289, 1000)`, `(289, 1000)`, `(289, 503)`.  
**Rebuild:** `python -u code/prepare_kirc_filtered.py` (needs raw `data/KIRC/data/`).  
**Raw KIRC stress-test:** [`README_kirc.md`](./README_kirc.md). **BRCA:** [`README.md`](./README.md).

| View | Raw KIRC | Filtered (`kirc_filt`) | BRCA |
| ---- | -------: | ---------------------: | ---: |
| mRNA | ~58315 | **1000** | 1000 |
| methylation | ~22928 | **1000** | 1000 |
| miRNA | ~1879 | **503** | 503 |
| samples / classes | 289 / 2 | 289 / 2 | 875 / 5 |

**Training protocol:** seed-21 sweeps for config selection; optimizer Methods 1–3 / M2+OMI `lr=2e-4`, `wd=7e-4`; OMIDIENT `lr=3e-4`, `wd=5e-4`, `K=4`; split `random_state=1`.

**Multi-seed reporting:** Top-10 / Top-5 leaderboards, compact comparison, summary, and winner detail all report **mean ± sample std** over training seeds `{21…50}` (n=30). Rank order follows the original seed-21 eval_loss ranking. Source: `results/multiseed_30_kirc_filt/summary.json`.

**Ranking:** same as BRCA (label-free core validation loss). Method 1 / VICReg → `L_std + L_shared + L_priv + L_ctr` (`L_vic` excluded for VICReg). Method 2 / M2+OMI → `L_recon + L_ctr`. Method 3 → `L_spec + L_res + L_ctr`. OMIDIENT → `L_ctr + L_recon + KL`.

> **Read [`README_kirc_filt_diagnostics.md`](./README_kirc_filt_diagnostics.md) first.** It shows that the labels are tumor (265) vs normal (24), that every metric below is computed on the **58-row test split (8 normals)**, and that several NMI / Ridge numbers in this file are artefacts of that setup.

**Note on Ridge R²:** same probe as BRCA (Ridge α=1). **Correction:** the Y-PCA trigger is 512, so for filtered KIRC the mRNA and methylation targets (1000-d) *are* PCA-compressed to 50 components and the miRNA target (503-d) is not (confirmed in the diagnostics run). Absolute \(R^2\) is very negative because the probe sees only **58 rows split 43 train / 15 test** with 64 predictors, not because of target width — see the diagnostics README. Prefer **Δ = R²(S)−R²(P)**, and prefer the all-sample numbers over the test-split numbers.

**Do not confuse** with `results/kirc_ridge_reeval.json` / `models_kirc_*` (those are **raw** KIRC). Filtered artifacts are under `models_kirc_filt_*`.

```text
results/models_kirc_filt_ae/
results/models_kirc_filt_method1/
results/models_kirc_filt_method1_vicreg/
results/models_kirc_filt_method2/
results/models_kirc_filt_method2_omidient/
results/models_kirc_filt_method3/
results/models_kirc_filt_ProdGammaDirVae/
docs/figures_kirc_filt/
```

---

## Compact comparison (loss winners)

`gap S−PS` = mean(S) NMI − concat(P,S) NMI. All rows = mean ± std over 30 training seeds (`{21…50}`) for the seed-21 eval_loss winners.

| Config | mean(S) NMI | concat(P) NMI | concat(P,S) NMI | gap S−PS | Δ X R² | X←S own | X←P own | X←[P;S] own | CKA |
| ------ | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS (AE) `0.0002_0.0007` | 0.5239 ± 0.0382 | 0.5224 ± 0.0947 | 0.5397 ± 0.0000 | −0.0158 ± 0.0382 | 0.4699 ± 0.8545 | −3.3436 ± 0.6883 | −3.0595 ± 0.3822 | −4.1639 ± 0.4612 | 0.6475 ± 0.0358 |
| M1 + `b_m` (a0.7 b0.5 g1.5 p1.0) | 0.5210 ± 0.1489 | 0.1635 ± 0.2353 | 0.2153 ± 0.2552 | 0.3056 ± 0.2580 | 1.1454 ± 1.0040 | −2.5058 ± 0.7292 | −2.6483 ± 0.5859 | −3.9786 ± 0.5535 | 0.5113 ± 0.1438 |
| VICReg + `b_m` (a0.5 b0.5 v0.1 p1.0) | 0.5432 ± 0.0132 | 0.0211 ± 0.0000 | 0.0753 ± 0.1580 | 0.4679 ± 0.1598 | 0.6749 ± 0.8980 | −3.3222 ± 0.7350 | −2.4113 ± 0.4777 | −4.2366 ± 0.6513 | 0.7579 ± 0.0316 |
| M2 (AE) (r0.3 c2.0 v0.1) | 0.5203 ± 0.0594 | 0.5296 ± 0.0215 | 0.5296 ± 0.0215 | −0.0093 ± 0.0580 | −0.8254 ± 0.9295 | −3.4429 ± 0.7160 | −1.5544 ± 0.1707 | −3.6977 ± 0.6448 | 0.7116 ± 0.0513 |
| M3 spectral (s2 r1 c0) | 0.3948 ± 0.1573 | 0.1943 ± 0.2055 | 0.2055 ± 0.2166 | 0.1893 ± 0.2623 | **2.3700 ± 1.2826** | −1.4703 ± 0.1497 | −2.5967 ± 0.6202 | −3.0720 ± 0.4998 | 0.4541 ± 0.0531 |
| M2 + OMIDIENT P (r0.3 c0.5 v0.1 k4) | 0.5418 ± 0.0722 | 0.0060 ± 0.0073 | 0.5418 ± 0.0722 | 0.0000 ± 0.0000 | 3.0652 ± 0.4217 | −2.5274 ± 0.1928 | −6.0358 ± 0.0325 | −7.4932 ± 0.4102 | 0.6106 ± 0.0508 |
| OMIDIENT (no ortho) (c1 r1.5 k2) | 0.4287 ± 0.1407 | 0.0066 ± 0.0049 | 0.4294 ± 0.1395 | −0.0007 ± 0.0026 | 6.5705 ± 0.3542 | −0.3982 ± 0.2410 | −6.0276 ± 0.0197 | −8.8456 ± 0.5940 | 0.6730 ± 0.0549 |
| OMIDIENT (+ortho) (c1 r1.5 k2 o0.5) | 0.4280 ± 0.1383 | 0.0072 ± 0.0047 | 0.4335 ± 0.1385 | −0.0055 ± 0.0328 | **6.5365 ± 0.4081** | −0.4117 ± 0.2590 | −6.0275 ± 0.0202 | −8.8034 ± 0.5267 | 0.6734 ± 0.0543 |

---

## Summary (best by eval_loss)

Mean ± std over seeds `{21…50}` (n=30). Top-10 / Top-5 tables use the same n=30 aggregates (order = seed-21 eval_loss ranking).

| Method | Best config | concat NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ------ | ----------- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS (AE) | `0.0002_0.0007` | 0.5397 ± 0.0000 | 0.5239 ± 0.0382 | 0.6224 ± 0.0000 | 0.9138 ± 0.0000 | 1.00 ± 0.00 | — |
| Method 1 (+`b_m`) | `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0` | 0.2153 ± 0.2552 | 0.5210 ± 0.1489 | 0.1907 ± 0.3388 | 0.7282 ± 0.1449 | 0.97 ± 0.03 | 1.3831 ± 0.0137 |
| Method 1 VICReg (+`b_m`) | `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0` | 0.0753 ± 0.1580 | 0.5432 ± 0.0132 | 0.0065 ± 0.2089 | 0.6494 ± 0.0897 | 0.95 ± 0.03 | 1.3645 ± 0.0080 |
| Method 2 | `0.0002_0.0007_r0.3_c2.0_v0.1` | 0.5296 ± 0.0215 | 0.5203 ± 0.0594 | 0.6093 ± 0.0282 | 0.9098 ± 0.0087 | 1.00 ± 0.01 | 0.6302 ± 0.0132 |
| Method 3 (spectral) | `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.2055 ± 0.2166 | 0.3948 ± 0.1573 | 0.1841 ± 0.3037 | 0.7149 ± 0.1364 | 0.96 ± 0.04 | 0.3372 ± 0.0013 |
| Method 2 + OMIDIENT P | `0.0002_0.0007_r0.3_c0.5_v0.1_k4` | 0.5418 ± 0.0722 | 0.5418 ± 0.0722 | 0.6203 ± 0.0772 | 0.9121 ± 0.0204 | 1.00 ± 0.00 | 0.6352 ± 0.0091 |
| OMIDIENT (no ortho) | `0.0003_0.0005_4_c1_r1.5_k2` | 0.4294 ± 0.1395 | 0.4287 ± 0.1407 | 0.4522 ± 0.2181 | 0.8391 ± 0.1019 | 0.99 ± 0.02 | 1.2015 ± 0.0095 |
| OMIDIENT (+ortho) | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5` | 0.4335 ± 0.1385 | 0.4280 ± 0.1383 | 0.4587 ± 0.2093 | 0.8437 ± 0.0954 | 0.99 ± 0.02 | 1.2020 ± 0.0093 |

---

## Baseline: MOCSS (AE)

Package: `code/ae/`. Results: `results/models_kirc_filt_ae/0.0002_0.0007/`. Winner detail below = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.5397 ± 0.0000 | 0.6224 ± 0.0000 | 0.8887 ± 0.0000 | 0.9138 ± 0.0000 | 1.00 ± 0.00 |
| concat(P) | 0.5224 ± 0.0947 | 0.5997 ± 0.1247 | — | 0.9040 ± 0.0535 | 1.00 ± 0.00 |
| mean(S) | 0.5239 ± 0.0382 | 0.6010 ± 0.0509 | — | 0.9069 ± 0.0161 | 1.00 ± 0.00 |

Probes: subtype←S_other = 0.9993 ± 0.0041 | X←S R² = −6.1697 ± 0.7143 | X←P R² = −6.6396 ± 0.4609 | Δ(S−P) = 0.4699 ± 0.8545  
Own-view: X←S = −3.3436 ± 0.6883 | X←P = −3.0595 ± 0.3822 | X←[P;S] = −4.1639 ± 0.4612  
Alignment: cosine = −0.0048 ± 0.0591 | CCA = 1.0000 ± 0.0000 | CKA = 0.6475 ± 0.0358

---

## Method 1 (+ `b_m`)

Package: `code/method1_predictability/`. Results: `results/models_kirc_filt_method1/`. Rank: `eval_loss = L_std + L_shared + L_priv + L_ctr`.

### Top 10 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0` | 0.2153 ± 0.2552 | 0.5210 ± 0.1489 | 0.1907 ± 0.3388 | 0.7282 ± 0.1449 | 0.97 ± 0.03 | 1.3831 ± 0.0137 |
| 2 | `0.0002_0.0007_a1.5_b0.5_g1.5_p1.0_l1.0` | 0.2055 ± 0.2702 | 0.5375 ± 0.1218 | 0.1787 ± 0.3479 | 0.7213 ± 0.1452 | 0.98 ± 0.03 | 1.3782 ± 0.0121 |
| 3 | `0.0002_0.0007_a1.0_b0.5_g1.5_p1.0_l1.0` | 0.2022 ± 0.2492 | 0.5065 ± 0.1425 | 0.1748 ± 0.3280 | 0.7207 ± 0.1405 | 0.97 ± 0.03 | 1.3788 ± 0.0116 |
| 4 | `0.0002_0.0007_a1.0_b0.5_g0.7_p1.0_l1.0` | 0.1767 ± 0.2417 | 0.5174 ± 0.1252 | 0.1443 ± 0.3183 | 0.7086 ± 0.1366 | 0.98 ± 0.03 | 1.3699 ± 0.0096 |
| 5 | `0.0002_0.0007_a0.3_b0.7_g0.7_p1.0_l1.0` | 0.1499 ± 0.2752 | 0.5230 ± 0.1134 | 0.0982 ± 0.3309 | 0.6845 ± 0.1308 | 0.99 ± 0.03 | 1.3780 ± 0.0103 |
| 6 | `0.0002_0.0007_a0.7_b0.7_g1.0_p1.0_l1.0` | 0.1360 ± 0.2113 | 0.5337 ± 0.1535 | 0.0731 ± 0.2851 | 0.6776 ± 0.1218 | 0.98 ± 0.03 | 1.3827 ± 0.0115 |
| 7 | `0.0002_0.0007_a1.0_b0.7_g1.5_p1.0_l1.0` | 0.2219 ± 0.2607 | 0.5307 ± 0.1522 | 0.1852 ± 0.3453 | 0.7224 ± 0.1449 | 0.98 ± 0.03 | 1.3924 ± 0.0138 |
| 8 | `0.0002_0.0007_a0.3_b0.5_g0.7_p1.0_l1.0` | 0.0875 ± 0.1926 | 0.4923 ± 0.0953 | 0.0148 ± 0.2425 | 0.6511 ± 0.0975 | 0.97 ± 0.03 | 1.3709 ± 0.0121 |
| 9 | `0.0002_0.0007_a1.0_b0.7_g0.7_p1.0_l1.0` | 0.1138 ± 0.2371 | 0.5286 ± 0.0800 | 0.0447 ± 0.2860 | 0.6626 ± 0.1130 | 0.98 ± 0.03 | 1.3789 ± 0.0114 |
| 10 | `0.0002_0.0007_a1.5_b0.5_g0.7_p1.0_l1.0` | 0.2145 ± 0.2968 | 0.5316 ± 0.0864 | 0.1752 ± 0.3661 | 0.7161 ± 0.1471 | 0.98 ± 0.03 | 1.3703 ± 0.0088 |

**Best (eval_loss):** `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.2153 ± 0.2552 | 0.1907 ± 0.3388 | 0.7383 ± 0.1179 | 0.7282 ± 0.1449 | 0.97 ± 0.03 |
| concat(P) | 0.1635 ± 0.2353 | 0.1224 ± 0.3117 | — | 0.6989 ± 0.1332 | 0.96 ± 0.03 |
| mean(S) | 0.5210 ± 0.1489 | 0.5911 ± 0.1844 | — | 0.8948 ± 0.0794 | 0.99 ± 0.02 |

Probes: subtype←S_other = 0.9800 ± 0.0188 | X←S R² = −5.3659 ± 0.7757 | X←P R² = −6.5113 ± 0.6237 | Δ(S−P) = 1.1454 ± 1.0040  
Own-view: X←S = −2.5058 ± 0.7292 | X←P = −2.6483 ± 0.5859 | X←[P;S] = −3.9786 ± 0.5535  
Alignment: cosine = −0.0058 ± 0.0819 | CCA = 1.0000 ± 0.0000 | CKA = 0.5113 ± 0.1438

> Multi-seed: `mean(S)` stays strong while concat NMI is noisy (often diluted). Rank 4 was the seed-21 cell that kept concat NMI = 0.5397; under n=30 its concat is still higher than rank 1 on average.

---

## Method 1 VICReg (+ `b_m`)

Package: `code/method1_vicreg_ablation/`. Results: `results/models_kirc_filt_method1_vicreg/`. Rank: `eval_loss = L_std + L_shared + L_priv + L_ctr` (`L_vic` excluded).

### Top 10 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0` | 0.0753 ± 0.1580 | 0.5432 ± 0.0132 | 0.0065 ± 0.2089 | 0.6494 ± 0.0897 | 0.95 ± 0.03 | 1.3645 ± 0.0080 |
| 2 | `0.0002_0.0007_a0.3_b0.5_v0.1_p1.0_l1.0` | 0.0729 ± 0.1583 | 0.5404 ± 0.0205 | 0.0077 ± 0.2084 | 0.6500 ± 0.0894 | 0.95 ± 0.03 | 1.3636 ± 0.0078 |
| 3 | `0.0002_0.0007_a1.5_b0.5_v0.1_p1.0_l1.0` | 0.1248 ± 0.2110 | 0.5540 ± 0.0603 | 0.0760 ± 0.2779 | 0.6793 ± 0.1192 | 0.96 ± 0.03 | 1.3658 ± 0.0103 |
| 4 | `0.0002_0.0007_a0.7_b0.5_v0.1_p1.0_l1.0` | 0.0481 ± 0.1483 | 0.5432 ± 0.0132 | −0.0282 ± 0.1770 | 0.6328 ± 0.0661 | 0.95 ± 0.03 | 1.3641 ± 0.0085 |
| 5 | `0.0002_0.0007_a0.7_b0.5_v0.1_p0.5_l1.0` | 0.2022 ± 0.2512 | 0.5530 ± 0.0546 | 0.1687 ± 0.3357 | 0.7184 ± 0.1431 | 0.97 ± 0.03 | 1.3871 ± 0.0142 |
| 6 | `0.0002_0.0007_a1.5_b0.5_v0.5_p1.0_l1.0` | 0.2721 ± 0.2740 | 0.5364 ± 0.0277 | 0.2687 ± 0.3591 | 0.7603 ± 0.1520 | 0.96 ± 0.03 | 1.3739 ± 0.0100 |
| 7 | `0.0002_0.0007_a1.5_b0.7_v0.1_p1.0_l1.0` | 0.1306 ± 0.2175 | 0.5506 ± 0.0595 | 0.0789 ± 0.2873 | 0.6799 ± 0.1220 | 0.96 ± 0.03 | 1.3772 ± 0.0111 |
| 8 | `0.0002_0.0007_a1.5_b0.5_v0.1_p0.5_l1.0` | 0.1635 ± 0.2353 | 0.5404 ± 0.0205 | 0.1224 ± 0.3117 | 0.6989 ± 0.1332 | 0.97 ± 0.03 | 1.3879 ± 0.0154 |
| 9 | `0.0002_0.0007_a1.0_b0.5_v0.1_p1.0_l1.0` | 0.0926 ± 0.1788 | 0.5404 ± 0.0205 | 0.0292 ± 0.2368 | 0.6592 ± 0.1016 | 0.95 ± 0.03 | 1.3649 ± 0.0081 |
| 10 | `0.0002_0.0007_a0.5_b0.7_v0.1_p1.0_l1.0` | 0.0950 ± 0.1783 | 0.5404 ± 0.0205 | 0.0280 ± 0.2373 | 0.6586 ± 0.1019 | 0.96 ± 0.03 | 1.3772 ± 0.0103 |

**Best (eval_loss):** `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.0753 ± 0.1580 | 0.0065 ± 0.2089 | 0.6741 ± 0.0728 | 0.6494 ± 0.0897 | 0.95 ± 0.03 |
| concat(P) | 0.0211 ± 0.0000 | −0.0606 ± 0.0000 | — | 0.6207 ± 0.0000 | 0.95 ± 0.03 |
| mean(S) | 0.5432 ± 0.0132 | 0.6266 ± 0.0158 | — | 0.9149 ± 0.0044 | 1.00 ± 0.00 |

Probes: subtype←S_other = 1.0000 ± 0.0000 | X←S R² = −5.8738 ± 0.6977 | X←P R² = −6.5487 ± 0.5792 | Δ(S−P) = 0.6749 ± 0.8980  
Own-view: X←S = −3.3222 ± 0.7350 | X←P = −2.4113 ± 0.4777 | X←[P;S] = −4.2366 ± 0.6513  
Alignment: cosine = 0.0095 ± 0.0583 | CCA = 1.0000 ± 0.0000 | CKA = 0.7579 ± 0.0316

> Multi-seed: same dilution tendency as Method 1 (concat low/noisy; `mean(S)` high). Seed-21 ranks 5 and 7 recovered concat NMI = 0.5397; n=30 ranks show higher mean concat for those configs than for rank 1.

---

## Method 2 (AE private)

Package: `code/method2_joint_vicreg/`. Results: `results/models_kirc_filt_method2/`. Rank: `eval_loss = L_recon + L_ctr`.

### Top 10 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_r0.3_c2.0_v0.1` | 0.5296 ± 0.0215 | 0.5203 ± 0.0594 | 0.6093 ± 0.0282 | 0.9098 ± 0.0087 | 1.00 ± 0.01 | 0.6302 ± 0.0132 |
| 2 | `0.0002_0.0007_r0.5_c2.0_v0.1` | 0.5046 ± 0.1226 | 0.5255 ± 0.0457 | 0.5718 ± 0.1777 | 0.8925 ± 0.0764 | 1.00 ± 0.00 | 0.6273 ± 0.0081 |
| 3 | `0.0002_0.0007_r0.3_c1.5_v0.1` | 0.5296 ± 0.0215 | 0.5242 ± 0.0470 | 0.6093 ± 0.0282 | 0.9098 ± 0.0087 | 1.00 ± 0.01 | 0.6292 ± 0.0115 |
| 4 | `0.0002_0.0007_r0.5_c1.5_v0.1` | 0.5180 ± 0.0948 | 0.5223 ± 0.0537 | 0.5940 ± 0.1248 | 0.9023 ± 0.0534 | 1.00 ± 0.00 | 0.6273 ± 0.0091 |
| 5 | `0.0002_0.0007_r0.7_c2.0_v0.1` | 0.4566 ± 0.1858 | 0.5247 ± 0.0574 | 0.5042 ± 0.2641 | 0.8632 ± 0.1136 | 1.00 ± 0.00 | 0.6288 ± 0.0084 |
| 6 | `0.0002_0.0007_r0.7_c1.5_v0.1` | 0.4715 ± 0.1731 | 0.5275 ± 0.0560 | 0.5282 ± 0.2390 | 0.8736 ± 0.1027 | 1.00 ± 0.01 | 0.6265 ± 0.0079 |
| 7 | `0.0002_0.0007_r0.5_c1.0_v0.1` | 0.5355 ± 0.0168 | 0.5292 ± 0.0775 | 0.6169 ± 0.0222 | 0.9121 ± 0.0069 | 1.00 ± 0.01 | 0.6257 ± 0.0079 |
| 8 | `0.0002_0.0007_r0.7_c1.0_v0.1` | 0.4691 ± 0.1789 | 0.5316 ± 0.0716 | 0.5295 ± 0.2356 | 0.8741 ± 0.1012 | 1.00 ± 0.00 | 0.6255 ± 0.0074 |
| 9 | `0.0002_0.0007_r1.0_c2.0_v0.1` | 0.4557 ± 0.1915 | 0.5373 ± 0.0792 | 0.5073 ± 0.2618 | 0.8644 ± 0.1124 | 1.00 ± 0.00 | 0.6265 ± 0.0072 |
| 10 | `0.0002_0.0007_r1.0_c1.5_v0.1` | 0.4542 ± 0.1910 | 0.5334 ± 0.0724 | 0.5054 ± 0.2612 | 0.8638 ± 0.1122 | 1.00 ± 0.01 | 0.6264 ± 0.0079 |

**Best (eval_loss):** `0.0002_0.0007_r0.3_c2.0_v0.1`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.5296 ± 0.0215 | 0.6093 ± 0.0282 | 0.8838 ± 0.0105 | 0.9098 ± 0.0087 | 1.00 ± 0.01 |
| concat(P) | 0.5296 ± 0.0215 | 0.6093 ± 0.0282 | — | 0.9098 ± 0.0087 | 1.00 ± 0.01 |
| mean(S) | 0.5203 ± 0.0594 | 0.6037 ± 0.0578 | — | 0.9080 ± 0.0171 | 0.99 ± 0.03 |

Probes: subtype←S_other = 0.9985 ± 0.0056 | X←S R² = −5.6245 ± 0.7564 | X←P R² = −4.7991 ± 0.4387 | Δ(S−P) = −0.8254 ± 0.9295  
Own-view: X←S = −3.4429 ± 0.7160 | X←P = −1.5544 ± 0.1707 | X←[P;S] = −3.6977 ± 0.6448  
Alignment: cosine = −0.0049 ± 0.0519 | CCA = 1.0000 ± 0.0000 | CKA = 0.7116 ± 0.0513

---

## Method 3 (spectral / graph shared)

Package: `code/method3_spectral_graph/`. Results: `results/models_kirc_filt_method3/`. Rank: `eval_loss = L_spec + L_res + L_ctr`.  
Spectral ceiling: `nmi_spectral_U = 0.0104`.

### Top 10 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.2055 ± 0.2166 | 0.3948 ± 0.1573 | 0.1841 ± 0.3037 | 0.7149 ± 0.1364 | 0.96 ± 0.04 | 0.3372 ± 0.0013 |
| 2 | `0.0002_0.0007_s1.5_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.1589 ± 0.1830 | 0.3622 ± 0.1537 | 0.1134 ± 0.2536 | 0.6764 ± 0.1225 | 0.96 ± 0.04 | 0.3374 ± 0.0013 |
| 3 | `0.0002_0.0007_s1.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.1866 ± 0.1871 | 0.3634 ± 0.1552 | 0.1513 ± 0.2655 | 0.6902 ± 0.1297 | 0.96 ± 0.04 | 0.3382 ± 0.0015 |
| 4 | `0.0002_0.0007_s2.0_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0997 ± 0.1147 | 0.3901 ± 0.1656 | 0.0491 ± 0.1650 | 0.6374 ± 0.0884 | 0.96 ± 0.04 | 0.3401 ± 0.0017 |
| 5 | `0.0002_0.0007_s1.5_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0876 ± 0.0912 | 0.3685 ± 0.1544 | 0.0278 ± 0.1270 | 0.6299 ± 0.0692 | 0.96 ± 0.04 | 0.3405 ± 0.0018 |
| 6 | `0.0002_0.0007_s1.0_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.1013 ± 0.1172 | 0.3836 ± 0.1407 | 0.0411 ± 0.1637 | 0.6276 ± 0.0906 | 0.96 ± 0.04 | 0.3412 ± 0.0019 |
| 7 | `0.0002_0.0007_s0.5_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.1451 ± 0.1454 | 0.3412 ± 0.1477 | 0.1054 ± 0.2068 | 0.6655 ± 0.1125 | 0.96 ± 0.04 | 0.3395 ± 0.0014 |
| 8 | `0.0002_0.0007_s1.0_r0.3_c0.0_v0.1_vw0.5_lk0.5` | 0.0787 ± 0.0994 | 0.3499 ± 0.1550 | 0.0153 ± 0.1286 | 0.6063 ± 0.0752 | 0.96 ± 0.06 | 0.3441 ± 0.0021 |
| 9 | `0.0002_0.0007_s2.0_r0.3_c0.0_v0.1_vw0.5_lk0.5` | 0.0924 ± 0.0993 | 0.4041 ± 0.1829 | 0.0280 ± 0.1276 | 0.6190 ± 0.0746 | 0.97 ± 0.05 | 0.3429 ± 0.0022 |
| 10 | `0.0002_0.0007_s0.5_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.1012 ± 0.1205 | 0.3475 ± 0.1448 | 0.0441 ± 0.1657 | 0.6167 ± 0.0942 | 0.97 ± 0.05 | 0.3425 ± 0.0019 |

**Best (eval_loss):** `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.2055 ± 0.2166 | 0.1841 ± 0.3037 | 0.7209 ± 0.1151 | 0.7149 ± 0.1364 | 0.96 ± 0.04 |
| concat(P) | 0.1943 ± 0.2055 | 0.1859 ± 0.2954 | — | 0.7161 ± 0.1340 | 0.94 ± 0.06 |
| mean(S) | 0.3948 ± 0.1573 | 0.4016 ± 0.2367 | — | 0.8115 ± 0.1238 | 1.00 ± 0.00 |

Probes: subtype←S_other = 0.9956 ± 0.0108 | X←S R² = −3.7931 ± 0.2189 | X←P R² = −6.1632 ± 1.2408 | Δ(S−P) = **2.3700 ± 1.2826**  
Own-view: X←S = −1.4703 ± 0.1497 | X←P = −2.5967 ± 0.6202 | X←[P;S] = −3.0720 ± 0.4998  
Alignment: cosine = −0.0345 ± 0.0346 | CCA = 1.0000 ± 0.0000 | CKA = 0.4541 ± 0.0531

> Clearest AE-private **positive Δ X R²** on filtered KIRC (multi-seed). Concat NMI is weak/noisy vs MOCSS/M2. Spectral \(U\) is nearly label-unaligned (`nmi_spectral_U ≈ 0.01`).

---

## Method 2 + OMIDIENT private

Package: `code/method2_omidient_private/`. Results: `results/models_kirc_filt_method2_omidient/`. Rank: `eval_loss = L_recon + L_ctr`.

### Top 10 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_r0.3_c0.5_v0.1_k4` | 0.5418 ± 0.0722 | 0.5418 ± 0.0722 | 0.6203 ± 0.0772 | 0.9121 ± 0.0204 | 1.00 ± 0.00 | 0.6352 ± 0.0091 |
| 2 | `0.0002_0.0007_r0.7_c1.0_v1.0_k4` | 0.4632 ± 0.0889 | 0.4632 ± 0.0889 | 0.5128 ± 0.1346 | 0.8736 ± 0.0548 | 1.00 ± 0.00 | 0.6400 ± 0.0071 |
| 3 | `0.0002_0.0007_r0.3_c1.0_v1.0_k4` | 0.4506 ± 0.1040 | 0.4506 ± 0.1040 | 0.4918 ± 0.1624 | 0.8626 ± 0.0724 | 1.00 ± 0.02 | 0.6424 ± 0.0073 |
| 4 | `0.0002_0.0007_r0.7_c2.0_v1.0_k4` | 0.4846 ± 0.0779 | 0.4846 ± 0.0779 | 0.5443 ± 0.1171 | 0.8856 ± 0.0474 | 0.99 ± 0.03 | 0.6392 ± 0.0078 |
| 5 | `0.0002_0.0007_r0.7_c0.5_v1.0_k4` | 0.4626 ± 0.0979 | 0.4621 ± 0.0990 | 0.5103 ± 0.1538 | 0.8695 ± 0.0737 | 1.00 ± 0.00 | 0.6409 ± 0.0083 |
| 6 | `0.0002_0.0007_r0.7_c1.0_v0.1_k4` | 0.5258 ± 0.0295 | 0.5245 ± 0.0316 | 0.6040 ± 0.0391 | 0.9080 ± 0.0123 | 1.00 ± 0.00 | 0.6354 ± 0.0085 |
| 7 | `0.0002_0.0007_r1.5_c1.0_v1.0_k4` | 0.4928 ± 0.0811 | 0.4928 ± 0.0811 | 0.5548 ± 0.1230 | 0.8885 ± 0.0510 | 1.00 ± 0.00 | 0.6374 ± 0.0063 |
| 8 | `0.0002_0.0007_r1.5_c2.0_v0.1_k4` | 0.5234 ± 0.0344 | 0.5234 ± 0.0344 | 0.6007 ± 0.0463 | 0.9069 ± 0.0147 | 1.00 ± 0.00 | 0.6360 ± 0.0085 |
| 9 | `0.0002_0.0007_r1.5_c2.0_v1.0_k4` | 0.5155 ± 0.0871 | 0.5155 ± 0.0871 | 0.5843 ± 0.1107 | 0.8994 ± 0.0379 | 1.00 ± 0.01 | 0.6382 ± 0.0082 |
| 10 | `0.0002_0.0007_r0.7_c0.5_v0.1_k4` | 0.5149 ± 0.0619 | 0.5149 ± 0.0619 | 0.5870 ± 0.0934 | 0.9006 ± 0.0394 | 1.00 ± 0.00 | 0.6348 ± 0.0081 |

**Best (eval_loss):** `0.0002_0.0007_r0.3_c0.5_v0.1_k4`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.5418 ± 0.0722 | 0.6203 ± 0.0772 | 0.8868 ± 0.0256 | 0.9121 ± 0.0204 | 1.00 ± 0.00 |
| concat(P) | 0.0060 ± 0.0073 | −0.0150 ± 0.0119 | — | 0.5626 ± 0.0273 | 0.93 ± 0.00 |
| mean(S) | 0.5418 ± 0.0722 | 0.6203 ± 0.0772 | — | 0.9121 ± 0.0204 | 1.00 ± 0.00 |

Probes: subtype←S_other = 1.0000 ± 0.0000 | X←S R² = −5.3514 ± 0.4048 | X←P R² = −8.4166 ± 0.0512 | Δ(S−P) = 3.0652 ± 0.4217  
Own-view: X←S = −2.5274 ± 0.1928 | X←P = −6.0358 ± 0.0325 | X←[P;S] = −7.4932 ± 0.4102  
Alignment: cosine = −0.0038 ± 0.0446 | CCA = 1.0000 ± 0.0000 | CKA = 0.6106 ± 0.0508

---

## OMIDIENT (no ortho)

Package: `code/prod_gamma_dirvae/`. Results: `results/models_kirc_filt_ProdGammaDirVae/`. Rank: `eval_loss = L_ctr + L_recon + KL`.

### Top 5 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0003_0.0005_4_c1_r1.5_k2` | 0.4294 ± 0.1395 | 0.4287 ± 0.1407 | 0.4522 ± 0.2181 | 0.8391 ± 0.1019 | 0.99 ± 0.02 | 1.2015 ± 0.0095 |
| 2 | `0.0003_0.0005_4_c1_r1.5_k1` | 0.4290 ± 0.1401 | 0.4287 ± 0.1407 | 0.4515 ± 0.2193 | 0.8385 ± 0.1029 | 0.99 ± 0.02 | 1.2015 ± 0.0095 |
| 3 | `0.0003_0.0005_4_c1_r1.5_k0.5` | 0.4361 ± 0.1390 | 0.4343 ± 0.1386 | 0.4623 ± 0.2172 | 0.8431 ± 0.1019 | 0.99 ± 0.02 | 1.2016 ± 0.0096 |
| 4 | `0.0003_0.0005_4_c0.5_r0.7_k2` | 0.4265 ± 0.1308 | 0.4258 ± 0.1321 | 0.4504 ± 0.2037 | 0.8408 ± 0.0953 | 0.99 ± 0.02 | 1.2014 ± 0.0097 |
| 5 | `0.0003_0.0005_4_c0.5_r0.7_k1` | 0.4286 ± 0.1339 | 0.4279 ± 0.1352 | 0.4527 ± 0.2068 | 0.8414 ± 0.0959 | 0.99 ± 0.02 | 1.2010 ± 0.0096 |

**Best (eval_loss):** `0.0003_0.0005_4_c1_r1.5_k2`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.4294 ± 0.1395 | 0.4522 ± 0.2181 | 0.8140 ± 0.0969 | 0.8391 ± 0.1019 | 0.99 ± 0.02 |
| concat(P) | 0.0066 ± 0.0049 | −0.0150 ± 0.0160 | — | 0.5621 ± 0.0391 | 0.93 ± 0.00 |
| mean(S) | 0.4287 ± 0.1407 | 0.4509 ± 0.2204 | — | 0.8379 ± 0.1042 | 0.99 ± 0.02 |

Probes: subtype←S_other = 0.9978 ± 0.0068 | X←S R² = −1.8302 ± 0.3393 | X←P R² = −8.4007 ± 0.0494 | Δ(S−P) = 6.5705 ± 0.3542  
Own-view: X←S = −0.3982 ± 0.2410 | X←P = −6.0276 ± 0.0197 | X←[P;S] = −8.8456 ± 0.5940  
Alignment: cosine = −0.0248 ± 0.1401 | CCA = 0.9431 ± 0.0096 | CKA = 0.6730 ± 0.0549

---

## OMIDIENT (+ortho)

Package: `code/prod_gamma_dirvae/`. Results: `results/models_kirc_filt_ProdGammaDirVae/`. Rank: `eval_loss = L_ctr + L_recon + KL` (`L_ortho` excluded from ranking).

### Top 5 by eval_loss

Mean ± std over seeds `{21…50}` (n=30). Rank order = seed-21 eval_loss.

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5` | 0.4335 ± 0.1385 | 0.4280 ± 0.1383 | 0.4587 ± 0.2093 | 0.8437 ± 0.0954 | 0.99 ± 0.02 | 1.2020 ± 0.0093 |
| 2 | `0.0003_0.0005_4_ortho_c1_r1.5_k1_o0.5` | 0.4315 ± 0.1280 | 0.4318 ± 0.1288 | 0.4586 ± 0.1986 | 0.8448 ± 0.0928 | 0.99 ± 0.02 | 1.2020 ± 0.0092 |
| 3 | `0.0003_0.0005_4_ortho_c1_r1.5_k0.5_o0.5` | 0.4197 ± 0.1301 | 0.4191 ± 0.1307 | 0.4404 ± 0.2029 | 0.8368 ± 0.0959 | 1.00 ± 0.02 | 1.2021 ± 0.0092 |
| 4 | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o1` | 0.4425 ± 0.1422 | 0.4434 ± 0.1426 | 0.4711 ± 0.2065 | 0.8494 ± 0.0913 | 0.99 ± 0.03 | 1.2023 ± 0.0101 |
| 5 | `0.0003_0.0005_4_ortho_c1_r1.5_k1_o1` | 0.4435 ± 0.1528 | 0.4372 ± 0.1505 | 0.4697 ± 0.2261 | 0.8443 ± 0.1081 | 0.99 ± 0.02 | 1.2023 ± 0.0100 |

**Best (eval_loss):** `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5`. Winner detail = mean ± std over seeds `{21…50}` (n=30).

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.4335 ± 0.1385 | 0.4587 ± 0.2093 | 0.8174 ± 0.0908 | 0.8437 ± 0.0954 | 0.99 ± 0.02 |
| concat(P) | 0.0072 ± 0.0047 | −0.0166 ± 0.0162 | — | 0.5638 ± 0.0385 | 0.93 ± 0.00 |
| mean(S) | 0.4280 ± 0.1383 | 0.4508 ± 0.2094 | — | 0.8402 ± 0.0972 | 0.99 ± 0.02 |

Probes: subtype←S_other = 0.9970 ± 0.0096 | X←S R² = −1.8640 ± 0.3984 | X←P R² = −8.4006 ± 0.0496 | Δ(S−P) = **6.5365 ± 0.4081**  
Own-view: X←S = −0.4117 ± 0.2590 | X←P = −6.0275 ± 0.0202 | X←[P;S] = −8.8034 ± 0.5267  
Alignment: cosine = −0.0289 ± 0.1335 | CCA = 0.9434 ± 0.0108 | CKA = 0.6734 ± 0.0543

---

## Analysis

Unless noted, AE / OMIDIENT figures below are **multi-seed means** (n=30), including Top-10 / Top-5 tables.

**Yes — these runs are on filtered KIRC.** Every evaluate block prints `(289, 1000)/(289, 1000)/(289, 503)` and writes under `models_kirc_filt_*`.

**MOCSS / M2 — private still carries subtype.** MOCSS: concat(P) 0.5224 ± 0.0947 ≈ concat(P,S) 0.5397 ± 0.0000 with mean(S) 0.5239 ± 0.0382. M2 loss-best stays in the same band (concat 0.5296 ± 0.0215). Same “private steals shared” pattern as BRCA, now at BRCA feature widths — and stable across seeds for MOCSS concat NMI (std ≈ 0).

**M1 / VICReg / M3 loss-best — S strong, concat collapses (high seed variance).** Multi-seed gaps remain large (M1 gap 0.3056 ± 0.2580; VICReg 0.4679 ± 0.1598), but concat NMI for loss-best M1/VICReg/M3 is **noisy** across seeds (e.g. M1 concat 0.2153 ± 0.2552, M3 concat 0.2055 ± 0.2166) — the single-seed “0.0211 collapse” is not universal. Under n=30, some configs keep higher mean concat than the loss-best row (see Top-10 tables).

**Method 3 — best AE Δ X R² (2.3700 ± 1.2826)** with weak spectral ceiling (`nmi_spectral_U ≈ 0.01`). Role separation shows up in Δ even when mean concat NMI is poor; seed variance on Δ is large (±≈1.3).

**OMIDIENT — near-zero concat(P), large positive Δ** (no-ortho Δ 6.5705 ± 0.3542; +ortho 6.5365 ± 0.4081) because $P$ is reconstructively collapsed (X←P ≈ −6), not because absolute $R^2$ is BRCA-like. Multi-seed shared/concat NMI (~0.43) is **higher** than the single-seed loss-best (~0.24–0.29).

### Why Ridge $R^2$ is still largely negative (despite 1000-d features)

Matching **feature width** to BRCA does **not** match BRCA’s probe regime:

1. **Sample size.** BRCA $N=875$ → test ≈175. Filtered KIRC $N=289$ → test ≈58. Multi-output Ridge from 32-d codes → 1000-d $Y$ with ~58 test rows is still underdetermined / high-variance; $R^2$ below 0 means “worse than predicting the feature-wise mean.”
2. **What filtering fixes.** Raw KIRC needed PCA-on-$Y$ because width was 58k. Filtered width ≤1000 removes that pathology; absolute $R^2$ need not become BRCA-positive.
3. **HV targets are hard.** Top-variance features are the noisiest / highest-dynamic-range coordinates; linear probes from small latents often fail even when clustering NMI is high.
4. **Read Δ, not absolute $R^2$.** OMIDIENT multi-seed Δ ≈ +6.5 means $P$ is *much worse* than $S$ (both negative). M3 multi-seed Δ ≈ +2.4 is the AE-private win. BRCA own-view $R^2$ ≈ 0.3–0.5 came with ~3× more samples, not only similar $p$.

**Bottom line for the thesis:** filtered KIRC validates that **role diagnostics (NMI bars, gap, signed Δ, CKA)** transfer at BRCA-matched $p$ under 30-seed aggregation; absolute Ridge magnitudes remain $N$-limited. Raw KIRC stays the stress-test appendix for ultra-wide $Y$.


## Figures

Outputs: [`figures_kirc_filt/`](./figures_kirc_filt/) (same layout as BRCA).

| # | Files | Needs checkpoints? |
| - | ----- | ------------------ |
| 1–4 | `01_nmi_bars_*.png`, `02_scatter_*.png`, `03_metric_heatmap_*.png`, `04_method_schematic.png` | No (n=30 panel numbers) |
| 5–6 | `05_embedding_umap.png`, `06_sweep_*.png` | Yes (`models_kirc_filt_*` on Triton) |

**Local (figs 1–4):**
```bash
PYTHONPATH=.. python -m multiomics.code.viz.run_all --mode readme --disease kirc_filt
```

**Triton (figs 5–6, or all):** after syncing code with updated `panel_data.py`,
```bash
sbatch run_viz_kirc_filt.slurm
```

**Fetch figures to laptop** (from repo root):
```bash
mkdir -p docs/figures_kirc_filt
rsync -avz --progress \
  triton_via_kosh:/scratch/work/soumir1/githubmultiomics/multiomics/docs/figures_kirc_filt/ \
  docs/figures_kirc_filt/
```

---

## Triton commands

```bash
bash setup_kirc_filt_data.sh
sbatch run_mocss_kirc_filt.slurm
sbatch run_method1_kirc_filt.slurm
sbatch run_method1_vicreg_kirc_filt.slurm
sbatch run_method2_kirc_filt.slurm
sbatch run_method3_kirc_filt.slurm
sbatch run_method2_omidient_kirc_filt.slurm
sbatch run_omidient_kirc_filt.slurm
sbatch run_omidient_ortho_kirc_filt.slurm
# figures (UMAP + sweeps need models on disk):
sbatch run_viz_kirc_filt.slurm
# 30-seed top configs (already done):
#   bash submit_multiseed_30_kirc_filt_families.sh
```
