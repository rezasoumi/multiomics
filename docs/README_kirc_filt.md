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

**Single-seed sweeps:** seed 21, split `random_state=1`. Optimizer: Methods 1–3 / M2+OMI `lr=2e-4`, `wd=7e-4`; OMIDIENT `lr=3e-4`, `wd=5e-4`, `K=4`. Tables below are **single-seed** until a 30-seed aggregate is fetched.

**Multi-seed (top configs × seeds 21…50):** registry `code/multiseed/paper_configs_kirc_filt.py` (61 runs: top-10 per method family, top-5 for each OMIDIENT variant, plus MOCSS). Triton: `bash submit_multiseed_30_kirc_filt_families.sh` (or `sbatch run_multiseed_30_kirc_filt.slurm`). Fetch: `bash fetch_multiseed_30_kirc_filt.sh` → `results/multiseed_30_kirc_filt/`.

**Ranking:** same as BRCA (label-free core validation loss). Method 1 / VICReg → `L_std + L_shared + L_priv + L_ctr` (`L_vic` excluded for VICReg). Method 2 / M2+OMI → `L_recon + L_ctr`. Method 3 → `L_spec + L_res + L_ctr`. OMIDIENT → `L_ctr + L_recon + KL`.

**Note on Ridge R²:** same probe as BRCA (Ridge α=1). Feature width is now BRCA-scale, so **no PCA-on-Y** (width ≤1000 < trigger). Absolute \(R^2\) can still be largely negative because **\(N\) is small** (test ≈58), not because of 58k-d targets — see Analysis. Prefer **Δ = R²(S)−R²(P)** and NMI/CKA for comparisons.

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

`gap S−PS` = mean(S) NMI − concat(P,S) NMI. Ridge numbers from evaluate re-runs on the loss-best configs (filtered logs).

| Config | mean(S) NMI | concat(P) NMI | concat(P,S) NMI | gap S−PS | Δ X R² | X←S own | X←P own | X←[P;S] own | CKA |
| ------ | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS (AE) `0.0002_0.0007` | 0.5397 | 0.5397 | 0.5397 | 0.0000 | −0.2126 | −3.1374 | −2.9486 | −4.2477 | 0.6559 |
| M1 + `b_m` (a0.7 b0.5 g1.5 p1.0) | 0.5397 | 0.0211 | 0.0211 | **+0.5186** | 0.1381 | −3.2339 | −2.4927 | −4.4348 | 0.6642 |
| VICReg + `b_m` (a0.5 b0.5 v0.1 p1.0) | 0.5397 | 0.0211 | 0.0211 | **+0.5186** | −0.3323 | −2.9274 | −2.0354 | −3.9633 | 0.7756 |
| M2 (AE) (r0.3 c2.0 v0.1) | 0.5397 | 0.5397 | 0.5397 | 0.0000 | 0.3575 | −2.0841 | −1.6947 | −2.6961 | 0.6907 |
| M3 spectral (s2 r1 c0) | 0.4956 | 0.0211 | 0.0211 | **+0.4745** | **2.2400** | −1.6408 | −2.3922 | −3.4832 | 0.4497 |
| M2 + OMIDIENT P (r0.3 c0.5 v0.1 k4) | 0.4574 | 0.0173 | 0.4574 | 0.0000 | 2.3548 | −2.6056 | −6.0548 | −7.2025 | 0.6750 |
| OMIDIENT (no ortho) (c1 r1.5 k2) | 0.2415 | 0.0007 | 0.2415 | 0.0000 | 5.8795 | −0.6336 | −6.0557 | −8.9365 | 0.5408 |
| OMIDIENT (+ortho) (c1 r1.5 k2 o0.5) | 0.2865 | 0.0007 | 0.2865 | 0.0000 | **6.3217** | −0.4780 | −6.0556 | −8.6359 | 0.5576 |

---

## Summary (best by eval_loss)

| Method | Best config | concat NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ------ | ----------- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS (AE) | `0.0002_0.0007` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | — |
| Method 1 (+`b_m`) | `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 1.00 | 1.3647 |
| Method 1 VICReg (+`b_m`) | `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3444 |
| Method 2 | `0.0002_0.0007_r0.3_c2.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6079 |
| Method 3 (spectral) | `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.0211 | 0.4956 | −0.0606 | 0.6207 | 0.93 | 0.3374 |
| Method 2 + OMIDIENT P | `0.0002_0.0007_r0.3_c0.5_v0.1_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6236 |
| OMIDIENT (no ortho) | `0.0003_0.0005_4_c1_r1.5_k2` | 0.2415 | 0.2415 | 0.1559 | 0.7069 | 1.00 | 1.1905 |
| OMIDIENT (+ortho) | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5` | 0.2865 | 0.2865 | 0.2383 | 0.7586 | 1.00 | 1.1910 |

---

## Baseline: MOCSS (AE)

Package: `code/ae/`. Results: `results/models_kirc_filt_ae/0.0002_0.0007/`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.5397 | 0.6224 | 0.8887 | 0.9138 | 1.00 |
| concat(P) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |
| mean(S) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −6.8206 | X←P R² = −6.6079 | Δ(S−P) = −0.2126  
Own-view: X←S = −3.1374 | X←P = −2.9486 | X←[P;S] = −4.2477  
Alignment: cosine = 0.0821 | CCA = 1.0000 | CKA = 0.6559

---

## Method 1 (+ `b_m`)

Package: `code/method1_predictability/`. Results: `results/models_kirc_filt_method1/`. Rank: `eval_loss = L_std + L_shared + L_priv + L_ctr`.

### Top 10 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 1.00 | 1.3647 |
| 2 | `0.0002_0.0007_a1.5_b0.5_g1.5_p1.0_l1.0` | 0.0211 | 0.8335 | −0.0606 | 0.6207 | 1.00 | 1.3721 |
| 3 | `0.0002_0.0007_a1.0_b0.5_g1.5_p1.0_l1.0` | 0.0211 | 1.0000 | −0.0606 | 0.6207 | 0.93 | 1.3731 |
| 4 | `0.0002_0.0007_a1.0_b0.5_g0.7_p1.0_l1.0` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 1.3732 |
| 5 | `0.0002_0.0007_a0.3_b0.7_g0.7_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3754 |
| 6 | `0.0002_0.0007_a0.7_b0.7_g1.0_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3766 |
| 7 | `0.0002_0.0007_a1.0_b0.7_g1.5_p1.0_l1.0` | 0.0211 | 0.0387 | −0.0606 | 0.6207 | 0.93 | 1.3771 |
| 8 | `0.0002_0.0007_a0.3_b0.5_g0.7_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3789 |
| 9 | `0.0002_0.0007_a1.0_b0.7_g0.7_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 1.00 | 1.3807 |
| 10 | `0.0002_0.0007_a1.5_b0.5_g0.7_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 1.00 | 1.3808 |

**Best (eval_loss):** `0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.0211 | −0.0606 | 0.6503 | 0.6207 | 1.00 |
| concat(P) | 0.0211 | −0.0606 | — | 0.6207 | 1.00 |
| mean(S) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −6.1525 | X←P R² = −6.2905 | Δ(S−P) = 0.1381  
Own-view: X←S = −3.2339 | X←P = −2.4927 | X←[P;S] = −4.4348  
Alignment: cosine = 0.0654 | CCA = 1.0000 | CKA = 0.6642

> Loss-best collapses concat NMI while `mean(S)` stays strong (private dilutes). Rank 4 keeps concat NMI = 0.5397.

---

## Method 1 VICReg (+ `b_m`)

Package: `code/method1_vicreg_ablation/`. Results: `results/models_kirc_filt_method1_vicreg/`. Rank: `eval_loss = L_std + L_shared + L_priv + L_ctr` (`L_vic` excluded).

### Top 10 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3444 |
| 2 | `0.0002_0.0007_a0.3_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3488 |
| 3 | `0.0002_0.0007_a1.5_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3515 |
| 4 | `0.0002_0.0007_a0.7_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3547 |
| 5 | `0.0002_0.0007_a0.7_b0.5_v0.1_p0.5_l1.0` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 1.3555 |
| 6 | `0.0002_0.0007_a1.5_b0.5_v0.5_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3584 |
| 7 | `0.0002_0.0007_a1.5_b0.7_v0.1_p1.0_l1.0` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 0.93 | 1.3587 |
| 8 | `0.0002_0.0007_a1.5_b0.5_v0.1_p0.5_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 1.00 | 1.3589 |
| 9 | `0.0002_0.0007_a1.0_b0.5_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3591 |
| 10 | `0.0002_0.0007_a0.5_b0.7_v0.1_p1.0_l1.0` | 0.0211 | 0.5397 | −0.0606 | 0.6207 | 0.93 | 1.3596 |

**Best (eval_loss):** `0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.0211 | −0.0606 | 0.6503 | 0.6207 | 0.93 |
| concat(P) | 0.0211 | −0.0606 | — | 0.6207 | 0.93 |
| mean(S) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −6.3447 | X←P R² = −6.0124 | Δ(S−P) = −0.3323  
Own-view: X←S = −2.9274 | X←P = −2.0354 | X←[P;S] = −3.9633  
Alignment: cosine = 0.0561 | CCA = 1.0000 | CKA = 0.7756

> Same dilution pattern as Method 1 on the loss-best cell; ranks 5 and 7 recover concat NMI = 0.5397.

---

## Method 2 (AE private)

Package: `code/method2_joint_vicreg/`. Results: `results/models_kirc_filt_method2/`. Rank: `eval_loss = L_recon + L_ctr`.

### Top 10 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_r0.3_c2.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6079 |
| 2 | `0.0002_0.0007_r0.5_c2.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6092 |
| 3 | `0.0002_0.0007_r0.3_c1.5_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6110 |
| 4 | `0.0002_0.0007_r0.5_c1.5_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6120 |
| 5 | `0.0002_0.0007_r0.7_c2.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6124 |
| 6 | `0.0002_0.0007_r0.7_c1.5_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6126 |
| 7 | `0.0002_0.0007_r0.5_c1.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6129 |
| 8 | `0.0002_0.0007_r0.7_c1.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6135 |
| 9 | `0.0002_0.0007_r1.0_c2.0_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6137 |
| 10 | `0.0002_0.0007_r1.0_c1.5_v0.1` | 0.5397 | 0.5397 | 0.6224 | 0.9138 | 1.00 | 0.6138 |

**Best (eval_loss):** `0.0002_0.0007_r0.3_c2.0_v0.1`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.5397 | 0.6224 | 0.8887 | 0.9138 | 1.00 |
| concat(P) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |
| mean(S) | 0.5397 | 0.6224 | — | 0.9138 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −4.6121 | X←P R² = −4.9696 | Δ(S−P) = 0.3575  
Own-view: X←S = −2.0841 | X←P = −1.6947 | X←[P;S] = −2.6961  
Alignment: cosine = 0.0622 | CCA = 1.0000 | CKA = 0.6907

---

## Method 3 (spectral / graph shared)

Package: `code/method3_spectral_graph/`. Results: `results/models_kirc_filt_method3/`. Rank: `eval_loss = L_spec + L_res + L_ctr`.  
Spectral ceiling: `nmi_spectral_U = 0.0104`.

### Top 10 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.0211 | 0.4956 | −0.0606 | 0.6207 | 0.93 | 0.3374 |
| 2 | `0.0002_0.0007_s1.5_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.0211 | 0.4956 | −0.0606 | 0.6207 | 0.93 | 0.3380 |
| 3 | `0.0002_0.0007_s1.0_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.0211 | 0.4956 | −0.0606 | 0.6207 | 0.93 | 0.3381 |
| 4 | `0.0002_0.0007_s2.0_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0768 | 0.4956 | 0.0083 | 0.5690 | 1.00 | 0.3388 |
| 5 | `0.0002_0.0007_s1.5_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0174 | 0.4956 | −0.0603 | 0.6379 | 1.00 | 0.3395 |
| 6 | `0.0002_0.0007_s1.0_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0174 | 0.5397 | −0.0603 | 0.6379 | 1.00 | 0.3396 |
| 7 | `0.0002_0.0007_s0.5_r1.0_c0.0_v0.1_vw0.5_lk0.5` | 0.1163 | 0.1758 | 0.0836 | 0.6552 | 1.00 | 0.3396 |
| 8 | `0.0002_0.0007_s1.0_r0.3_c0.0_v0.1_vw0.5_lk0.5` | 0.0528 | 0.5397 | −0.0314 | 0.5000 | 1.00 | 0.3429 |
| 9 | `0.0002_0.0007_s2.0_r0.3_c0.0_v0.1_vw0.5_lk0.5` | 0.0641 | 0.4956 | −0.0137 | 0.5345 | 1.00 | 0.3430 |
| 10 | `0.0002_0.0007_s0.5_r0.5_c0.0_v0.1_vw0.5_lk0.5` | 0.0528 | 0.1851 | −0.0314 | 0.5000 | 1.00 | 0.3435 |

**Best (eval_loss):** `0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.0211 | −0.0606 | 0.6503 | 0.6207 | 0.93 |
| concat(P) | 0.0211 | −0.0606 | — | 0.6207 | 0.93 |
| mean(S) | 0.4956 | 0.5654 | — | 0.8966 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −3.5646 | X←P R² = −5.8046 | Δ(S−P) = **2.2400**  
Own-view: X←S = −1.6408 | X←P = −2.3922 | X←[P;S] = −3.4832  
Alignment: cosine = −0.0764 | CCA = 1.0000 | CKA = 0.4497

> Clearest AE-private **positive Δ X R²** on filtered KIRC; concat collapses via private dilution. Spectral \(U\) is nearly label-unaligned (`nmi_spectral_U ≈ 0.01`).

---

## Method 2 + OMIDIENT private

Package: `code/method2_omidient_private/`. Results: `results/models_kirc_filt_method2_omidient/`. Rank: `eval_loss = L_recon + L_ctr`.

### Top 10 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0002_0.0007_r0.3_c0.5_v0.1_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6236 |
| 2 | `0.0002_0.0007_r0.7_c1.0_v1.0_k4` | 0.4241 | 0.4241 | 0.4644 | 0.8621 | 1.00 | 0.6247 |
| 3 | `0.0002_0.0007_r0.3_c1.0_v1.0_k4` | 0.3448 | 0.3448 | 0.3392 | 0.8103 | 1.00 | 0.6254 |
| 4 | `0.0002_0.0007_r0.7_c2.0_v1.0_k4` | 0.4241 | 0.4241 | 0.4644 | 0.8621 | 1.00 | 0.6255 |
| 5 | `0.0002_0.0007_r0.7_c0.5_v1.0_k4` | 0.3947 | 0.3947 | 0.4195 | 0.8448 | 1.00 | 0.6256 |
| 6 | `0.0002_0.0007_r0.7_c1.0_v0.1_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6264 |
| 7 | `0.0002_0.0007_r1.5_c1.0_v1.0_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6274 |
| 8 | `0.0002_0.0007_r1.5_c2.0_v0.1_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6274 |
| 9 | `0.0002_0.0007_r1.5_c2.0_v1.0_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6276 |
| 10 | `0.0002_0.0007_r0.7_c0.5_v0.1_k4` | 0.4574 | 0.4574 | 0.5129 | 0.8793 | 1.00 | 0.6283 |

**Best (eval_loss):** `0.0002_0.0007_r0.3_c0.5_v0.1_k4`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.4574 | 0.5129 | 0.8471 | 0.8793 | 1.00 |
| concat(P) | 0.0173 | −0.0230 | — | 0.5172 | 0.93 |
| mean(S) | 0.4574 | 0.5129 | — | 0.8793 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −6.0505 | X←P R² = −8.4054 | Δ(S−P) = 2.3548  
Own-view: X←S = −2.6056 | X←P = −6.0548 | X←[P;S] = −7.2025  
Alignment: cosine = −0.0178 | CCA = 1.0000 | CKA = 0.6750

---

## OMIDIENT (no ortho)

Package: `code/prod_gamma_dirvae/`. Results: `results/models_kirc_filt_ProdGammaDirVae/`. Rank: `eval_loss = L_ctr + L_recon + KL`.

### Top 5 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0003_0.0005_4_c1_r1.5_k2` | 0.2415 | 0.2415 | 0.1559 | 0.7069 | 1.00 | 1.1905 |
| 2 | `0.0003_0.0005_4_c1_r1.5_k1` | 0.2415 | 0.2415 | 0.1559 | 0.7069 | 1.00 | 1.1905 |
| 3 | `0.0003_0.0005_4_c1_r1.5_k0.5` | 0.2415 | 0.2415 | 0.1559 | 0.7069 | 1.00 | 1.1905 |
| 4 | `0.0003_0.0005_4_c0.5_r0.7_k2` | 0.2703 | 0.2703 | 0.2090 | 0.7414 | 1.00 | 1.1926 |
| 5 | `0.0003_0.0005_4_c0.5_r0.7_k1` | 0.2703 | 0.2703 | 0.2090 | 0.7414 | 1.00 | 1.1926 |

**Best (eval_loss):** `0.0003_0.0005_4_c1_r1.5_k2`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.2415 | 0.1559 | 0.6794 | 0.7069 | 1.00 |
| concat(P) | 0.0007 | −0.0061 | — | 0.5345 | 0.93 |
| mean(S) | 0.2415 | 0.1559 | — | 0.7069 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −2.4676 | X←P R² = −8.3471 | Δ(S−P) = 5.8795  
Own-view: X←S = −0.6336 | X←P = −6.0557 | X←[P;S] = −8.9365  
Alignment: cosine = −0.1562 | CCA = 0.9511 | CKA = 0.5408

---

## OMIDIENT (+ortho)

Package: `code/prod_gamma_dirvae/`. Results: `results/models_kirc_filt_ProdGammaDirVae/`. Rank: `eval_loss = L_ctr + L_recon + KL` (`L_ortho` excluded from ranking).

### Top 5 by eval_loss

| Rank | Config | NMI | s_nmi | ARI | Acc | kNN | eval_loss |
| ---: | ------ | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5` | 0.2865 | 0.2865 | 0.2383 | 0.7586 | 1.00 | 1.1910 |
| 2 | `0.0003_0.0005_4_ortho_c1_r1.5_k1_o0.5` | 0.2865 | 0.2865 | 0.2383 | 0.7586 | 1.00 | 1.1911 |
| 3 | `0.0003_0.0005_4_ortho_c1_r1.5_k0.5_o0.5` | 0.2865 | 0.2865 | 0.2383 | 0.7586 | 1.00 | 1.1913 |
| 4 | `0.0003_0.0005_4_ortho_c1_r1.5_k2_o1` | 0.2865 | 0.2553 | 0.2383 | 0.7586 | 1.00 | 1.1930 |
| 5 | `0.0003_0.0005_4_ortho_c1_r1.5_k1_o1` | 0.3236 | 0.3236 | 0.3032 | 0.7931 | 1.00 | 1.1930 |

**Best (eval_loss):** `0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5`.

| | nmi | ari | f_score | acc | knn |
| --- | ---: | ---: | ---: | ---: | ---: |
| concat(P,S) | 0.2865 | 0.2383 | 0.7211 | 0.7586 | 1.00 |
| concat(P) | 0.0007 | −0.0061 | — | 0.5345 | 0.93 |
| mean(S) | 0.2865 | 0.2383 | — | 0.7586 | 1.00 |

Probes: subtype←S_other = 1.0000 | X←S R² = −2.0255 | X←P R² = −8.3472 | Δ(S−P) = **6.3217**  
Own-view: X←S = −0.4780 | X←P = −6.0556 | X←[P;S] = −8.6359  
Alignment: cosine = −0.1628 | CCA = 0.9522 | CKA = 0.5576

---

## Analysis

**Yes — these runs are on filtered KIRC.** Every evaluate block prints `(289, 1000)/(289, 1000)/(289, 503)` and writes under `models_kirc_filt_*`. The pasted `reeval_kirc_ridge_*.out` table with Δ≈19 / X←P≈−16 is **raw** KIRC (`models_kirc_*`, not `models_kirc_filt_*`) — ignore it for this README.

**MOCSS / M2 — private still carries subtype.** concat(P) ≈ concat(P,S) ≈ mean(S) ≈ 0.54: same “private steals shared” pattern as BRCA/raw KIRC, now at BRCA feature widths.

**M1 / VICReg / M3 loss-best — S strong, concat collapses.** gap S−PS ≈ +0.47–0.52: private dilutes integration under eval_loss selection (several other sweep cells keep concat NMI = 0.54).

**Method 3 — best AE Δ X R² (+2.24)** with weak spectral ceiling (`nmi_spectral_U ≈ 0.01`). Role separation shows up in Δ even when concat NMI is poor.

**OMIDIENT — near-zero concat(P), large positive Δ** because \(P\) is reconstructively collapsed (X←P ≈ −6), not because absolute \(R^2\) is BRCA-like.

### Why Ridge \(R^2\) is still largely negative (despite 1000-d features)

Matching **feature width** to BRCA does **not** match BRCA’s probe regime:

1. **Sample size.** BRCA \(N=875\) → test ≈175. Filtered KIRC \(N=289\) → test ≈58. Multi-output Ridge from 32-d codes → 1000-d \(Y\) with ~58 test rows is still underdetermined / high-variance; \(R^2\) below 0 means “worse than predicting the feature-wise mean.”
2. **What filtering fixes.** Raw KIRC needed PCA-on-\(Y\) because width was 58k. Filtered width ≤1000 removes that pathology; absolute \(R^2\) need not become BRCA-positive.
3. **HV targets are hard.** Top-variance features are the noisiest / highest-dynamic-range coordinates; linear probes from small latents often fail even when clustering NMI is high.
4. **Read Δ, not absolute \(R^2\).** OMIDIENT Δ ≈ +6 means \(P\) is *much worse* than \(S\) (both negative). M3 Δ ≈ +2.24 is the AE-private win. BRCA own-view \(R^2\) ≈ 0.3–0.5 came with ~3× more samples, not only similar \(p\).

**Bottom line for the thesis:** filtered KIRC validates that **role diagnostics (NMI bars, gap, signed Δ, CKA)** transfer at BRCA-matched \(p\); absolute Ridge magnitudes remain \(N\)-limited. Raw KIRC stays the stress-test appendix for ultra-wide \(Y\).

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
# optional: sbatch run_viz_kirc_filt.slurm
```
