# Filtered KIRC — what the numbers actually measure (diagnostics)

**Disease key:** `kirc_filt` · **Script:** [`code/diagnose_kirc_labels.py`](../code/diagnose_kirc_labels.py) · **Job:** [`run_diagnose_kirc_filt.slurm`](../run_diagnose_kirc_filt.slurm) · **Raw output:** `results/kirc_filt_diagnostics.json` (Triton job `21999063`)  
Companion to [`README_kirc_filt.md`](./README_kirc_filt.md). Loss-best checkpoints only, **single seed (21)**, no retraining.

```bash
sbatch run_diagnose_kirc_filt.slurm
# subset: python -u -m multiomics.code.diagnose_kirc_labels --runs method2,method3 --modes test
```

---

## TL;DR

1. **KIRC labels are tumor (265) vs normal (24), not subtypes.** 8.3 % minority class. The label `class2` is `1` for TCGA barcode type `-11` (adjacent normal).
2. **Every README number comes from a 58-row test split with only 8 normals** (50 tumors). k-means/NMI/ARI/accuracy use those 58 rows; kNN, logistic and Ridge probes split them again (`PROBE_TEST_SIZE=0.25`) into **43 train / 15 test rows**.
3. **The recurring `0.5397` is one specific partition:** a 13-sample cluster holding all 8 normals + 5 tumors, vs 45 tumors. Accuracy `53/58 = 0.9138` follows exactly. `0.0211` is another specific partition (42 / 16 split, 7 normals in the big cluster, accuracy `36/58 = 0.6207`) that is **unrelated to the label**.
4. **The data, not the model, decides these partitions.** Raw-data PCA-10 + k-means reproduces both: standardised raw all-views gives `0.5397`; raw methylation gives `0.0211`. **Raw mRNA PCA-10 beats every learned embedding** (NMI 0.73 test / 0.68 all vs ≤ 0.54 / ≤ 0.52).
5. **Low `concat(P)` NMI does not mean P is free of tumor/normal information.** Cross-validated AUROC of `concat(P)` is ≈ 1.0 for MOCSS, M1, M1+VICReg, M2 (and 0.89–0.999 for M3) even where k-means NMI is 0.02. Only the OMIDIENT private codes sit at chance (AUROC ≈ 0.4–0.47), and they are also nearly constant (total variance 0.08).
6. **Negative Ridge R² is a probe-design effect.** A control that predicts X_A from PCA of the *raw* foreign views gets R² = −9.2 (test) / −3.6 (all), worse than the learned codes.
7. **What survives on all 289 samples:** M3 keeps the largest AE-private Δ X R² (+2.24 → +2.60); M1 / M1+VICReg stay ≤ 0; MOCSS ≈ 0; OMIDIENT's huge test-split Δ (5.9–6.3) shrinks to ≈ 1.1–1.2 (BRCA: 1.114). Method 2's +0.36 flips to −0.22.

---

## 1. Setup facts

| Item | Value |
| --- | --- |
| Cohort | 289 samples: **265 tumor** (`-01`: 264, `-05`: 1), **24 normal** (`-11`) |
| Test split used by every `evaluate.py` | 20 %, `random_state=1`, not stratified → **58 rows: 50 tumor / 8 normal** |
| k-means, NMI, ARI, Hungarian acc | on those 58 rows |
| kNN / logistic / Ridge probes | on those 58 rows, split again 75 / 25 → **43 train / 15 test** |
| Ridge probe input width | 64 (two foreign 32-d codes) or 32 (own code) |
| Ridge target | `RIDGE_Y_PCA_TRIGGER = 512`: mRNA (1000) and methylation (1000) targets **are PCA-compressed to 50 comps**, miRNA (503) is **not** → the mean over targets mixes spaces |
| "all" mode (this doc) | all 289 rows; encoder saw most of them in training, so use it for geometry, not as a held-out score. Probe split: 216 / 73 |

> Correction to `README_kirc_filt.md`: it said "no PCA-on-Y (width ≤ 1000 < trigger)". The trigger is 512, so PCA *is* applied to the 1000-wide views. The same code path applies to BRCA (also 1000 / 1000 / 503); check which path the saved BRCA numbers used.

---

## 2. What `0.5397` and `0.0211` are

| Partition | Cluster sizes | Normals per cluster | NMI | ARI | Hungarian acc |
| --- | --- | --- | ---: | ---: | ---: |
| "normal-enriched" | 45 / 13 | 0 / **8** | **0.5397** | 0.622 | 53/58 = 0.9138 |
| "nuisance axis" | 42 / 16 | 7 / 1 | **0.0211** | −0.061 | 36/58 = 0.6207 |

On all 289 rows the same two patterns appear: ≈ 245 / 44 with all 24 normals in the small cluster (NMI ≈ 0.50–0.52), and ≈ 193 / 96 with 18 normals in the big cluster (NMI ≈ 0.003). The 0.5397 cluster contains every normal plus a block of tumors, so it is not a clean tumor/normal split.

---

## 3. Raw-data baselines (PCA-10 → k-means, k = 2)

| View | NMI test (58) | NMI all (289) | Note |
| --- | ---: | ---: | --- |
| raw mRNA | **0.7316** | **0.6837** | 8/10 and 24/33 normals in small cluster |
| raw miRNA | 0.4956 | 0.5208 | |
| raw methylation | 0.0211 | 0.0031 | same 42/16 (193/96) nuisance partition as `concat(P)` below |
| raw all views, unscaled | 0.0211 | 0.0029 | methylation dominates |
| raw all views, standardised | 0.5397 | 0.5335 | same partition as MOCSS / M2 |

No learned embedding beats raw mRNA on this label. The labels are tumor/normal, which is mainly a transcriptomic difference, and none of the methods are label-aware.

---

## 4. Clustering and linear-probe diagnostics

`CV-AUROC` is a 5-fold (or fewer) cross-validated, balanced logistic regression with normal = positive. Chance ≈ 0.5.

### Test split (58 rows, 8 normals)

| Method | mean(S) NMI | concat(P) NMI (std.) | concat(P,S) NMI | balanced(P,S) NMI | CV-AUROC concat(P) | Var P / S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS | 0.5397 | 0.5397 (0.5397) | 0.5397 | 0.5397 | 1.000 | 5.4 |
| M1 + b_m | 0.5397 | 0.0211 (0.5397) | 0.0211 | 0.5397 | 1.000 | 19.6 |
| M1 + VICReg | 0.5397 | 0.0211 (0.0211) | 0.0211 | 0.5397 | 1.000 | 4.9 |
| M2 | 0.5397 | 0.5397 (0.5397) | 0.5397 | 0.5397 | 1.000 | 18.0 |
| M3 | 0.4956 | 0.0211 (0.0211) | 0.0211 | 0.0211 | 0.887 | 3.6 |
| M2 + OMIDIENT P | 0.4574 | 0.0173 (0.0173) | 0.4574 | 0.4574 | 0.463 | 0.03 |
| OMIDIENT | 0.2415 | 0.0007 (0.0087) | 0.2415 | 0.2415 | 0.473 | 0.24 |
| OMIDIENT +ortho | 0.2865 | 0.0007 (0.0087) | 0.2865 | 0.3042 | 0.473 | 0.23 |

### All 289 samples (24 normals)

| Method | mean(S) NMI | concat(P) NMI (std.) | concat(P,S) NMI | balanced(P,S) NMI | CV-AUROC concat(P) | Var P / S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS | 0.5086 | 0.0029 (0.5086) | 0.4969 | 0.5086 | 1.000 | 5.7 |
| M1 + b_m | 0.4969 | 0.0031 (0.0031) | 0.0031 | 0.5208 | 1.000 | 22.6 |
| M1 + VICReg | 0.5086 | 0.0034 (0.0034) | 0.0034 | 0.1521 | 1.000 | 5.9 |
| M2 | 0.5086 | 0.0031 (0.5609) | 0.0031 | 0.5335 | 1.000 | 18.8 |
| M3 | **0.1285** | 0.0034 (0.0034) | 0.0034 | 0.0034 | 0.999 | 4.1 |
| M2 + OMIDIENT P | 0.3741 | 0.0000 (0.0001) | 0.3741 | 0.3675 | 0.386 | 0.03 |
| OMIDIENT | 0.1259 | 0.0023 (0.0008) | 0.1221 | 0.1160 | 0.390 | 0.22 |
| OMIDIENT +ortho | 0.1397 | 0.0023 (0.0008) | 0.1368 | 0.1353 | 0.390 | 0.21 |

### What this shows

- **Identical NMI across methods is the same partition.** Different encoders produce the same 45 / 13 cut because the normal-vs-tumor axis is in the data.
- **`concat(P)` / `concat(P,S)` collapse is mostly scale.** For M1, M1+VICReg and M2 the private block has 5–23× more variance than the shared block. Standardising or block-balancing the concat often recovers 0.5397 (M1, M2). The collapsed partition (42 / 16 test, 193 / 96 all) matches the **raw methylation** partition, so the private codes inherit a methylation-driven axis that is not tumor/normal. (VICReg `balanced` does not recover in all mode: 0.15.)
- **P still carries the label.** CV-AUROC of `concat(P)` ≈ 1.0 for every AE-private method, M3 included (0.887 test, 0.999 all). k-means NMI of 0.02 therefore says "the top-variance direction of P is not tumor/normal", not "P contains no tumor/normal signal". This agrees with the thesis rule that low `concat(P)` NMI is not evidence of disentanglement.
- **OMIDIENT private codes are collapsed.** Total variance ≈ 0.08 (vs 1.6–36 for the others), identical across the three OMIDIENT-family runs, CV-AUROC at chance. They carry no tumor/normal signal, but also almost no signal at all.
- **Several test-split NMIs do not survive on all 289 rows.** M3 `mean(S)` 0.4956 → **0.1285** (k-means gives an even 142 / 147 split), OMIDIENT 0.2415 → 0.1259, M2+OMIDIENT 0.4574 → 0.3741, MOCSS `concat(P)` 0.5397 → 0.0029. M3's S still separates the label linearly (AUROC 0.991) but its top-variance axis is something else; the spectral target has `nmi_spectral_U ≈ 0.01`, so that is plausible but untested.

---

## 5. Ridge probes (test split 43/15 vs all 216/73)

| Method | Δ X R² test → all | X←S own test → all | X←P own test → all |
| --- | ---: | ---: | ---: |
| MOCSS | −0.213 → +0.080 | −3.137 → −0.931 | −2.949 → −0.807 |
| M1 + b_m | +0.138 → −0.329 | −3.234 → −0.788 | −2.493 → −0.749 |
| M1 + VICReg | −0.332 → −0.354 | −2.927 → −0.755 | −2.035 → −0.789 |
| M2 | +0.357 → −0.218 | −2.084 → −1.056 | −1.695 → −0.685 |
| M3 | **+2.240 → +2.596** | −1.641 → −0.538 | −2.392 → −1.738 |
| M2 + OMIDIENT P | +2.355 → +0.263 | −2.606 → −0.685 | −6.055 → −0.838 |
| OMIDIENT | +5.879 → +1.204 | −0.634 → −0.126 | −6.056 → −0.845 |
| OMIDIENT +ortho | +6.322 → +1.133 | −0.478 → −0.132 | −6.056 → −0.845 |
| *Control: PCA(raw foreign views) → X_A* | *−9.197* | | |
| *Control, all samples* | *−3.591* | | |

- **The probe, not the methods, makes R² negative.** The raw-PCA control is worse than the learned codes, in both modes.
- **Magnitudes depend on the number of rows.** Everything improves several-fold from 43/15 to 216/73 rows. Do not compare absolute R² across datasets.
- **OMIDIENT's `X←P ≈ −6.056` (test) is the signature of a near-constant predictor.** Ridge falls back to the train mean, and R² against the test mean is a pure mean-shift penalty. It is identical across three runs because P is effectively constant.
- **Δ rankings that are stable across the two evaluations:** M3 highest among AE-private methods; M1 and M1+VICReg ≤ 0; MOCSS ≈ 0; OMIDIENT family large positive because of the collapsed P. Not stable: M2 (sign flips), M2+OMIDIENT and OMIDIENT (shrink 5–9×).
- "All" mode includes samples the encoders were trained on, so those R² values are optimistic.

---

## 6. Implications for the thesis

- **KIRC (tumor vs normal) cannot rank these methods by clustering.** The metric saturates at one or two data-determined partitions, the minority class is 8 test samples, and raw mRNA beats all encoders. Report it as a stress test / appendix, not as a subtype benchmark.
- **What KIRC does support:** (i) the Δ X R² ordering reproduces the BRCA story for M3 (largest), M1 / M1+VICReg (≤ 0), MOCSS (≈ 0), OMIDIENT (large, from collapsed P); (ii) low `concat(P)` NMI is a poor disentanglement criterion — private codes with NMI 0.003 still separate tumor from normal with AUROC ≈ 1; (iii) own-view probes expose OMIDIENT's collapsed P.
- **Check the BRCA numbers for the same probe design.** BRCA probes run on the 175-row test split (≈ 131 / 44 after the second split), so BRCA's effective probe N is not 875. The thesis multi-seed std partly reflects that.
- **Method 3's low private NMI is not explained by the leak adversary having erased the label.** P still separates the label linearly (AUROC 0.89 / 0.999). Earlier hypothesis that the GRL block strips tumor/normal from P is **not supported**.

---

## 7. Recommended next steps

1. For any KIRC claim, report **all-sample or repeated stratified CV** numbers, not the 58-row split. Report balanced accuracy / AUROC alongside NMI.
2. Add the **raw-data baseline row** (raw mRNA PCA-10) to every KIRC table.
3. Report **standardised or block-balanced** concat embeddings; raw concat is dominated by whichever block has the larger variance.
4. Fix the Ridge probe for both datasets: repeated K-fold on all rows, `RidgeCV` for α, one target space for all views (all PCA or none), and always report the raw-PCA control.
5. Identify the methylation nuisance axis (42 / 16 and 193 / 96 partitions): crosstab against the TCGA tissue source site / plate encoded in the sample barcodes.
6. Optional: retrain M3 with `λ_leak = 0` and check whether `concat(P)` NMI changes.
7. Ask the advisor whether a real KIRC subtype / stage label, or a second cohort with genuine subtypes (`lihc`, `coad` hooks exist), is available.

**Limitations of this analysis:** single seed, loss-best checkpoints only; "all" mode is not held-out for the encoders; the stable/unstable Δ statements compare only two evaluation sets; mechanisms in §4 (methylation inheritance, spectral target) are consistent with the data but not yet tested.
