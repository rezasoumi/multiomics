# Filtered KIRC results (BRCA-matched feature selection)

**Disease key:** `kirc_filt`  
**Data:** `data/KIRC/data_filtered/` (gene/meth **top-1000**, miRNA **top-503** by variance — BRCA-matched widths). Labels: `data/KIRC/label.csv` (same as raw).  
**Rebuild:** `python -u code/prepare_kirc_filtered.py` (needs raw `data/KIRC/data/`).  
**Raw KIRC stress-test:** [`README_kirc.md`](./README_kirc.md) (≈58k / 23k / 1.9k).  
**BRCA counterpart:** [`README.md`](./README.md).

| View | Raw KIRC | Filtered (`kirc_filt`) | BRCA |
| ---- | -------: | ---------------------: | ---: |
| mRNA | ~58315 | **1000** | 1000 |
| methylation | ~22928 | **1000** | 1000 |
| miRNA | ~1879 | **503** | 503 |
| samples / classes | 289 / 2 | 289 / 2 | 875 / 5 |

**Single-seed sweeps:** seed 21, split `random_state=1`. Optimizer defaults match raw KIRC / MOCSS-kirc (`lr=2e-4`, `wd=7e-4`) for Methods 1–3 / M2+OMI; OMIDIENT keeps `lr=3e-4`, `wd=5e-4`, `K=4`.

**Ranking:** same as BRCA/raw KIRC (label-free core validation loss).

Results dirs (do **not** overwrite raw `models_kirc_*`):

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

## Triton: submit order

```bash
cd $REPO   # githubmultiomics/multiomics after git pull
bash setup_kirc_filt_data.sh

mkdir -p logs
sbatch run_mocss_kirc_filt.slurm
sbatch run_method1_kirc_filt.slurm
sbatch run_method1_vicreg_kirc_filt.slurm
sbatch run_method2_kirc_filt.slurm
sbatch run_method3_kirc_filt.slurm
sbatch run_method2_omidient_kirc_filt.slurm
sbatch run_omidient_kirc_filt.slurm
sbatch run_omidient_ortho_kirc_filt.slurm

# after all training jobs finish:
sbatch run_reeval_kirc_filt_ridge.slurm
sbatch run_viz_kirc_filt.slurm
```

Fill tables below from leaderboards / `metrics_shared_rep.json` / `results/kirc_filt_ridge_reeval.json`, then update `code/viz/panel_data.py` (`AE_PANEL_KIRC_FILT` / `OMI_PANEL_KIRC_FILT`) and re-run viz for figs 1–4.

## Compact comparison (to fill)

| Config | mean(S) NMI | concat(P) NMI | concat(P,S) NMI | gap S−PS | Δ X R² | X←S own | X←P own | X←[P;S] own | CKA |
| ------ | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOCSS | | | | | | | | | |
| M1 + b_m | | | | | | | | | |
| VICReg + b_m | | | | | | | | | |
| M2 (AE) | | | | | | | | | |
| M3 spectral | | | | | | | | | |
| M2 + OMIDIENT P | | | | | | | | | |
| OMIDIENT (no ortho) | | | | | | | | | |
| OMIDIENT (+ortho) | | | | | | | | | |

## Notes

- Filtered widths make Ridge ΔX / own-view **comparable to BRCA** without the raw-KIRC PCA-on-Y emergency path (PCA still applies only if width > trigger).
- Keep raw KIRC appendix for why absolute \(R^2\) / residual private break at ~58k-d.
