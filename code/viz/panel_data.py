"""Compact-panel numbers mirrored from docs/README.md (BRCA).

Figs 1–3 use these tables (no checkpoints). Prefer means from multi-seed
rows when the README reports mean ± std; Method 3 / 4 stay single-seed.
"""

from __future__ import annotations

# AE-private compact comparison (README table), incl. Method 3 / 4
AE_PANEL = [
    {
        'label': 'MOCSS',
        'short': 'MOCSS',
        's_nmi': 0.4181,
        'p_nmi': 0.4656,
        'ps_nmi': 0.4607,
        'gap_s_ps': -0.0427,
        'delta_x_r2': 0.0445,
        'x_s_own': 0.4035,
        'x_p_own': 0.4812,
        'x_ps_own': 0.3626,
        'cka': 0.7605,
        'family': 'ae',
    },
    {
        'label': 'M1 + b_m',
        'short': 'M1 + b_m',
        's_nmi': 0.4142,
        'p_nmi': 0.2365,
        'ps_nmi': 0.3234,
        'gap_s_ps': 0.0908,
        'delta_x_r2': -0.0383,
        'x_s_own': 0.2936,
        'x_p_own': 0.4138,
        'x_ps_own': 0.3379,
        'cka': 0.5891,
        'family': 'ae',
    },
    {
        'label': 'VICReg + b_m',
        'short': 'VICReg + b_m',
        's_nmi': 0.4232,
        'p_nmi': 0.2539,
        'ps_nmi': 0.3942,
        'gap_s_ps': 0.0290,
        'delta_x_r2': -0.0610,
        'x_s_own': 0.3467,
        'x_p_own': 0.4267,
        'x_ps_own': 0.3456,
        'cka': 0.7875,
        'family': 'ae',
    },
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.4171,
        'p_nmi': 0.3893,
        'ps_nmi': 0.4338,
        'gap_s_ps': -0.0166,
        'delta_x_r2': 0.0507,
        'x_s_own': 0.3759,
        'x_p_own': 0.4415,
        'x_ps_own': 0.3769,
        'cka': 0.7703,
        'family': 'ae',
    },
    {
        'label': 'M3 spectral',
        'short': 'M3 spectral',
        's_nmi': 0.3968,
        'p_nmi': 0.4323,
        'ps_nmi': 0.4256,
        'gap_s_ps': 0.3968 - 0.4256,
        'delta_x_r2': 0.2602,
        'x_s_own': 0.4059,
        'x_p_own': 0.4071,
        'x_ps_own': 0.3710,
        'cka': 0.5359,
        'family': 'ae',
    },
    {
        'label': 'M4 invariant',
        'short': 'M4 invariant',
        's_nmi': 0.3445,
        'p_nmi': 0.3570,
        'ps_nmi': 0.3682,
        'gap_s_ps': 0.3445 - 0.3682,
        'delta_x_r2': 0.2283,
        'x_s_own': 0.3295,
        'x_p_own': 0.4194,
        'x_ps_own': 0.3398,
        'cka': 0.8234,
        'family': 'ae',
    },
]

# Method 2 / OMIDIENT family (separate comparison table)
OMI_PANEL = [
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.4171,
        'p_nmi': 0.3893,
        'ps_nmi': 0.4338,
        'gap_s_ps': 0.4171 - 0.4338,
        'delta_x_r2': 0.0507,
        'x_s_own': 0.3759,
        'x_p_own': 0.4415,
        'x_ps_own': 0.3769,
        'cka': 0.7703,
        'family': 'omi',
    },
    {
        'label': 'M2 + OMIDIENT P',
        'short': 'M2+OMI P',
        's_nmi': 0.4097,
        'p_nmi': 0.0430,
        'ps_nmi': 0.4089,
        'gap_s_ps': 0.4097 - 0.4089,
        'delta_x_r2': 0.7704,
        'x_s_own': 0.4466,
        'x_p_own': -0.3413,
        'x_ps_own': 0.2582,
        'cka': 0.7232,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (no ortho)',
        'short': 'OMI (no ortho)',
        's_nmi': 0.4262,
        'p_nmi': 0.0390,
        'ps_nmi': 0.4297,
        'gap_s_ps': 0.4262 - 0.4297,
        'delta_x_r2': 1.1137,
        'x_s_own': 0.4270,
        'x_p_own': -0.3416,
        'x_ps_own': 0.2430,
        'cka': 0.7572,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (+ortho)',
        'short': 'OMI (+ortho)',
        's_nmi': 0.4290,
        'p_nmi': 0.0430,
        'ps_nmi': 0.4290,
        'gap_s_ps': 0.0,
        'delta_x_r2': 1.1111,
        'x_s_own': 0.4251,
        'x_p_own': -0.3416,
        'x_ps_own': 0.2440,
        'cka': 0.7525,
        'family': 'omi',
    },
]

# Checkpoints used for UMAP (eval_loss winners + OMIDIENT pair + M3/M4)
UMAP_JOBS = [
    ('mocss', '0.0004_0.0007', 'MOCSS'),
    ('method1', '0.0004_0.0007_a1.5_b0.7_g0.7_p0.5_l1.0', 'M1 + b_m'),
    ('method1_vicreg', '0.0004_0.0007_a0.7_b0.5_v0.1_p1.0_l1.0', 'VICReg + b_m'),
    ('method2', '0.0004_0.0007_r1.5_c0.5_v0.1', 'M2 (AE)'),
    ('method3', '0.0004_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5', 'M3 spectral'),
    ('method4', '0.0004_0.0007_d0.5_a2.0_r1.0_vw0.5_lk0.5_c0.5_v0.1', 'M4 invariant'),
    ('method2_omidient', '0.0004_0.0007_r1.5_c0.5_v0.1_k4', 'M2 + OMIDIENT P'),
    ('omidient', '0.0003_0.0005_4', 'OMIDIENT (no ortho)'),
    ('omidient', '0.0003_0.0005_4_ortho_c2_r1.5_k1_o0.5', 'OMIDIENT (+ortho)'),
]

# Leaderboard CSVs for sweep heatmaps (relative to MULTIOMICS_RESULTS)
SWEEP_SPECS = [
    {
        'name': 'method1',
        'csv': 'models_brca_method1/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'Method 1 + b_m: α vs λ_priv',
    },
    {
        'name': 'method1_vicreg',
        'csv': 'models_brca_method1_vicreg/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'VICReg + b_m: α vs λ_priv',
    },
    {
        'name': 'method2',
        'csv': 'models_brca_method2/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'Method 2: λ_rec vs λ_ctr',
    },
    {
        'name': 'method3',
        'csv': 'models_brca_method3/leaderboard.csv',
        'x': 'lambda_spec',
        'y': 'lambda_res',
        'filter_priv': False,
        'title': 'Method 3 spectral: λ_spec vs λ_res',
    },
    {
        'name': 'method4',
        'csv': 'models_brca_method4/leaderboard.csv',
        'x': 'lambda_dec',
        'y': 'lambda_agree',
        'filter_priv': False,
        'title': 'Method 4 invariant: λ_dec vs λ_agree',
    },
    {
        'name': 'method2_omidient',
        'csv': 'models_brca_method2_omidient/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'Method 2 + OMIDIENT P: λ_rec vs λ_ctr',
    },
    {
        'name': 'omidient_ortho',
        'csv': 'models_brca_ProdGammaDirVae/leaderboard_ortho.csv',
        'x': 'lambda_ctr',
        'y': 'lambda_ortho',
        'filter_priv': False,
        'title': 'OMIDIENT + L_ortho: λ_ctr vs λ_ortho',
    },
]

# ---------------------------------------------------------------------------
# KIRC (single-seed seed-21 loss winners from docs/README_kirc.md).
# Ridge R² = PCA-on-Y (≤50 comps when width>512); see results/kirc_ridge_reeval.json.
# ---------------------------------------------------------------------------

AE_PANEL_KIRC = [
    {
        'label': 'MOCSS',
        'short': 'MOCSS',
        's_nmi': 0.2703,
        'p_nmi': 0.4574,
        'ps_nmi': 0.4241,
        'gap_s_ps': 0.2703 - 0.4241,
        'delta_x_r2': -0.4171,
        'x_s_own': -4.5030,
        'x_p_own': -4.5062,
        'x_ps_own': -7.8793,
        'cka': 0.7688,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M1 + b_m',
        'short': 'M1 + b_m',
        's_nmi': 0.1670,
        'p_nmi': 0.5397,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.1670 - 0.5397,
        'delta_x_r2': 5.2667,
        'x_s_own': -3.0302,
        'x_p_own': -5.7540,
        'x_ps_own': -9.3258,
        'cka': 0.5163,
        'probe_subtype': 0.9556,
        'family': 'ae',
    },
    {
        'label': 'VICReg + b_m',
        'short': 'VICReg + b_m',
        's_nmi': 0.4241,
        'p_nmi': 0.4574,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.4241 - 0.5397,
        'delta_x_r2': -7.1211,
        'x_s_own': -4.4135,
        'x_p_own': -1.5296,
        'x_ps_own': -6.3479,
        'cka': 0.7019,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.2286,
        'p_nmi': 0.5916,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.2286 - 0.5397,
        'delta_x_r2': 2.1092,
        'x_s_own': -4.0204,
        'x_p_own': -5.0438,
        'x_ps_own': -8.0652,
        'cka': 0.6499,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M3 spectral',
        'short': 'M3 spectral',
        's_nmi': 0.3236,
        'p_nmi': 0.0373,
        'ps_nmi': 0.0373,
        'gap_s_ps': 0.3236 - 0.0373,
        'delta_x_r2': -5.5359,
        'x_s_own': -3.6087,
        'x_p_own': -2.2043,
        'x_ps_own': -6.1630,
        'cka': 0.2003,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
]

OMI_PANEL_KIRC = [
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.2286,
        'p_nmi': 0.5916,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.2286 - 0.5397,
        'delta_x_r2': 2.1092,
        'x_s_own': -4.0204,
        'x_p_own': -5.0438,
        'x_ps_own': -8.0652,
        'cka': 0.6499,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'M2 + OMIDIENT P',
        'short': 'M2+OMI P',
        's_nmi': 0.2286,
        'p_nmi': 0.0049,
        'ps_nmi': 0.2286,
        'gap_s_ps': 0.0,
        'delta_x_r2': 9.2089,
        'x_s_own': -4.5302,
        'x_p_own': -16.5603,
        'x_ps_own': -22.8330,
        'cka': 0.5428,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (no ortho)',
        'short': 'OMI (no ortho)',
        's_nmi': 0.4956,
        'p_nmi': 0.0173,
        'ps_nmi': 0.4956,
        'gap_s_ps': 0.0,
        'delta_x_r2': 19.2926,
        'x_s_own': -0.5494,
        'x_p_own': -16.2954,
        'x_ps_own': -20.3786,
        'cka': 0.6860,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (+ortho)',
        'short': 'OMI (+ortho)',
        's_nmi': 0.4241,
        'p_nmi': 0.0173,
        'ps_nmi': 0.4241,
        'gap_s_ps': 0.0,
        'delta_x_r2': 19.1091,
        'x_s_own': -0.5528,
        'x_p_own': -16.2955,
        'x_ps_own': -20.4081,
        'cka': 0.5768,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
]

UMAP_JOBS_KIRC = [
    ('mocss', '0.0002_0.0007', 'MOCSS'),
    ('method1', '0.0002_0.0007_a1.5_b0.7_g1.0_p1.0_l1.0', 'M1 + b_m'),
    ('method1_vicreg', '0.0002_0.0007_a1.0_b0.5_v1.0_p1.0_l1.0', 'VICReg + b_m'),
    ('method2', '0.0002_0.0007_r1.0_c0.7_v0.5', 'M2 (AE)'),
    ('method3', '0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5', 'M3 spectral'),
    ('method2_omidient', '0.0002_0.0007_r1.5_c0.5_v1.0_k4', 'M2 + OMIDIENT P'),
    ('omidient', '0.0003_0.0005_4_c2_r1.5_k1', 'OMIDIENT (no ortho)'),
    ('omidient', '0.0003_0.0005_4_ortho_c2_r1.5_k0.5_o0.5', 'OMIDIENT (+ortho)'),
]

SWEEP_SPECS_KIRC = [
    {
        'name': 'method1',
        'csv': 'models_kirc_method1/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'KIRC Method 1 + b_m: α vs λ_priv',
    },
    {
        'name': 'method1_vicreg',
        'csv': 'models_kirc_method1_vicreg/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'KIRC VICReg + b_m: α vs λ_priv',
    },
    {
        'name': 'method2',
        'csv': 'models_kirc_method2/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'KIRC Method 2: λ_rec vs λ_ctr',
    },
    {
        'name': 'method3',
        'csv': 'models_kirc_method3/leaderboard.csv',
        'x': 'lambda_spec',
        'y': 'lambda_res',
        'filter_priv': False,
        'title': 'KIRC Method 3 spectral: λ_spec vs λ_res',
    },
    {
        'name': 'method2_omidient',
        'csv': 'models_kirc_method2_omidient/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'KIRC Method 2 + OMIDIENT P: λ_rec vs λ_ctr',
    },
    {
        'name': 'omidient_ortho',
        'csv': 'models_kirc_ProdGammaDirVae/leaderboard_ortho.csv',
        'x': 'lambda_ctr',
        'y': 'lambda_ortho',
        'filter_priv': False,
        'title': 'KIRC OMIDIENT + L_ortho: λ_ctr vs λ_ortho',
    },
]


SWEEP_SPECS_KIRC_FILT = [
    {
        'name': 'method1',
        'csv': 'models_kirc_filt_method1/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'KIRC-filt Method 1 + b_m: α vs λ_priv',
    },
    {
        'name': 'method1_vicreg',
        'csv': 'models_kirc_filt_method1_vicreg/leaderboard.csv',
        'x': 'alpha',
        'y': 'lambda_priv',
        'filter_priv': True,
        'title': 'KIRC-filt VICReg + b_m: α vs λ_priv',
    },
    {
        'name': 'method2',
        'csv': 'models_kirc_filt_method2/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'KIRC-filt Method 2: λ_rec vs λ_ctr',
    },
    {
        'name': 'method3',
        'csv': 'models_kirc_filt_method3/leaderboard.csv',
        'x': 'lambda_spec',
        'y': 'lambda_res',
        'filter_priv': False,
        'title': 'KIRC-filt Method 3 spectral: λ_spec vs λ_res',
    },
    {
        'name': 'method2_omidient',
        'csv': 'models_kirc_filt_method2_omidient/leaderboard.csv',
        'x': 'lambda_rec',
        'y': 'lambda_ctr',
        'filter_priv': False,
        'title': 'KIRC-filt Method 2 + OMIDIENT P: λ_rec vs λ_ctr',
    },
    {
        'name': 'omidient_ortho',
        'csv': 'models_kirc_filt_ProdGammaDirVae/leaderboard_ortho.csv',
        'x': 'lambda_ctr',
        'y': 'lambda_ortho',
        'filter_priv': False,
        'title': 'KIRC-filt OMIDIENT + L_ortho: λ_ctr vs λ_ortho',
    },
]


def _best_config(results_root, subdir, json_name):
    import json
    import os

    path = os.path.join(results_root, subdir, json_name)
    if not os.path.isfile(path):
        return None
    return json.load(open(path)).get('config')


def _umap_jobs_kirc_filt(results_root=None):
    """Resolve UMAP jobs from best_config*.json after filtered sweeps finish."""
    import os

    if results_root is None:
        results_root = os.environ.get(
            'MULTIOMICS_RESULTS',
            os.path.join(os.path.dirname(__file__), '..', '..', 'results'),
        )
    jobs = []
    mocss_cfg = '0.0002_0.0007'
    jobs.append(('mocss', mocss_cfg, 'MOCSS'))
    mapping = [
        ('method1', 'models_kirc_filt_method1', 'best_config.json', 'M1 + b_m'),
        ('method1_vicreg', 'models_kirc_filt_method1_vicreg', 'best_config.json', 'VICReg + b_m'),
        ('method2', 'models_kirc_filt_method2', 'best_config.json', 'M2 (AE)'),
        ('method3', 'models_kirc_filt_method3', 'best_config.json', 'M3 spectral'),
        ('method2_omidient', 'models_kirc_filt_method2_omidient', 'best_config.json', 'M2 + OMIDIENT P'),
        ('omidient', 'models_kirc_filt_ProdGammaDirVae', 'best_config_default.json', 'OMIDIENT (no ortho)'),
        ('omidient', 'models_kirc_filt_ProdGammaDirVae', 'best_config_ortho.json', 'OMIDIENT (+ortho)'),
    ]
    for method, sub, jname, label in mapping:
        cfg = _best_config(results_root, sub, jname)
        if cfg:
            jobs.append((method, cfg, label))
    return jobs


def get_ae_panel(disease='brca'):
    if disease == 'kirc':
        return AE_PANEL_KIRC
    if disease == 'kirc_filt':
        # Fill from docs/README_kirc_filt.md numbers after runs; empty → plots skip.
        return AE_PANEL_KIRC_FILT
    return AE_PANEL


def get_omi_panel(disease='brca'):
    if disease == 'kirc':
        return OMI_PANEL_KIRC
    if disease == 'kirc_filt':
        return OMI_PANEL_KIRC_FILT
    return OMI_PANEL


def get_umap_jobs(disease='brca'):
    if disease == 'kirc':
        return UMAP_JOBS_KIRC
    if disease == 'kirc_filt':
        return _umap_jobs_kirc_filt()
    return UMAP_JOBS


def get_sweep_specs(disease='brca'):
    if disease == 'kirc':
        return SWEEP_SPECS_KIRC
    if disease == 'kirc_filt':
        return SWEEP_SPECS_KIRC_FILT
    return SWEEP_SPECS


AE_PANEL_KIRC_FILT = [
    {
        'label': 'MOCSS',
        'short': 'MOCSS',
        's_nmi': 0.5397,
        'p_nmi': 0.5397,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.0,
        'delta_x_r2': -0.2126,
        'x_s_own': -3.1374,
        'x_p_own': -2.9486,
        'x_ps_own': -4.2477,
        'cka': 0.6559,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M1 + b_m',
        'short': 'M1 + b_m',
        's_nmi': 0.5397,
        'p_nmi': 0.0211,
        'ps_nmi': 0.0211,
        'gap_s_ps': 0.5397 - 0.0211,
        'delta_x_r2': 0.1381,
        'x_s_own': -3.2339,
        'x_p_own': -2.4927,
        'x_ps_own': -4.4348,
        'cka': 0.6642,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'VICReg + b_m',
        'short': 'VICReg + b_m',
        's_nmi': 0.5397,
        'p_nmi': 0.0211,
        'ps_nmi': 0.0211,
        'gap_s_ps': 0.5397 - 0.0211,
        'delta_x_r2': -0.3323,
        'x_s_own': -2.9274,
        'x_p_own': -2.0354,
        'x_ps_own': -3.9633,
        'cka': 0.7756,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.5397,
        'p_nmi': 0.5397,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.0,
        'delta_x_r2': 0.3575,
        'x_s_own': -2.0841,
        'x_p_own': -1.6947,
        'x_ps_own': -2.6961,
        'cka': 0.6907,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
    {
        'label': 'M3 spectral',
        'short': 'M3 spectral',
        's_nmi': 0.4956,
        'p_nmi': 0.0211,
        'ps_nmi': 0.0211,
        'gap_s_ps': 0.4956 - 0.0211,
        'delta_x_r2': 2.2400,
        'x_s_own': -1.6408,
        'x_p_own': -2.3922,
        'x_ps_own': -3.4832,
        'cka': 0.4497,
        'probe_subtype': 1.0,
        'family': 'ae',
    },
]

OMI_PANEL_KIRC_FILT = [
    {
        'label': 'M2 (AE)',
        'short': 'M2 (AE)',
        's_nmi': 0.5397,
        'p_nmi': 0.5397,
        'ps_nmi': 0.5397,
        'gap_s_ps': 0.0,
        'delta_x_r2': 0.3575,
        'x_s_own': -2.0841,
        'x_p_own': -1.6947,
        'x_ps_own': -2.6961,
        'cka': 0.6907,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'M2 + OMIDIENT P',
        'short': 'M2+OMI P',
        's_nmi': 0.4574,
        'p_nmi': 0.0173,
        'ps_nmi': 0.4574,
        'gap_s_ps': 0.0,
        'delta_x_r2': 2.3548,
        'x_s_own': -2.6056,
        'x_p_own': -6.0548,
        'x_ps_own': -7.2025,
        'cka': 0.6750,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (no ortho)',
        'short': 'OMI (no ortho)',
        's_nmi': 0.2415,
        'p_nmi': 0.0007,
        'ps_nmi': 0.2415,
        'gap_s_ps': 0.0,
        'delta_x_r2': 5.8795,
        'x_s_own': -0.6336,
        'x_p_own': -6.0557,
        'x_ps_own': -8.9365,
        'cka': 0.5408,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
    {
        'label': 'OMIDIENT (+ortho)',
        'short': 'OMI (+ortho)',
        's_nmi': 0.2865,
        'p_nmi': 0.0007,
        'ps_nmi': 0.2865,
        'gap_s_ps': 0.0,
        'delta_x_r2': 6.3217,
        'x_s_own': -0.4780,
        'x_p_own': -6.0556,
        'x_ps_own': -8.6359,
        'cka': 0.5576,
        'probe_subtype': 1.0,
        'family': 'omi',
    },
]
