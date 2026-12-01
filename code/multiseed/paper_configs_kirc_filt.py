"""Filtered-KIRC top sweep configs for multi-seed (30) retrain.

Source: docs/README_kirc_filt.md Top-10 / Top-5 by eval_loss (single-seed 21).
Only the training seed changes; data split stays random_state=1.
"""

from __future__ import annotations

from multiomics.code.multiseed.paper_configs import (
    COMPACT_KEYS,
    DETAIL_KEYS,
    SEEDS_30,
    SUMMARY_KEYS,
)

DISEASE = 'kirc_filt'
LR = 0.0002
WD = 0.0007
OMI_LR = 0.0003
OMI_WD = 0.0005


def _run(rid, method, label, base_config, results_subdir, hparams, tables=None):
    return {
        'id': rid,
        'method': method,
        'label': label,
        'base_config': base_config,
        'results_subdir': results_subdir,
        'disease': DISEASE,
        'n_clusters': 2,
        'tables': tables or ['compact', 'summary', 'detail'],
        'hparams': hparams,
    }


def _m1(rank, cfg, alpha, beta, gamma, p):
    return _run(
        'method1_r{:02d}'.format(rank),
        'method1',
        'M1 top{} ({})'.format(rank, cfg),
        cfg,
        'models_kirc_filt_method1',
        {
            'lr': LR,
            'weight_decay': WD,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'lambda_priv': p,
            'lambda_ctr': 1.0,
        },
    )


def _m1v(rank, cfg, alpha, beta, v, p):
    return _run(
        'method1_vicreg_r{:02d}'.format(rank),
        'method1_vicreg',
        'M1-VICReg top{} ({})'.format(rank, cfg),
        cfg,
        'models_kirc_filt_method1_vicreg',
        {
            'lr': LR,
            'weight_decay': WD,
            'alpha': alpha,
            'beta': beta,
            'lambda_vic': v,
            'lambda_priv': p,
            'lambda_ctr': 1.0,
        },
    )


def _m2(rank, cfg, r, c, v):
    return _run(
        'method2_r{:02d}'.format(rank),
        'method2',
        'M2 top{} ({})'.format(rank, cfg),
        cfg,
        'models_kirc_filt_method2',
        {
            'lr': LR,
            'weight_decay': WD,
            'lambda_rec': r,
            'lambda_ctr': c,
            'lambda_vic': v,
        },
    )


def _m3(rank, cfg, s, r, c=0.0):
    return _run(
        'method3_r{:02d}'.format(rank),
        'method3',
        'M3 top{} ({})'.format(rank, cfg),
        cfg,
        'models_kirc_filt_method3',
        {
            'lr': LR,
            'weight_decay': WD,
            'lambda_spec': s,
            'lambda_res': r,
            'lambda_ctr': c,
            'lambda_vic': 0.1,
            'lambda_view': 0.5,
            'lambda_leak': 0.5,
        },
    )


def _m2omi(rank, cfg, r, c, v):
    return _run(
        'method2_omidient_r{:02d}'.format(rank),
        'method2_omidient',
        'M2+OMI top{} ({})'.format(rank, cfg),
        cfg,
        'models_kirc_filt_method2_omidient',
        {
            'lr': LR,
            'weight_decay': WD,
            'lambda_rec': r,
            'lambda_ctr': c,
            'lambda_vic': v,
            'k_groups': 4,
        },
    )


def _omi(rank, cfg, ctr, recon, kl, ortho=None):
    use_o = ortho is not None
    rid = 'omidient_ortho_r{:02d}'.format(rank) if use_o else 'omidient_r{:02d}'.format(rank)
    label = ('OMI+ortho top{}' if use_o else 'OMI top{}').format(rank)
    hp = {
        'lr': OMI_LR,
        'weight_decay': OMI_WD,
        'k_groups': 4,
        'use_orthogonal': use_o,
        'lambda_ctr': ctr,
        'lambda_recon': recon,
        'lambda_kl': kl,
        'lambda_ortho': 0.5 if ortho is None else ortho,
    }
    return _run(
        rid,
        'omidient',
        '{} ({})'.format(label, cfg),
        cfg,
        'models_kirc_filt_ProdGammaDirVae',
        hp,
    )


# Top-10 / Top-5 from README_kirc_filt.md (eval_loss order)
KIRC_FILT_RUNS = [
    _run(
        'mocss',
        'mocss',
        'MOCSS (AE)',
        '0.0002_0.0007',
        'models_kirc_filt_ae',
        {'lr': LR, 'weight_decay': WD},
    ),
    # Method 1
    _m1(1, '0.0002_0.0007_a0.7_b0.5_g1.5_p1.0_l1.0', 0.7, 0.5, 1.5, 1.0),
    _m1(2, '0.0002_0.0007_a1.5_b0.5_g1.5_p1.0_l1.0', 1.5, 0.5, 1.5, 1.0),
    _m1(3, '0.0002_0.0007_a1.0_b0.5_g1.5_p1.0_l1.0', 1.0, 0.5, 1.5, 1.0),
    _m1(4, '0.0002_0.0007_a1.0_b0.5_g0.7_p1.0_l1.0', 1.0, 0.5, 0.7, 1.0),
    _m1(5, '0.0002_0.0007_a0.3_b0.7_g0.7_p1.0_l1.0', 0.3, 0.7, 0.7, 1.0),
    _m1(6, '0.0002_0.0007_a0.7_b0.7_g1.0_p1.0_l1.0', 0.7, 0.7, 1.0, 1.0),
    _m1(7, '0.0002_0.0007_a1.0_b0.7_g1.5_p1.0_l1.0', 1.0, 0.7, 1.5, 1.0),
    _m1(8, '0.0002_0.0007_a0.3_b0.5_g0.7_p1.0_l1.0', 0.3, 0.5, 0.7, 1.0),
    _m1(9, '0.0002_0.0007_a1.0_b0.7_g0.7_p1.0_l1.0', 1.0, 0.7, 0.7, 1.0),
    _m1(10, '0.0002_0.0007_a1.5_b0.5_g0.7_p1.0_l1.0', 1.5, 0.5, 0.7, 1.0),
    # Method 1 VICReg
    _m1v(1, '0.0002_0.0007_a0.5_b0.5_v0.1_p1.0_l1.0', 0.5, 0.5, 0.1, 1.0),
    _m1v(2, '0.0002_0.0007_a0.3_b0.5_v0.1_p1.0_l1.0', 0.3, 0.5, 0.1, 1.0),
    _m1v(3, '0.0002_0.0007_a1.5_b0.5_v0.1_p1.0_l1.0', 1.5, 0.5, 0.1, 1.0),
    _m1v(4, '0.0002_0.0007_a0.7_b0.5_v0.1_p1.0_l1.0', 0.7, 0.5, 0.1, 1.0),
    _m1v(5, '0.0002_0.0007_a0.7_b0.5_v0.1_p0.5_l1.0', 0.7, 0.5, 0.1, 0.5),
    _m1v(6, '0.0002_0.0007_a1.5_b0.5_v0.5_p1.0_l1.0', 1.5, 0.5, 0.5, 1.0),
    _m1v(7, '0.0002_0.0007_a1.5_b0.7_v0.1_p1.0_l1.0', 1.5, 0.7, 0.1, 1.0),
    _m1v(8, '0.0002_0.0007_a1.5_b0.5_v0.1_p0.5_l1.0', 1.5, 0.5, 0.1, 0.5),
    _m1v(9, '0.0002_0.0007_a1.0_b0.5_v0.1_p1.0_l1.0', 1.0, 0.5, 0.1, 1.0),
    _m1v(10, '0.0002_0.0007_a0.5_b0.7_v0.1_p1.0_l1.0', 0.5, 0.7, 0.1, 1.0),
    # Method 2
    _m2(1, '0.0002_0.0007_r0.3_c2.0_v0.1', 0.3, 2.0, 0.1),
    _m2(2, '0.0002_0.0007_r0.5_c2.0_v0.1', 0.5, 2.0, 0.1),
    _m2(3, '0.0002_0.0007_r0.3_c1.5_v0.1', 0.3, 1.5, 0.1),
    _m2(4, '0.0002_0.0007_r0.5_c1.5_v0.1', 0.5, 1.5, 0.1),
    _m2(5, '0.0002_0.0007_r0.7_c2.0_v0.1', 0.7, 2.0, 0.1),
    _m2(6, '0.0002_0.0007_r0.7_c1.5_v0.1', 0.7, 1.5, 0.1),
    _m2(7, '0.0002_0.0007_r0.5_c1.0_v0.1', 0.5, 1.0, 0.1),
    _m2(8, '0.0002_0.0007_r0.7_c1.0_v0.1', 0.7, 1.0, 0.1),
    _m2(9, '0.0002_0.0007_r1.0_c2.0_v0.1', 1.0, 2.0, 0.1),
    _m2(10, '0.0002_0.0007_r1.0_c1.5_v0.1', 1.0, 1.5, 0.1),
    # Method 3
    _m3(1, '0.0002_0.0007_s2.0_r1.0_c0.0_v0.1_vw0.5_lk0.5', 2.0, 1.0),
    _m3(2, '0.0002_0.0007_s1.5_r1.0_c0.0_v0.1_vw0.5_lk0.5', 1.5, 1.0),
    _m3(3, '0.0002_0.0007_s1.0_r1.0_c0.0_v0.1_vw0.5_lk0.5', 1.0, 1.0),
    _m3(4, '0.0002_0.0007_s2.0_r0.5_c0.0_v0.1_vw0.5_lk0.5', 2.0, 0.5),
    _m3(5, '0.0002_0.0007_s1.5_r0.5_c0.0_v0.1_vw0.5_lk0.5', 1.5, 0.5),
    _m3(6, '0.0002_0.0007_s1.0_r0.5_c0.0_v0.1_vw0.5_lk0.5', 1.0, 0.5),
    _m3(7, '0.0002_0.0007_s0.5_r1.0_c0.0_v0.1_vw0.5_lk0.5', 0.5, 1.0),
    _m3(8, '0.0002_0.0007_s1.0_r0.3_c0.0_v0.1_vw0.5_lk0.5', 1.0, 0.3),
    _m3(9, '0.0002_0.0007_s2.0_r0.3_c0.0_v0.1_vw0.5_lk0.5', 2.0, 0.3),
    _m3(10, '0.0002_0.0007_s0.5_r0.5_c0.0_v0.1_vw0.5_lk0.5', 0.5, 0.5),
    # Method 2 + OMIDIENT
    _m2omi(1, '0.0002_0.0007_r0.3_c0.5_v0.1_k4', 0.3, 0.5, 0.1),
    _m2omi(2, '0.0002_0.0007_r0.7_c1.0_v1.0_k4', 0.7, 1.0, 1.0),
    _m2omi(3, '0.0002_0.0007_r0.3_c1.0_v1.0_k4', 0.3, 1.0, 1.0),
    _m2omi(4, '0.0002_0.0007_r0.7_c2.0_v1.0_k4', 0.7, 2.0, 1.0),
    _m2omi(5, '0.0002_0.0007_r0.7_c0.5_v1.0_k4', 0.7, 0.5, 1.0),
    _m2omi(6, '0.0002_0.0007_r0.7_c1.0_v0.1_k4', 0.7, 1.0, 0.1),
    _m2omi(7, '0.0002_0.0007_r1.5_c1.0_v1.0_k4', 1.5, 1.0, 1.0),
    _m2omi(8, '0.0002_0.0007_r1.5_c2.0_v0.1_k4', 1.5, 2.0, 0.1),
    _m2omi(9, '0.0002_0.0007_r1.5_c2.0_v1.0_k4', 1.5, 2.0, 1.0),
    _m2omi(10, '0.0002_0.0007_r0.7_c0.5_v0.1_k4', 0.7, 0.5, 0.1),
    # OMIDIENT no-ortho top-5
    _omi(1, '0.0003_0.0005_4_c1_r1.5_k2', 1.0, 1.5, 2.0),
    _omi(2, '0.0003_0.0005_4_c1_r1.5_k1', 1.0, 1.5, 1.0),
    _omi(3, '0.0003_0.0005_4_c1_r1.5_k0.5', 1.0, 1.5, 0.5),
    _omi(4, '0.0003_0.0005_4_c0.5_r0.7_k2', 0.5, 0.7, 2.0),
    _omi(5, '0.0003_0.0005_4_c0.5_r0.7_k1', 0.5, 0.7, 1.0),
    # OMIDIENT +ortho top-5
    _omi(1, '0.0003_0.0005_4_ortho_c1_r1.5_k2_o0.5', 1.0, 1.5, 2.0, ortho=0.5),
    _omi(2, '0.0003_0.0005_4_ortho_c1_r1.5_k1_o0.5', 1.0, 1.5, 1.0, ortho=0.5),
    _omi(3, '0.0003_0.0005_4_ortho_c1_r1.5_k0.5_o0.5', 1.0, 1.5, 0.5, ortho=0.5),
    _omi(4, '0.0003_0.0005_4_ortho_c1_r1.5_k2_o1', 1.0, 1.5, 2.0, ortho=1.0),
    _omi(5, '0.0003_0.0005_4_ortho_c1_r1.5_k1_o1', 1.0, 1.5, 1.0, ortho=1.0),
]


def get_run(run_id: str) -> dict:
    for run in KIRC_FILT_RUNS:
        if run['id'] == run_id:
            return run
    raise KeyError('Unknown kirc_filt run id: {}'.format(run_id))


def list_run_ids():
    return [r['id'] for r in KIRC_FILT_RUNS]


# Family shortcuts for SLURM RUNS=...
FAMILY_RUN_IDS = {
    'mocss': ['mocss'],
    'method1': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('method1_r')],
    'method1_vicreg': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('method1_vicreg_')],
    'method2': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('method2_r')],
    'method3': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('method3_')],
    'method2_omidient': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('method2_omidient_')],
    'omidient': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('omidient_r')],
    'omidient_ortho': [r['id'] for r in KIRC_FILT_RUNS if r['id'].startswith('omidient_ortho_')],
}
