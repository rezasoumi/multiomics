"""Re-evaluate Ridge probes for filtered KIRC (disease=kirc_filt) loss winners.

Reads best_config*.json under results/models_kirc_filt_* (no hardcoded configs).
Does NOT retrain.

Usage:
  cd code/method1_predictability
  python -m multiomics.code.reeval_kirc_filt_ridge
"""

from __future__ import annotations

import argparse
import json
import os

DISEASE = 'kirc_filt'

# Method family → (evaluate pkg, results subdir, best_json name, omidient flag)
FAMILIES = [
    {
        'id': 'mocss',
        'label': 'MOCSS (AE)',
        'pkg': 'ae',
        'results_subdir': 'models_kirc_filt_ae',
        'best_json': None,  # fixed published lr/wd folder
        'config_fallback': '0.0002_0.0007',
    },
    {
        'id': 'method1',
        'label': 'Method 1 + b_m',
        'pkg': 'method1_predictability',
        'results_subdir': 'models_kirc_filt_method1',
        'best_json': 'best_config.json',
    },
    {
        'id': 'method1_vicreg',
        'label': 'Method 1 VICReg + b_m',
        'pkg': 'method1_vicreg_ablation',
        'results_subdir': 'models_kirc_filt_method1_vicreg',
        'best_json': 'best_config.json',
    },
    {
        'id': 'method2',
        'label': 'Method 2 (AE)',
        'pkg': 'method2_joint_vicreg',
        'results_subdir': 'models_kirc_filt_method2',
        'best_json': 'best_config.json',
    },
    {
        'id': 'method3',
        'label': 'Method 3 spectral',
        'pkg': 'method3_spectral_graph',
        'results_subdir': 'models_kirc_filt_method3',
        'best_json': 'best_config.json',
    },
    {
        'id': 'method2_omidient',
        'label': 'Method 2 + OMIDIENT P',
        'pkg': 'method2_omidient_private',
        'results_subdir': 'models_kirc_filt_method2_omidient',
        'best_json': 'best_config.json',
    },
    {
        'id': 'omidient_reported',
        'label': 'OMIDIENT (no ortho)',
        'pkg': 'prod_gamma_dirvae',
        'results_subdir': 'models_kirc_filt_ProdGammaDirVae',
        'best_json': 'best_config_default.json',
        'omidient': True,
    },
    {
        'id': 'omidient_ortho',
        'label': 'OMIDIENT (+ortho)',
        'pkg': 'prod_gamma_dirvae',
        'results_subdir': 'models_kirc_filt_ProdGammaDirVae',
        'best_json': 'best_config_ortho.json',
        'omidient': True,
    },
]

RIDGE_KEYS = [
    'probe_XA_from_S_other_r2',
    'probe_XA_from_P_other_r2',
    'probe_XA_S_minus_P_r2',
    'probe_Xm_from_S_own_r2',
    'probe_Xm_from_P_own_r2',
    'probe_Xm_from_PS_own_r2',
]


def _repo_root():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, '..'))


def _repo_results_root():
    return os.path.join(_repo_root(), 'results')


def _ensure_loading_data_cwd():
    target = os.path.join(_repo_root(), 'code', 'method1_predictability')
    data_probe = os.path.join(_repo_root(), 'data', 'KIRC', 'data_filtered', 'gene1.csv')
    if not os.path.isfile(data_probe):
        raise FileNotFoundError(
            'Filtered KIRC missing at {}. Run setup_kirc_filt_data.sh / prepare_kirc_filtered.py.'.format(
                data_probe
            )
        )
    os.chdir(target)
    print('cwd for load_data:', os.getcwd())


def _resolve_config(fam):
    parent = os.path.join(_repo_results_root(), fam['results_subdir'])
    if fam.get('best_json'):
        path = os.path.join(parent, fam['best_json'])
        if not os.path.isfile(path):
            raise FileNotFoundError('Missing {}: train this family first'.format(path))
        return json.load(open(path))['config']
    cfg = fam.get('config_fallback')
    if not cfg:
        raise ValueError('No config for {}'.format(fam['id']))
    return cfg


def _evaluate(fam, config):
    config_dir = os.path.join(_repo_results_root(), fam['results_subdir'], config)
    model_path = os.path.join(config_dir, 'model_{}'.format(DISEASE))
    if not os.path.isfile(model_path):
        raise FileNotFoundError('Missing checkpoint: {}'.format(model_path))

    if fam.get('omidient'):
        from multiomics.code.prod_gamma_dirvae.evaluate import evaluate_config

        metrics = evaluate_config(DISEASE, config_dir, config, plot=False)
    else:
        mod = __import__(
            'multiomics.code.{}.evaluate'.format(fam['pkg']),
            fromlist=['evaluate_config'],
        )
        metrics = mod.evaluate_config(DISEASE, config_dir, plot=False)
    return config_dir, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description='Re-eval kirc_filt tops for Ridge probes')
    parser.add_argument('--runs', type=str, default='all', help='Comma-separated ids or all')
    parser.add_argument('--out', type=str, default='', help='JSON summary path')
    args = parser.parse_args(argv)

    _ensure_loading_data_cwd()

    if args.runs.strip().lower() in ('all', '*'):
        selected = FAMILIES
    else:
        want = {p.strip() for p in args.runs.split(',') if p.strip()}
        selected = [r for r in FAMILIES if r['id'] in want]
        missing = want - {r['id'] for r in selected}
        if missing:
            raise SystemExit('Unknown run id(s): {}'.format(sorted(missing)))

    out_path = args.out.strip() or os.path.join(_repo_results_root(), 'kirc_filt_ridge_reeval.json')
    summary = {
        'disease': DISEASE,
        'note': 'Filtered KIRC; Ridge PCA-on-Y when width>512',
        'runs': {},
    }

    import multiomics.code.shared_rep_metrics as srm

    print(
        'Ridge fix: PCA→≤{} comps when Y width > {}'.format(
            srm.RIDGE_Y_PCA_DIM, srm.RIDGE_Y_PCA_TRIGGER
        )
    )
    print('Evaluating {} famil(y/ies)\n'.format(len(selected)))

    for fam in selected:
        try:
            config = _resolve_config(fam)
        except Exception as e:
            print('SKIP {}: {}'.format(fam['id'], e))
            summary['runs'][fam['id']] = {'error': str(e)}
            continue
        print('===== {} | {} ====='.format(fam['id'], config))
        try:
            config_dir, metrics = _evaluate(fam, config)
        except Exception as e:
            print('ERROR:', e)
            summary['runs'][fam['id']] = {'config': config, 'error': str(e)}
            continue

        row = {k: metrics.get(k) for k in RIDGE_KEYS}
        row['config'] = config
        row['label'] = fam['label']
        for extra in ('nmi', 's_nmi', 'p_nmi', 'align_cka_mean'):
            if extra in metrics:
                row[extra] = metrics[extra]
        summary['runs'][fam['id']] = row

        ridge_path = os.path.join(config_dir, 'metrics_ridge_pca.json')
        with open(ridge_path, 'w') as f:
            json.dump({k: metrics.get(k) for k in RIDGE_KEYS}, f, indent=2)
            f.write('\n')
        print(
            'ΔX R²={:.4f} | own S/P/[P;S]={:.4f}/{:.4f}/{:.4f}'.format(
                float(row.get('probe_XA_S_minus_P_r2') or 0),
                float(row.get('probe_Xm_from_S_own_r2') or 0),
                float(row.get('probe_Xm_from_P_own_r2') or 0),
                float(row.get('probe_Xm_from_PS_own_r2') or 0),
            )
        )

    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    print('\nWrote', out_path)


if __name__ == '__main__':
    main()
