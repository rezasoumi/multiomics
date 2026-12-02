"""Diagnose what the filtered-KIRC clustering / probe numbers actually measure.

No training. Re-uses the saved loss-best checkpoints (best_config*.json) and the
existing ``evaluate_config`` of every method family, by capturing the
(specific, shared, views, truth) dicts that ``evaluate_shared_and_integration``
receives.

Two evaluation modes are run:
  test : the 20 % held-out split that ``evaluate.py`` uses (the numbers in the
         README come from here; ~58 rows, only a handful of normals)
  all  : every one of the 289 samples (encoder saw the train part, but
         clustering/probing is unsupervised w.r.t. labels, so this is a fair
         diagnostic of the geometry)

For each (mode, method) and each embedding (mean(S), concat(P), concat(P,S),
block-balanced concat(P,S)) it reports:
  * k-means (k=2) cluster sizes + cluster x tumor/normal crosstab
  * NMI / ARI (raw embedding) and NMI after column standardisation
  * cross-validated AUROC of a balanced logistic regression (normal = positive)
  * PC1 AUROC / variance ratio ("does the tumor/normal axis dominate?")
  * per-block variance (is P bigger than S?)
Plus, once per mode:
  * the same analysis on RAW data (PCA-10 of each view and of all views)
  * Ridge control: PCA(raw other views) -> X_A with the same _ridge_r2 probe
  * how many rows the Ridge / kNN / logistic probes really get

Usage (cwd is changed automatically):
  python -u -m multiomics.code.diagnose_kirc_labels
  python -u -m multiomics.code.diagnose_kirc_labels --runs method2,method3 --modes test
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import multiomics.code.reeval_kirc_filt_ridge as rk
import multiomics.code.shared_rep_metrics as srm
from multiomics.code.loading_data import load_data

warnings.filterwarnings('ignore')

DISEASE = 'kirc_filt'
OTHERS = {1: (2, 3), 2: (1, 3), 3: (1, 2)}


# ----------------------------------------------------------------- helpers
def _auc(y, score, flip=False):
    try:
        a = float(roc_auc_score(y, score))
        return max(a, 1.0 - a) if flip else a
    except Exception:
        return None


def _cv_auroc(Z, y):
    """5-fold (or fewer) CV AUROC of a balanced logistic regression; normal=1."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    n_splits = min(5, n_pos, n_neg)
    if n_splits < 2:
        return None
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight='balanced'),
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    try:
        score = cross_val_predict(clf, Z, y, cv=cv, method='decision_function')
        return _auc(y, score, flip=False)
    except Exception:
        return None


def _cluster_report(pred, y):
    pred = np.asarray(pred).astype(int)
    k = int(pred.max()) + 1
    sizes = [int(np.sum(pred == c)) for c in range(k)]
    # rows: tumor, normal ; cols: cluster
    cross = [[int(np.sum((pred == c) & (y == lab))) for c in range(k)] for lab in (0, 1)]
    normal_per_cluster = cross[1]
    best_c = int(np.argmax([normal_per_cluster[c] / max(sizes[c], 1) for c in range(k)]))
    return {
        'sizes': sizes,
        'crosstab_rows_tumor_normal': cross,
        'normal_rich_cluster': {
            'size': sizes[best_c],
            'normals_in_it': int(normal_per_cluster[best_c]),
            'normals_total': int(np.sum(y == 1)),
        },
        'nmi': float(normalized_mutual_info_score(y, pred)),
        'ari': float(adjusted_rand_score(y, pred)),
    }


def analyze_embedding(Z, y, k=2):
    Z = np.nan_to_num(np.asarray(Z, dtype=np.float64))
    y = np.asarray(y).astype(int)
    out = {'dim': int(Z.shape[1])}
    out.update(_cluster_report(srm.kmeans_predict(Z, k), y))

    Zs = StandardScaler().fit_transform(Z)
    pred_s = srm.kmeans_predict(Zs, k)
    out['nmi_standardized'] = float(normalized_mutual_info_score(y, pred_s))
    out['sizes_standardized'] = [int(np.sum(pred_s == c)) for c in range(k)]

    out['cv_auroc_normal'] = _cv_auroc(Z, y)

    try:
        pca = PCA(n_components=1).fit(Z)
        pc1 = pca.transform(Z)[:, 0]
        out['pc1_var_ratio'] = float(pca.explained_variance_ratio_[0])
        out['pc1_auroc'] = _auc(y, pc1, flip=True)
    except Exception:
        out['pc1_var_ratio'] = None
        out['pc1_auroc'] = None
    return out


def block_variance(arr):
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float64))
    return float(np.sum(np.var(arr, axis=0)))


def _balanced_concat(P, S):
    vp = max(block_variance(P), 1e-12)
    vs = max(block_variance(S), 1e-12)
    return np.concatenate([P / np.sqrt(vp), S / np.sqrt(vs)], axis=1)


def _pca_codes(X, d):
    X = np.nan_to_num(np.asarray(X, dtype=np.float64))
    n_comp = int(min(d, X.shape[0] - 1, X.shape[1]))
    return PCA(n_components=n_comp, random_state=0).fit_transform(X)


def probe_row_counts(n):
    n_te = int(np.ceil(srm.PROBE_TEST_SIZE * n))
    return {'rows': int(n), 'probe_train_rows': int(n - n_te), 'probe_test_rows': int(n_te)}


def ridge_control(views, metrics):
    """PCA(raw foreign views) -> X_A with the same _ridge_r2 as the learned codes."""
    per_target = {}
    vals = []
    for a, (b, c) in OTHERS.items():
        Xc = np.concatenate([_pca_codes(views[b], 32), _pca_codes(views[c], 32)], axis=1)
        r2 = float(srm._ridge_r2(Xc, views[a]))
        vals.append(r2)
        per_target[str(a)] = {
            'raw_pca_to_XA_r2': r2,
            'Y_width': int(views[a].shape[1]),
            'Y_pca_applied': bool(views[a].shape[1] > srm.RIDGE_Y_PCA_TRIGGER),
        }
    return {
        'per_target': per_target,
        'mean_raw_pca_to_XA_r2': float(np.mean(vals)),
        'ridge_Y_pca_trigger': int(srm.RIDGE_Y_PCA_TRIGGER),
        'learned_X_from_S_other': metrics.get('probe_XA_from_S_other_r2'),
        'learned_X_from_P_other': metrics.get('probe_XA_from_P_other_r2'),
    }


# --------------------------------------------------------- model evaluation
def run_family(fam, config, mode, full_data, full_label):
    pkg = 'prod_gamma_dirvae' if fam.get('omidient') else fam['pkg']
    mod = importlib.import_module('multiomics.code.{}.evaluate'.format(pkg))
    config_dir = os.path.join(rk._repo_results_root(), fam['results_subdir'], config)
    if not os.path.isfile(os.path.join(config_dir, 'model_{}'.format(DISEASE))):
        raise FileNotFoundError('Missing checkpoint in {}'.format(config_dir))

    captured = {}
    orig_eval = mod.evaluate_shared_and_integration
    orig_split = mod.load_or_rebuild_test_split

    def wrapper(specific, shared, views, truth, *args, **kwargs):
        captured.update(specific=specific, shared=shared, views=views, truth=np.asarray(truth))
        return orig_eval(specific, shared, views, truth, *args, **kwargs)

    mod.evaluate_shared_and_integration = wrapper
    if mode == 'all':
        mod.load_or_rebuild_test_split = lambda disease, config_dir, random_state=1: (
            full_data, full_label)
    try:
        if fam.get('omidient'):
            metrics = mod.evaluate_config(DISEASE, config_dir, config, plot=False)
        else:
            metrics = mod.evaluate_config(DISEASE, config_dir, plot=False)
    finally:
        mod.evaluate_shared_and_integration = orig_eval
        mod.load_or_rebuild_test_split = orig_split
    return metrics, captured


def analyze_family(captured, metrics):
    specific, shared = captured['specific'], captured['shared']
    y = np.asarray(captured['truth']).astype(int)
    p_cat = np.concatenate([specific[i] for i in (1, 2, 3)], axis=1)
    s_mean = np.mean([shared[i] for i in (1, 2, 3)], axis=0)

    embeddings = {
        'mean(S)': s_mean,
        'concat(P)': p_cat,
        'concat(P,S)': np.concatenate([p_cat, s_mean], axis=1),
        'balanced(P,S)': _balanced_concat(p_cat, s_mean),
    }
    res = {'embeddings': {n: analyze_embedding(Z, y) for n, Z in embeddings.items()}}

    res['block_variance'] = {
        'S_mean': block_variance(s_mean),
        'P_concat': block_variance(p_cat),
        'P_over_S_variance_ratio': block_variance(p_cat) / max(block_variance(s_mean), 1e-12),
        **{'S{}'.format(i): block_variance(shared[i]) for i in (1, 2, 3)},
        **{'P{}'.format(i): block_variance(specific[i]) for i in (1, 2, 3)},
    }
    res['repo_metrics'] = {
        k: metrics.get(k)
        for k in (
            'nmi', 's_nmi', 'p_nmi', 'ari', 'acc', 'knn_acc',
            'probe_subtype_from_S_other_acc',
            'probe_XA_from_S_other_r2', 'probe_XA_from_P_other_r2', 'probe_XA_S_minus_P_r2',
            'probe_Xm_from_S_own_r2', 'probe_Xm_from_P_own_r2', 'probe_Xm_from_PS_own_r2',
        )
    }
    return res


def analyze_raw(views, y):
    out = {}
    pcs = {i: _pca_codes(views[i], 10) for i in (1, 2, 3)}
    names = {1: 'mRNA', 2: 'methylation', 3: 'miRNA'}
    for i in (1, 2, 3):
        out['raw_{}_pca10'.format(names[i])] = analyze_embedding(pcs[i], y)
    out['raw_all_views_pca10'] = analyze_embedding(
        np.concatenate([pcs[1], pcs[2], pcs[3]], axis=1), y)
    return out


# -------------------------------------------------------------------- print
def _f(v, nd=3):
    return '  n/a' if v is None else ('{:.%df}' % nd).format(v)


def print_embedding_line(tag, name, r):
    rich = r['normal_rich_cluster']
    print('  {:<18s} {:<14s} sizes={:<12s} normal-rich={}/{} (of {} normals) '
          'NMI={} NMI_std={} ARI={} CV-AUROC={} PC1-AUROC={} PC1var={}'.format(
              tag, name, str(r['sizes']),
              rich['normals_in_it'], rich['size'], rich['normals_total'],
              _f(r['nmi'], 4), _f(r['nmi_standardized'], 4), _f(r['ari'], 3),
              _f(r['cv_auroc_normal']), _f(r['pc1_auroc']), _f(r['pc1_var_ratio'])))


def main(argv=None):
    ap = argparse.ArgumentParser(description='Diagnose KIRC label / probe artefacts')
    ap.add_argument('--runs', default='all', help='Comma-separated family ids or all')
    ap.add_argument('--modes', default='test,all', help='test, all, or test,all')
    ap.add_argument('--out', default='', help='JSON output path')
    args = ap.parse_args(argv)

    rk._ensure_loading_data_cwd()
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]

    if args.runs.strip().lower() in ('all', '*'):
        selected = rk.FAMILIES
    else:
        want = {p.strip() for p in args.runs.split(',') if p.strip()}
        selected = [f for f in rk.FAMILIES if f['id'] in want]
        missing = want - {f['id'] for f in selected}
        if missing:
            raise SystemExit('Unknown run id(s): {}'.format(sorted(missing)))

    _, _, _, full_data, full_label = load_data(DISEASE)
    full_y = np.asarray(full_label)[:, 1].astype(int)
    print('\nFull cohort: n={}  normals={}  tumors={}'.format(
        len(full_y), int(full_y.sum()), int((full_y == 0).sum())))
    print('Probe settings: PROBE_TEST_SIZE={}  Ridge Y-PCA trigger={} (PCA dims {})'.format(
        srm.PROBE_TEST_SIZE, srm.RIDGE_Y_PCA_TRIGGER, srm.RIDGE_Y_PCA_DIM))

    summary = {'disease': DISEASE, 'modes': {}}
    for mode in modes:
        print('\n' + '=' * 100)
        print('MODE = {}'.format(mode))
        print('=' * 100)
        block = {'families': {}}
        raw_done = False
        for fam in selected:
            try:
                config = rk._resolve_config(fam)
                metrics, cap = run_family(fam, config, mode, full_data, full_label)
            except Exception as e:  # keep going
                print('SKIP {}: {}'.format(fam['id'], e))
                block['families'][fam['id']] = {'error': str(e)}
                continue

            y = np.asarray(cap['truth']).astype(int)
            if not raw_done:
                block['label_counts'] = {
                    'rows': int(len(y)), 'normals': int(y.sum()), 'tumors': int((y == 0).sum())}
                block['probe_rows'] = probe_row_counts(len(y))
                print('rows={}  normals={}  tumors={}  | probes get train/test = {}/{} rows'.format(
                    len(y), int(y.sum()), int((y == 0).sum()),
                    block['probe_rows']['probe_train_rows'], block['probe_rows']['probe_test_rows']))
                block['raw_baseline'] = analyze_raw(cap['views'], y)
                block['ridge_control'] = ridge_control(cap['views'], metrics)
                print('-- RAW-data baselines (PCA-10 -> k-means k=2) --')
                for n, r in block['raw_baseline'].items():
                    print_embedding_line('raw', n, r)
                rc = block['ridge_control']
                print('-- Ridge control: PCA(raw foreign views)->X_A R2 = {:.3f}  '
                      '(per target Y_pca_applied: {})'.format(
                          rc['mean_raw_pca_to_XA_r2'],
                          {k: v['Y_pca_applied'] for k, v in rc['per_target'].items()}))
                raw_done = True

            res = analyze_family(cap, metrics)
            res['config'] = config
            block['families'][fam['id']] = res
            print('\n-- {} | {} --'.format(fam['id'], config))
            print('  block variance: S_mean={:.3f}  P_concat={:.3f}  P/S={:.2f}'.format(
                res['block_variance']['S_mean'], res['block_variance']['P_concat'],
                res['block_variance']['P_over_S_variance_ratio']))
            for n, r in res['embeddings'].items():
                print_embedding_line(fam['id'], n, r)
            rm = res['repo_metrics']
            print('  repo metrics: ΔXR2={}  X<-S own={}  X<-P own={}  learned X<-S other={}  '
                  'X<-P other={}'.format(
                      _f(rm.get('probe_XA_S_minus_P_r2')), _f(rm.get('probe_Xm_from_S_own_r2')),
                      _f(rm.get('probe_Xm_from_P_own_r2')),
                      _f(rm.get('probe_XA_from_S_other_r2')),
                      _f(rm.get('probe_XA_from_P_other_r2'))))
        summary['modes'][mode] = block

    out_path = args.out.strip() or os.path.join(rk._repo_results_root(), 'kirc_filt_diagnostics.json')

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2, default=_default)
        f.write('\n')
    print('\nWrote', out_path)


if __name__ == '__main__':
    main()
