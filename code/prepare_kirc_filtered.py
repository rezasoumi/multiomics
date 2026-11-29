#!/usr/bin/env python3
"""Build BRCA-matched top-variance KIRC tables under data/KIRC/data_filtered/.

Raw KIRC (data/KIRC/data/) stays untouched for the stress-test appendix.
Filtered widths match the BRCA experiment tables:
  gene / methylation → top-1000 by sample variance
  miRNA → top-503 by sample variance (BRCA miRNA width)

Writes the same on-disk orientation as the raw CSVs so loading_data(kirc_filt)
can mirror the kirc branch (transpose + drop header row/col).

Usage (repo root or any cwd):
  python -u code/prepare_kirc_filtered.py
"""

from __future__ import print_function

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'KIRC', 'data')
OUT_DIR = os.path.join(REPO_ROOT, 'data', 'KIRC', 'data_filtered')

K_GENE = 1000
K_METH = 1000
K_MIRNA = 503  # match BRCA miRNA width
KEEP_ALL_MIRNA = False


def _top_variance_indices(X, k):
    """X: samples x features. Return feature indices of top-k variance (desc)."""
    X = np.asarray(X, dtype=np.float64)
    var = np.nanvar(X, axis=0)
    var = np.nan_to_num(var, nan=-np.inf)
    k = min(int(k), X.shape[1])
    # stable: argsort descending
    order = np.argsort(-var, kind='mergesort')
    return order[:k], var


def _filter_feature_matrix_csv(
    path,
    out_path,
    k,
    *,
    has_pandas_header,
    keep_all=False,
    name='view',
):
    """
    Raw layout (like KIRC gene1 / methyl / miRNA1):
      row 0 (or pandas header): sample IDs
      col 0: feature IDs
      body: features x samples
    After loading_data's T + iloc[1:,1:] → samples x features.
    We select features by variance on that samples x features matrix.
    """
    if has_pandas_header:
        raw = pd.read_csv(path)
        feat_ids = raw.iloc[:, 0].astype(str).values
        sample_ids = list(raw.columns[1:])
        body = raw.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
    else:
        raw = pd.read_csv(path, header=None)
        sample_ids = list(raw.iloc[0, 1:].astype(str).values)
        feat_ids = raw.iloc[1:, 0].astype(str).values
        body = raw.iloc[1:, 1:].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)

    # body is features x samples → transpose to samples x features for variance
    X = body.T  # samples x features
    n_feat = X.shape[1]
    if keep_all:
        idx = np.arange(n_feat)
        var = np.nanvar(X, axis=0)
        selected_k = n_feat
    else:
        idx, var = _top_variance_indices(X, k)
        selected_k = len(idx)

    body_f = body[idx, :]
    feat_f = feat_ids[idx]
    var_f = var[idx] if keep_all else var[idx]

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    if has_pandas_header:
        out = pd.DataFrame(body_f, columns=sample_ids)
        out.insert(0, raw.columns[0], feat_f)
        out.to_csv(out_path, index=False)
    else:
        # rebuild header-None layout: row0 sample ids, col0 feature ids
        n_s = len(sample_ids)
        mat = np.empty((selected_k + 1, n_s + 1), dtype=object)
        mat[0, 0] = np.nan
        mat[0, 1:] = sample_ids
        mat[1:, 0] = feat_f
        mat[1:, 1:] = body_f
        pd.DataFrame(mat).to_csv(out_path, index=False, header=False)

    meta = {
        'name': name,
        'source': os.path.relpath(path, REPO_ROOT),
        'n_samples': int(X.shape[0]),
        'n_features_raw': int(n_feat),
        'n_features_kept': int(selected_k),
        'keep_all': bool(keep_all),
        'k_requested': None if keep_all else int(k),
        'variance_min_selected': float(np.min(var_f)),
        'variance_max_selected': float(np.max(var_f)),
        'feature_ids_head': [str(x) for x in feat_f[:5]],
        'feature_ids_tail': [str(x) for x in feat_f[-5:]],
    }
    print(
        '[{}] {} -> {} features (from {}), wrote {}'.format(
            name, n_feat, selected_k, os.path.basename(path), out_path
        )
    )
    return meta


def main():
    gene_src = os.path.join(RAW_DIR, 'gene1.csv')
    meth_src = os.path.join(RAW_DIR, 'methyl.csv')
    mirna_src = os.path.join(RAW_DIR, 'miRNA1.csv')
    for p in (gene_src, meth_src, mirna_src):
        if not os.path.isfile(p):
            raise SystemExit(
                'Missing {}. Unpack raw KIRC first (bash setup_kirc_data.sh).'.format(p)
            )

    os.makedirs(OUT_DIR, exist_ok=True)
    metas = []
    metas.append(
        _filter_feature_matrix_csv(
            gene_src,
            os.path.join(OUT_DIR, 'gene1.csv'),
            K_GENE,
            has_pandas_header=True,
            name='gene',
        )
    )
    metas.append(
        _filter_feature_matrix_csv(
            meth_src,
            os.path.join(OUT_DIR, 'methyl.csv'),
            K_METH,
            has_pandas_header=False,
            name='methyl',
        )
    )
    metas.append(
        _filter_feature_matrix_csv(
            mirna_src,
            os.path.join(OUT_DIR, 'miRNA1.csv'),
            K_MIRNA,
            has_pandas_header=False,
            keep_all=KEEP_ALL_MIRNA,
            name='miRNA',
        )
    )

    manifest = {
        'created_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'protocol': (
            'Per-view top-k features by sample variance on the matrix that '
            'loading_data uses after transpose (samples x features). '
            'Widths matched to BRCA tables: gene/meth k=1000, miRNA k=503. '
            'Raw tables under data/KIRC/data/ unchanged.'
        ),
        'disease_key': 'kirc_filt',
        'label': 'data/KIRC/label.csv (shared with raw kirc)',
        'views': metas,
    }
    man_path = os.path.join(OUT_DIR, 'manifest.json')
    with open(man_path, 'w') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    print('Wrote', man_path)

    # Sanity: shapes after the same transform as loading_data
    g = pd.read_csv(os.path.join(OUT_DIR, 'gene1.csv'))
    g = g.T.iloc[1:, 1:]
    m = pd.read_csv(os.path.join(OUT_DIR, 'methyl.csv'), header=None)
    m = m.T.iloc[1:, 1:]
    mi = pd.read_csv(os.path.join(OUT_DIR, 'miRNA1.csv'), header=None)
    mi = mi.T.iloc[1:, 1:]
    print('load-shape check: gene {}  meth {}  miRNA {}'.format(g.shape, m.shape, mi.shape))
    for p in (
        os.path.join(OUT_DIR, 'gene1.csv'),
        os.path.join(OUT_DIR, 'methyl.csv'),
        os.path.join(OUT_DIR, 'miRNA1.csv'),
    ):
        print('  size', os.path.basename(p), '{:.2f} MB'.format(os.path.getsize(p) / 1e6))


if __name__ == '__main__':
    main()
