"""CLI: multi-seed retrain of paper-priority configs + aggregate mean ± std.

Examples:
  # BRCA (default registry) 5-seed / 30-seed
  python -m multiomics.code.multiseed.run --seeds 21,22,23,24,25 --resume
  python -m multiomics.code.multiseed.run --seeds 21-50 --resume --summary-dir ../../results/multiseed_30

  # Filtered KIRC top-10 × 30 seeds
  python -m multiomics.code.multiseed.run --registry kirc_filt --seeds 21-50 --resume \\
      --summary-dir ../../results/multiseed_30_kirc_filt
  python -m multiomics.code.multiseed.run --registry kirc_filt --runs method1 --seeds 21-50 --resume \\
      --summary-dir ../../results/multiseed_30_kirc_filt
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from multiomics.code.multiseed.aggregate import aggregate_runs, write_summary
from multiomics.code.multiseed.paper_configs import (
    DEFAULT_SEEDS,
    PAPER_RUNS,
    SEEDS_30,
)
from multiomics.code.multiseed.paths import summary_dir
from multiomics.code.multiseed.trainers import run_one


def _load_registry(name: str):
    name = (name or 'brca').strip().lower()
    if name in ('brca', 'paper', 'default'):
        from multiomics.code.multiseed import paper_configs as reg

        return reg.PAPER_RUNS, reg.get_run, reg.list_run_ids, None
    if name in ('kirc_filt', 'kirc-filt', 'filtered_kirc'):
        from multiomics.code.multiseed import paper_configs_kirc_filt as reg

        return reg.KIRC_FILT_RUNS, reg.get_run, reg.list_run_ids, reg.FAMILY_RUN_IDS
    raise ValueError(
        'Unknown --registry {!r}; use brca or kirc_filt'.format(name)
    )


def _parse_seeds(text: str):
    """Parse '21,22,23' or ranges '21-50' / '21..50' (inclusive)."""
    seeds = []
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if part.lower() in ('n30', 'seeds30'):
            seeds.extend(SEEDS_30)
            continue
        for sep in ('-', '..'):
            if sep in part:
                a, b = part.split(sep, 1)
                lo, hi = int(a.strip()), int(b.strip())
                if hi < lo:
                    raise ValueError('Bad seed range {!r}'.format(part))
                seeds.extend(range(lo, hi + 1))
                break
        else:
            seeds.append(int(part))
    seen = set()
    out = []
    for s in seeds:
        if s not in seen:
            seen.add(s)
            out.append(s)
    if not out:
        raise ValueError('No seeds parsed from {!r}'.format(text))
    return out


def _parse_runs(text: str, list_ids, family_map=None):
    if not text or text.strip().lower() in ('all', '*'):
        return list_ids()
    ids = []
    known = set(list_ids())
    family_map = family_map or {}
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        if part in family_map:
            ids.extend(family_map[part])
        elif part in known:
            ids.append(part)
        else:
            raise ValueError(
                'Unknown run id {!r}. Choose from {} or families {}'.format(
                    part, list_ids(), sorted(family_map.keys())
                )
            )
    # unique preserve order
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Multi-seed paper-config retrain + aggregate for README ±'
    )
    parser.add_argument(
        '--registry',
        type=str,
        default='brca',
        help='Config registry: brca (default) or kirc_filt',
    )
    parser.add_argument(
        '--seeds',
        type=str,
        default=','.join(str(s) for s in DEFAULT_SEEDS),
        help=(
            'Comma-separated seeds, inclusive ranges (21-50), or n30 for '
            'seeds 21..50 (default: {})'.format(DEFAULT_SEEDS)
        ),
    )
    parser.add_argument(
        '--runs',
        type=str,
        default='all',
        help='Comma-separated run ids, family names (kirc_filt), or "all"',
    )
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Skip seed dirs that already have model_* + metrics_multiseed.json',
    )
    parser.add_argument(
        '--aggregate-only',
        action='store_true',
        help='Only build summary*.{json,csv,md} from existing runs',
    )
    parser.add_argument(
        '--summary-dir',
        type=str,
        default='',
        help=(
            'Where to write summary.json / summary_flat.csv / readme_snippets.md '
            '(default: results/multiseed). Use results/multiseed_30 for BRCA 30-seed; '
            'results/multiseed_30_kirc_filt for filtered KIRC.'
        ),
    )
    parser.add_argument(
        '--list-runs',
        action='store_true',
        help='Print run registry and exit',
    )
    args = parser.parse_args(argv)

    runs_reg, get_run, list_run_ids, family_map = _load_registry(args.registry)

    if args.list_runs:
        print('registry={}'.format(args.registry))
        for run in runs_reg:
            print(
                '{id}: {label} | {cfg} | disease={dis} | tables={tables}'.format(
                    id=run['id'],
                    label=run['label'],
                    cfg=run['base_config'],
                    dis=run.get('disease', 'brca'),
                    tables=','.join(run['tables']),
                )
            )
        if family_map:
            print('families:', ', '.join(sorted(family_map.keys())))
        return 0

    seeds = _parse_seeds(args.seeds)
    run_ids = _parse_runs(args.runs, list_run_ids, family_map)

    print('USE_GPU={} | device={}'.format(
        torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    ))
    print('Registry:', args.registry)
    print('Seeds:', seeds)
    print('Runs ({}):'.format(len(run_ids)), run_ids)

    if not args.aggregate_only:
        for run_id in run_ids:
            run = get_run(run_id)
            for seed in seeds:
                run_one(
                    run,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    resume=args.resume,
                )

    out_dir = args.summary_dir.strip() or summary_dir()
    summary = aggregate_runs(seeds=seeds, run_ids=run_ids, runs=runs_reg)
    out = write_summary(summary, out_dir=out_dir)
    print('\nDone. Provide this file for README updates:')
    print(' ', out)
    print('Also useful:')
    print(' ', os.path.join(os.path.dirname(out), 'readme_snippets.md'))
    print(' ', os.path.join(os.path.dirname(out), 'summary_flat.csv'))
    for run_id, block in summary['runs'].items():
        missing = sorted(set(seeds) - set(block['seeds_found']))
        if missing:
            print('WARNING: {} missing seeds {}'.format(run_id, missing))
        else:
            print('OK: {} n={}'.format(run_id, block['n_seeds_found']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
