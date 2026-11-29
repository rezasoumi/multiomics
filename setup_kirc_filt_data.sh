#!/bin/bash
# Verify BRCA-matched filtered KIRC tables (data/KIRC/data_filtered/).
# These are committed to git (~8MB total). Raw wide omics stay gitignored.
#
# Rebuild locally if needed (requires raw data/KIRC/data/):
#   python -u code/prepare_kirc_filtered.py
#
# Usage:
#   bash setup_kirc_filt_data.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
FILT="${ROOT}/data/KIRC/data_filtered"
LABEL="${ROOT}/data/KIRC/label.csv"

mkdir -p "${ROOT}/logs" "${ROOT}/plots/KIRC" "${ROOT}/docs/figures_kirc_filt"

missing=0
for f in gene1.csv methyl.csv miRNA1.csv manifest.json; do
  if [[ ! -f "${FILT}/${f}" ]]; then
    echo "MISSING: ${FILT}/${f}"
    missing=1
  fi
done

if [[ ! -f "${LABEL}" ]]; then
  echo "MISSING: ${LABEL} (shared with raw kirc)"
  missing=1
fi

if [[ "${missing}" -eq 1 ]]; then
  echo "ERROR: filtered KIRC incomplete. Pull from git or rebuild:"
  echo "  bash setup_kirc_data.sh   # raw omics if needed"
  echo "  python -u code/prepare_kirc_filtered.py"
  exit 1
fi

echo "=== Filtered KIRC ready (disease=kirc_filt) ==="
ls -lh "${LABEL}" "${FILT}"
MANIFEST="${FILT}/manifest.json" python - <<'PY' || true
import json, os
m = json.load(open(os.environ['MANIFEST']))
for v in m.get('views', []):
    print('  {name}: {n_features_raw} -> {n_features_kept}'.format(**v))
PY
