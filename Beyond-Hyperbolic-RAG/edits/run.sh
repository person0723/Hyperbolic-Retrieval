#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
if [[ "${1:-}" == "--fresh" ]]; then
  bash experiments/download.sh
  mkdir -p data/facets
  if [[ ! -s data/facets/d2025.bin ]]; then
    curl -fSL --retry 3 https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin -o data/facets/d2025.bin
  fi
  python -m edits.prepare
fi
sha256sum -c experiments/facets.sha256
python -m unittest edits.test_edits
for study in grid study capacity shear ranking wording plot verify; do
  python -m "edits.$study"
done
