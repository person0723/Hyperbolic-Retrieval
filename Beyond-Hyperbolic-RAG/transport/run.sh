#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c experiments/facets.sha256
python -m unittest transport.test_transport
for study in study replicate rotation power energy retrieval plot verify; do
    python -m "transport.$study"
done
