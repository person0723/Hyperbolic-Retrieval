#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
mkdir -p data/facets results/facets figures
bash experiments/download.sh
if [[ ! -s data/facets/d2025.bin ]]; then
    curl -fSL --retry 3 https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin -o data/facets/d2025.bin.part
    mv data/facets/d2025.bin.part data/facets/d2025.bin
fi
sha256sum -c experiments/facets.sha256
python -m unittest discover -s tests -v
if [[ ! -f data/scifact_titles.npy || ! -f data/nfcorpus_titles.npy || ! -f data/scifact_titles.npz || ! -f data/nfcorpus_titles.npz ]]; then
    python -m src.corpus
fi
python -m experiments.axis_names
python -m experiments.axis_encode_dev
for script in blind form probe overlap audit transfer rectangles noise ir route shared verify plot; do
    python -m "experiments.axis_${script}"
done
