#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p orders/results orders/figures data/nevir
bash experiments/download.sh
base=https://huggingface.co/datasets/orionweller/NevIR/resolve/6263585072ce3b435ed09658613553fbf4e74184
for split in train validation test; do
    file="data/nevir/$split.jsonl"
    if ! test -s "$file"; then
        curl -fsSL --retry 3 "$base/$split.jsonl" -o "$file.part"
        mv "$file.part" "$file"
    fi
done
python -m unittest orders.test_orders
python -m edits.prepare
for step in grids spectrum binding sport nevir_encode negative balance decompose cue transfer local clusters plot verify; do
    echo "Running orders.$step"
    python -m "orders.$step"
done
