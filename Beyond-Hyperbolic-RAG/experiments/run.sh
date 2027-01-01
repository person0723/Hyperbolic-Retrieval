#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2
mkdir -p figures results
bash experiments/download.sh
python -m unittest discover -s tests -v
python -m experiments.synthetic
python -m experiments.wordnet
python -m src.corpus
python -m experiments.diagnose
python -m experiments.retrieve
python -m experiments.length
python -m experiments.angular
python -m experiments.analyze
python -m experiments.plot
python -m experiments.replay --write
