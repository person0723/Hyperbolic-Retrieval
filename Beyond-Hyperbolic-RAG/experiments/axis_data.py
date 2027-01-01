from pathlib import Path
import numpy as np
from experiments.diagnose import means
from src.corpus import corpus
from src.geometry import direction
from src.facets import features, paths

OUT = Path("results/facets")
SNAP = OUT / "annotations.tsv"


def annotations(name="nfcorpus"):
    labels = {}
    for line in SNAP.read_text().splitlines():
        key, pmid, codes = line.split("\t")
        labels[key] = frozenset() if codes == "-" else frozenset(codes.split())
    docs, _, _ = corpus(name)
    rows = [labels.get(k, frozenset()) for k in docs]
    tree = paths(Path("data/facets/d2025.bin"))
    return rows, [features(tree, branch) for branch in "CD"]


def states(name):
    return direction(means(name + "_titles").astype(float))
