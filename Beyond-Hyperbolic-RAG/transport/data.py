"""Fixed MeSH designs. No query judgments and no encoder initialization."""

from collections import Counter
from pathlib import Path
import numpy as np
from experiments.axis_data import annotations, states
from src.corpus import corpus, DATA
from transport.geometry import local, residualizer, remove, normal

OUT = Path(__file__).parent / "results"


def indicators(sets, minimum):
    counts = Counter(k for row in sets for k in row)
    keys = sorted(
        [k for k, n in counts.items() if n >= minimum], key=lambda k: (-counts[k], k)
    )
    return np.array([[float(k in row) for k in keys] for row in sets]), keys


def load():
    rows, trees = annotations()
    docs = list(corpus("nfcorpus")[0].values())
    table = np.load(DATA / "names.npz")
    names = dict(zip(table["keys"], table["x"]))
    lab = [[sorted(k for k in row if k in tree) for row in rows] for tree in trees]
    ix = [
        i
        for i in range(len(rows))
        if all(any(k in names for k in side[i]) for side in lab)
    ]
    assert len(set(" ".join(docs[i].casefold().split()) for i in ix)) == len(ix)
    roots = []
    vectors = []
    for tree, side in zip(trees, lab):
        roots.append(
            indicators(
                [{p.split(".")[0] for k in side[i] for p in tree[k]} for i in ix], 1
            )
        )
        vectors.append(
            np.stack(
                [np.mean([names[k] for k in side[i] if k in names], 0) for i in ix]
            )
        )
    direct, _ = indicators([lab[0][i] + lab[1][i] for i in ix], 5)
    return states("nfcorpus")[ix], roots, vectors, direct, ix


def design(data, side, pair=(0, 1), m=8):
    x, roots, vectors, direct, _ = data
    names = vectors[1 - side]
    s = names - names.mean(0)
    eig, u = np.linalg.eigh(s.T @ s)
    u = u[:, ::-1][:, list(pair)]
    # Deterministic signs for reproducible tables.
    u = u * np.sign(u[np.argmax(abs(u), 0), np.arange(2)])
    z = s @ u
    z = z / z.std(0)
    g, keys = roots[side]
    groups = g[:, :m]
    w = local(z, groups)
    controls = np.column_stack([np.ones(len(x)), z, roots[0][0], roots[1][0]])
    q = residualizer(controls)
    allq = residualizer(np.column_stack([controls, direct]))
    designs = {"raw": w, "roots": remove(w, q), "direct": remove(w, allq)}
    return normal(x, u), u, keys[:m], groups, z, designs, allq
