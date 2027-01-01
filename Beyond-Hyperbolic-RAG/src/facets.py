"""Tree-free, tree-informed, and shuffled-tree label operators."""

from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from src.geometry import direction


def paths(file):
    dictionary = {}
    for chunk in file.read_text(encoding="utf-8").split("*NEWRECORD"):
        pos = []
        for line in chunk.splitlines():
            if line.startswith("MN = "):
                pos.append(line[5:].strip())
            if line.startswith("UI = "):
                code = line[5:].strip()
        if pos:
            dictionary[code] = tuple(sorted(pos))
    return dictionary


def features(path_map, branch):
    # Remove cross-listed C+D identifiers to avoid automatic self-matches.
    return {
        k: tuple(p for p in ps if p.startswith(branch))
        for k, ps in path_map.items()
        if any(p.startswith(branch) for p in ps)
        and not any(p.startswith("D" if branch == "C" else "C") for p in ps)
    }


def prefixes(paths):
    return {
        ".".join(q[:i])
        for p in paths
        for q in [p.split(".")]
        for i in range(1, len(q) + 1)
    }


def design(rows, tree, mode="tree", seed=0):
    if mode == "flat":
        keys = {k: {k} for k in tree}
    else:
        keys = {k: prefixes(ps) for k, ps in tree.items()}
        if mode == "shuffle":
            # Reassign complete placements among observed descriptors at similar frequencies.
            counts = Counter(c for row in rows for c in row if c in tree)
            rng = np.random.default_rng(seed)
            ordered = sorted(counts, key=lambda k: (counts[k], k))
            original = keys.copy()
            for i in range(0, len(ordered), 30):
                block = ordered[i : i + 30]
                for a, b in zip(block, rng.permutation(block)):
                    keys[a] = original[b]
        elif mode != "tree":
            raise ValueError(mode)
    ix = {}
    ii, jj = [], []
    for i, row in enumerate(rows):
        for key in sorted(set().union(*(keys[c] for c in row if c in keys))):
            ii.append(i)
            jj.append(ix.setdefault(key, len(ix)))
    y = csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(rows), len(ix)))
    count = np.asarray(y.sum(axis=0)).ravel()
    return y[:, (count >= 3) & (count < len(rows))]


def operator(x, y):
    # x is centered. Normalize each marked group sum by sqrt(group size).
    h = (y.T @ x) / np.sqrt(np.asarray(y.sum(0)).ravel()[:, None])
    g = h.T @ h
    return g / np.trace(g)


def frame(c, d, r, mode="diff"):
    if not 0 < 2 * r <= len(c):
        raise ValueError("Requested blocks do not fit.")
    if mode == "diff":
        ev, v = np.linalg.eigh(c - d)
        order = np.r_[len(ev) - 1 : len(ev) - r - 1 : -1, 0:r]
    elif mode == "sum":
        ev, v = np.linalg.eigh(c + d)
        order = np.arange(len(ev) - 1, len(ev) - 2 * r - 1, -1).reshape(r, 2).T.ravel()
    else:
        raise ValueError(mode)
    return v[:, order], ev[order]


def transform(x, basis):
    a, b = np.hsplit(x @ basis, 2)
    return direction(a), direction(b)
