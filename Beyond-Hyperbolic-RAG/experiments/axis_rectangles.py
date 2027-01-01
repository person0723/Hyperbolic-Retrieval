"""Crossed four-title contrasts on observed descriptor combinations only."""

from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from experiments.axis_data import annotations, states, OUT
from src.corpus import corpus


def rectangles(rows, trees, minimum, groups_only=False):
    counts = Counter(k for row in rows for k in row)
    keep = [{k for k in t if counts[k] >= minimum} for t in trees]
    positions = defaultdict(set)
    nbr = defaultdict(set)
    for i, row in enumerate(rows):
        for k in row:
            positions[k].add(i)
        for k in row & keep[0]:
            nbr[k].update(row & keep[1])
    rng = np.random.default_rng(601)
    for a, b in combinations(sorted(nbr), 2):
        for c, d in combinations(sorted(nbr[a] & nbr[b]), 2):
            groups = [
                sorted((positions[i] & positions[j]) - positions[k] - positions[l])
                for i, k in ((a, b), (b, a))
                for j, l in ((c, d), (d, c))
            ]
            if all(groups):
                yield groups if groups_only else [rng.choice(u) for u in groups]


def defects(six):
    # Column order 01,02,03,12,13,23. The observed diagonals are 03 and 12.
    opp = six[:, :3] + six[:, 5:2:-1]
    total = opp.sum(1)
    gaps = 1 - 2 * opp / np.maximum(total[:, None], 1e-15)
    return gaps


def main():
    docs, _, _ = corpus("nfcorpus")
    titles = list(docs.values())
    rows, trees = annotations()
    z = states("nfcorpus")[: len(rows)]
    tf = TfidfVectorizer().fit_transform(titles)
    stats = []
    for m in (5, 10, 20):
        rect = np.array(
            [
                v
                for v in rectangles(rows, trees, m)
                if len(set(titles[i].lower() for i in v)) == 4
            ]
        )
        print(m, rect.shape, flush=True)
        i, j = np.triu_indices(4, 1)
        a, b = rect[:, i], rect[:, j]
        dot = np.empty(a.shape)
        lexical = np.empty_like(dot)
        for start in range(0, len(a), 1000):
            sl = slice(start, start + 1000)
            dot[sl] = np.einsum("ijk,ijk->ij", z[a[sl]], z[b[sl]])
            lexical[sl] = np.asarray(
                tf[a[sl].ravel()].multiply(tf[b[sl].ravel()]).sum(1)
            ).reshape(-1, 6)
        for key, d2 in [
            ("tfidf", 2 - 2 * lexical),
            ("chord", 2 - 2 * dot),
            ("shell", np.arccosh(1 + np.sinh(1.0) ** 2 * (1 - dot.clip(-1, 1))) ** 2),
            ("sphere", np.arccos(dot.clip(-1, 1)) ** 2),
        ]:
            g = defects(d2)
            w = g[:, 2]

            # Consistency of changes across contexts, using pairwise distances.
            def cosine(i, j, k, l):
                M = np.zeros((len(rect), 4, 4))
                u, v = np.triu_indices(4, 1)
                M[:, u, v] = M[:, v, u] = d2
                return (M[:, i, l] + M[:, j, k] - M[:, i, k] - M[:, j, l]) / (
                    2 * np.sqrt(np.maximum(1e-20, M[:, i, j] * M[:, k, l]))
                )

            euclid = key in ("tfidf", "chord")
            stats.append(
                dict(
                    minimum=m,
                    metric=key,
                    n=len(rect),
                    unique_titles=len(np.unique(rect)),
                    mean_defect=w.mean(),
                    median_defect=np.median(w),
                    within_05=(np.abs(w) < 0.05).mean(),
                    best_diagonal=(w < np.min(g[:, :2], axis=1)).mean(),
                    C_alignment=cosine(0, 2, 1, 3).mean() if euclid else None,
                    D_alignment=cosine(0, 1, 2, 3).mean() if euclid else None,
                )
            )
    df = pd.DataFrame(stats)
    df.to_csv(OUT / "rectangles.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
