"""Held-out compositional tests on title vectors. Never reads query relevance to fit a frame."""

from collections import Counter
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from experiments.axis_data import annotations, states, OUT
from src.corpus import corpus, cached
from src.facets import design, operator, frame, prefixes, transform
from src.geometry import project, direction


def splits(titles):
    # Group duplicate title strings before selecting a held-out fold.
    keys = np.array([" ".join(s.casefold().split()) for s in titles])
    unique, inv = np.unique(keys, return_inverse=True)
    assign = np.random.default_rng(204).permutation(len(unique)) % 5
    for i in range(5):
        yield np.flatnonzero(assign[inv] != i), np.flatnonzero(assign[inv] == i)


def examples(train, test, direct, anc):
    # No flags for actual query judgments. All anchor and comparison titles are held out.
    C, D = direct
    counts = [Counter(x for i in train for x in branch[i]) for branch in direct]
    pairs = set(z for i in train for z in product(C[i], D[i]))
    for i, k in enumerate(test):
        if not C[k] or not D[k]:
            continue
        choices = []
        for c, d in product(C[k], D[k]):
            nc, nd = counts[0][c], counts[1][d]
            if min(nc, nd) >= 3 and (c, d) not in pairs:
                choices.append((nc * nd, c, d))
        # One best-supported eligible unseen combination per anchor.
        for _, c, d in sorted(choices, reverse=True):
            pos = [
                j for j, l in enumerate(test) if c in C[l] and D[l] and not D[l] & D[k]
            ]
            neg = [
                j for j, l in enumerate(test) if d in D[l] and C[l] and not C[l] & C[k]
            ]
            if pos and neg:
                yield "unseen", i, pos, neg, c, d
                break
        # New descriptor pairs. Both controls share broad roots, with no exact matches.
        pool = [
            j
            for j, l in enumerate(test)
            if C[l] and D[l] and not C[l] & C[k] and not D[l] & D[k]
        ]
        cat = [
            {
                j: max((x.count(".") + 1 for x in paths[test[j]] & paths[k]), default=0)
                for j in pool
            }
            for paths in anc
        ]
        pos = [j for j in pool if cat[0][j] >= 2 and cat[1][j] == 1]
        neg = [j for j in pool if cat[1][j] >= 2 and cat[0][j] == 1]
        if pos and neg:
            yield "prefix", i, pos, neg, "", ""


def auc(u, v):
    d = np.subtract.outer(u, v)
    return (np.sum(d > 0) + 0.5 * np.sum(d == 0)) / d.size


def fit(x, rows, trees, mode, seed=0):
    if mode == "permuted":
        rows = [rows[j] for j in np.random.default_rng(seed).permutation(len(rows))]
        mode = "tree"
    return [operator(x, design(rows, t, mode, seed + q)) for q, t in enumerate(trees)]


def probe():
    rows, trees = annotations()
    docs, _, _ = corpus("nfcorpus")
    names = list(docs)
    direct = [[frozenset(k for k in row if k in t) for row in rows] for t in trees]
    anc = [
        [set().union(*(prefixes(t[c]) for c in row)) for row in block]
        for t, block in zip(trees, direct)
    ]
    raw = states("nfcorpus")[: len(rows)]
    lengths = np.diff(cached("nfcorpus_titles")[2])[: len(rows)]
    sampled, aggregate, radii, stability = [], [], [], []
    bases = []
    for fold, (train, test) in enumerate(splits(docs.values())):
        train = np.array([i for i in train if direct[0][i] or direct[1][i]])
        tasks = list(examples(train, test, direct, anc))
        print(fold, Counter(t[0] for t in tasks), flush=True)
        X = raw - raw[train].mean(0)
        labels = [rows[i] for i in train]
        for mode, repeat in [
            ("tree", 1),
            ("flat", 1),
            ("shuffle", 20),
            ("permuted", 20),
            ("random", 20),
        ]:
            for rep in range(repeat):
                seed = 367 + rep * 101 + fold
                if mode != "random":
                    c, d = fit(X[train], labels, trees, mode, seed)
                    basis, _ = frame(c, d, 32)
                else:
                    basis = project(seed)[:, :64]
                if mode == "tree":
                    bases.append(basis)
                    for k, t in enumerate(trees):
                        pred = np.linalg.norm(
                            (X[test] @ basis)[:, 32 * k : 32 * k + 32], axis=1
                        )
                        for j, block in enumerate(direct):
                            ix = [i for i, h in enumerate(test) if block[h]]
                            # Shallowest placement per descriptor, averaged over codes.
                            dep = np.array(
                                [
                                    np.mean(
                                        [
                                            min(p.count(".") + 1 for p in trees[j][z])
                                            for z in sorted(block[test[i]])
                                        ]
                                    )
                                    for i in ix
                                ]
                            )
                            nuisance = np.column_stack(
                                [
                                    np.ones(len(ix)),
                                    np.log(lengths[test[ix]]),
                                    np.log([len(block[test[i]]) for i in ix]),
                                ]
                            )

                            def resid(a):
                                return (
                                    a
                                    - nuisance
                                    @ np.linalg.lstsq(nuisance, a, rcond=None)[0]
                                )

                            radii.append(
                                dict(
                                    fold=fold,
                                    block="CD"[k],
                                    target="CD"[j],
                                    n=len(ix),
                                    rho=spearmanr(pred[ix], dep).statistic,
                                    adjusted=spearmanr(
                                        resid(pred[ix]), resid(dep)
                                    ).statistic,
                                )
                            )
                a, b = transform(X[test], basis)
                ac, bd = a @ a.T, b @ b.T
                scores = {"unseen": [], "prefix": []}
                for kind, i, p, n, u, v in tasks:
                    A = auc(ac[i, p], ac[i, n])
                    B = auc(bd[i, n], bd[i, p])
                    margin = auc(ac[i, p] - bd[i, p], ac[i, n] - bd[i, n])
                    scores[kind].append((A, B, margin))
                    if rep == 0 and mode in ("tree", "flat"):
                        sampled.append(
                            dict(
                                mode=mode,
                                fold=fold,
                                task=kind,
                                anchor=names[test[i]],
                                C=u,
                                D=v,
                                nC=len(p),
                                nD=len(n),
                                auc_C=A,
                                auc_D=B,
                                joint=margin,
                            )
                        )
                for kind, values in scores.items():
                    if values:
                        A, B, M = np.mean(values, axis=0)
                        aggregate.append(
                            dict(
                                mode=mode,
                                rep=rep,
                                fold=fold,
                                task=kind,
                                n=len(values),
                                auc_C=A,
                                auc_D=B,
                                joint=M,
                            )
                        )
    for i, u in enumerate(bases):
        for j, v in enumerate(bases[:i]):
            for a, p in enumerate(np.hsplit(u, 2)):
                for b, q in enumerate(np.hsplit(v, 2)):
                    stability.append(
                        dict(
                            i=i,
                            j=j,
                            left="CD"[a],
                            right="CD"[b],
                            overlap=np.linalg.norm(p.T @ q) ** 2 / 32,
                        )
                    )
    for fn, data in [
        ("anchors", sampled),
        ("depth", radii),
        ("stability", stability),
        ("folds", aggregate),
    ]:
        pd.DataFrame(data).to_csv(OUT / (fn + ".csv"), index=False)
    df = pd.DataFrame(aggregate)
    g = ["mode", "task", "rep"]
    for col in ("auc_C", "auc_D", "joint"):
        df[col] *= df.n
    s = df.groupby(g)[["auc_C", "auc_D", "joint", "n"]].sum()
    for col in ("auc_C", "auc_D", "joint"):
        s[col] /= s.n
    s.to_csv(OUT / "probe.csv")
    print(s.groupby(level=[0, 1]).mean())


if __name__ == "__main__":
    probe()
