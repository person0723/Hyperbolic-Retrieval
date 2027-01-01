"""Recheck every reported unseen pair, plus two lexical sensitivity tests."""

import re
import numpy as np
import pandas as pd
from experiments.axis_data import annotations, states, OUT
from experiments.axis_probe import splits, fit, auc
from experiments.axis_names import preferred
from src.corpus import corpus
from src.facets import frame, transform


def main():
    rows, trees = annotations()
    docs, _, _ = corpus("nfcorpus")
    keys = list(docs)
    idx = {k: i for i, k in enumerate(keys)}
    terms = preferred()
    X = states("nfcorpus")[: len(rows)]
    labels = [[r.intersection(set_t) for r in rows] for set_t in map(set, trees)]
    C, D = labels
    data = pd.read_csv(OUT / "anchors.csv")
    table = data[(data["mode"] == "tree") & (data.task == "unseen")]

    def norm(s):
        return " " + " ".join(re.findall("[a-z0-9]+", s.lower())) + " "

    text = list(map(norm, docs.values()))
    output = []
    for fold, (tr, te) in enumerate(splits(docs.values())):
        train = np.array([i for i in tr if C[i] or D[i]])
        x = X - X[train].mean(0)
        V = frame(*fit(x[train], [rows[i] for i in train], trees, "tree"), 32)[0]
        a, b = transform(x[te], V)
        score = a @ a.T - b @ b.T
        for row in table[table.fold == fold].itertuples():
            k = idx[row.anchor]
            i = list(te).index(k)
            c, d = row.C, row.D
            assert c in C[k] and d in D[k]
            assert not any(c in C[h] and d in D[h] for h in tr)

            def literal(j):
                return norm(terms[c]) in text[j] or norm(terms[d]) in text[j]

            def shared(j):
                tokens = set(text[k].split()) & set(text[j].split())
                return any(len(w) >= 5 for w in tokens)

            p = [j for j, l in enumerate(te) if c in C[l] and D[l] and not D[l] & D[k]]
            n = [j for j, l in enumerate(te) if d in D[l] and C[l] and not C[l] & C[k]]
            assert abs(auc(score[i, p], score[i, n]) - row.joint) < 1e-8
            for label, exclude in [
                ("main", lambda _: False),
                ("no_name", literal),
                ("no_long_overlap", shared),
            ]:
                if label == "no_name" and literal(k):
                    continue
                u = [j for j in p if not exclude(te[j])]
                v = [j for j in n if not exclude(te[j])]
                if u and v:
                    output.append(
                        dict(
                            fold=fold,
                            anchor=keys[k],
                            check=label,
                            joint=auc(score[i, u], score[i, v]),
                        )
                    )
    tab = pd.DataFrame(output)
    tab.to_csv(OUT / "lexical.csv", index=False)
    print(tab.groupby("check").joint.agg(["size", "mean"]))


if __name__ == "__main__":
    main()
