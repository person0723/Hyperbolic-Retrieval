"""Additional exploratory checks for typography, morphology and name selection."""

import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from experiments.axis_data import annotations, OUT
from experiments.axis_names import preferred
from src.corpus import DATA


def auc(x, y):
    m = y.sum()
    a = (rankdata(x)[y].sum() - m * (m + 1) / 2) / (m * (len(y) - m))
    return max(a, 1 - a)


def main():
    rows, t = annotations()
    counts = Counter(k for row in rows for k in row)
    cache = np.load(DATA / "names.npz")
    names = preferred()
    results = []
    for universe in ["union", "all"]:
        keys = cache["keys"]
        ix = [
            j
            for j, k in enumerate(keys)
            if counts[k] >= 10 and (universe == "all" or k in t[0] or k in t[1])
        ]
        text = [names[keys[i]] for i in ix]
        y = np.array(
            [
                int(keys[i] in t[0]) if (keys[i] in t[0] or keys[i] in t[1]) else -1
                for i in ix
            ]
        )
        X = cache["x"][ix]
        features = np.array(
            [
                [
                    1,
                    len(s),
                    len(s.split()),
                    s.count(","),
                    s.count("-"),
                    sum(c.isdigit() for c in s),
                    sum(c.isupper() for c in s),
                ]
                for s in text
            ]
        )
        F = X - features @ np.linalg.lstsq(features, X, rcond=None)[0]
        char = TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit_transform(text)
        for mode, g in [
            ("name", X @ X.T),
            ("residual", F @ F.T),
            ("char", (char @ char.T).toarray()),
        ]:
            g = g - g.mean(1)[:, None] - g.mean(0)[None, :] + g.mean()
            scores = np.linalg.eigh(g)[1][:, -1]
            results.append(
                dict(
                    universe=universe,
                    model=mode,
                    n=len(ix),
                    auc=auc(scores[y >= 0], y[y >= 0] == 1),
                )
            )
    pd.DataFrame(results).to_csv(OUT / "form.csv", index=False)


if __name__ == "__main__":
    main()
