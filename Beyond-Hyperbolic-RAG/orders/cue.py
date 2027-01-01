"""Post-hoc marker audit, with no text or annotator identifiers in outputs."""

import json, re
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from orders.grids import DATA, OUT
from orders.balance import fit, encode
from orders.negative import read
from orders.paired import summary

CUE = r"\b(?:not|no|never|none|nothing|nobody|neither|nor|without|cannot|false|incorrect|untrue|except)\b|n['’]t\b"


def main():
    val = pd.read_csv(OUT / "balance_validation.csv")
    choice = val.loc[val.strict.idxmax()]
    assert choice["rank"] == 1
    model = fit(read("train"), choice.lam)
    rows = []
    for split in ("validation", "test"):
        raw = read(split)
        pair = encode(raw, model, 1)
        data = [
            json.loads(x)
            for x in (DATA / "nevir" / (split + ".jsonl")).read_text().splitlines()
        ]
        markers = np.array(
            [
                [
                    int(bool(re.search(CUE, x[k].lower())))
                    for k in ["q1", "q2", "doc1", "doc2"]
                ]
                for x in data
            ]
        )
        u, v = markers[:, :2], markers[:, 2:]
        a = pair.q[:, :, 0]
        b = pair.d[:, :, 0]
        # A single binary query score is sufficient provided unquantized document codes are kept.
        s = np.sign(a) * np.diff(-b, axis=1) * [1, -1]
        np.testing.assert_array_equal(np.sign(s), np.sign(pair.scores()))
        lex = (2 * u - 1) * np.diff(-v, axis=1) * [1, -1]
        for name, mask in [
            ("all", np.ones(len(a), bool)),
            ("query_xor", u[:, 0] != u[:, 1]),
            ("query_same", u[:, 0] == u[:, 1]),
            ("both_xor", (u[:, 0] != u[:, 1]) & (v[:, 0] != v[:, 1])),
        ]:
            for method, scores in [
                ("cue", lex),
                ("bilinear", pair.scores()),
                ("cosine", raw.scores()),
            ]:
                rows.append(
                    dict(
                        domain=split,
                        group=name,
                        model=method,
                        n=mask.sum(),
                        **summary(scores[mask]),
                        abs_query_r=abs(pointbiserialr(u.ravel(), a.ravel()).statistic),
                        abs_doc_r=abs(pointbiserialr(v.ravel(), b.ravel()).statistic)
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "cue.csv", index=False)


if __name__ == "__main__":
    main()
