"""Cross-wording exact lookup over a factorial gallery."""

import numpy as np
import pandas as pd
from orders.grids import OUT, load
from orders.spectrum import truncate
from edits.actions import unit


def main():
    x = unit(load("sport"))
    rows = []
    for k in range(1, 6):
        z = truncate(x, k).reshape(len(x), -1, x.shape[-1])
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                s = unit(z[i]) @ unit(z[j]).T
                rank = (s > s.diagonal()[:, None] + 1e-12).sum(1) + 1
                assert np.all((np.abs(s - s.diagonal()[:, None]) <= 1e-12).sum(1) == 1)
                rows.append(
                    dict(
                        k=k,
                        q=i,
                        d=j,
                        r1=(rank == 1).mean(),
                        r10=(rank <= 10).mean(),
                        mrr=(1 / rank).mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sport.csv", index=False)
    print(df.groupby("k").mean())


if __name__ == "__main__":
    main()
