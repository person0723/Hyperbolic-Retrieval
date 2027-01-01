"""Compare full-design thinning to independent half-sample fits."""

import numpy as np
import pandas as pd
from scipy.linalg import qr
from transport.geometry import local, remove, contrasts, curvature, exact, triangles
from transport.data import OUT, load, design


def basis(x):
    q, r, _ = qr(x, mode="economic", pivoting=True)
    return q[:, abs(r.diagonal()) > 1e-9]


def cosine(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def main():
    data = load()
    results = []
    stress = []
    for side in (0, 1):
        x, u, keys, g, z, models, q = design(data, side)
        ctrl = np.column_stack([np.ones(len(x)), z, data[1][0][0], data[1][1][0]])
        tri = triangles(len(keys))
        # Exact additive surrogate, conditional on the full fit.
        add = q @ (q.T @ x)
        for mode, w in models.items():
            for model, y in [
                ("titles", x),
                ("additive", add),
                ("residual", x - add),
                ("centered", x - x.mean(0)),
            ]:
                vals = exact(y, w, tri)
                stress.append(
                    dict(
                        context="CD"[side],
                        adjustment=mode,
                        model=model,
                        square=vals[:, 1].mean(),
                        distinct=vals[:, 4].mean(),
                    )
                )
        for seed in range(50):
            ix = np.random.default_rng(777 + seed).permutation(len(x)) % 2
            halves = []
            for flag in (0, 1):
                sub = ix == flag
                w = local(z[sub], g[sub])
                half = {
                    "raw": w,
                    "roots": remove(w, basis(ctrl[sub])),
                    "direct": remove(w, basis(q[sub])),
                }
                out = {}
                for mode, weights in half.items():
                    for method, v in [
                        ("refit", weights),
                        ("thin", 2 * models[mode][:, sub]),
                    ]:
                        for tag, y in [
                            ("titles", x),
                            ("additive", add),
                            ("residual", x - add),
                        ]:
                            out[mode, method, tag] = curvature(
                                contrasts(y[sub], v), tri
                            )
                halves.append(out)
            for (mode, method, tag), a in halves[0].items():
                b = halves[1][mode, method, tag]
                results.append(
                    dict(
                        context="CD"[side],
                        seed=seed,
                        adjustment=mode,
                        method=method,
                        source=tag,
                        cos=(
                            cosine(a, b)
                            if max(np.linalg.norm(a), np.linalg.norm(b)) > 1e-20
                            else np.nan
                        ),
                        product=np.mean(a * b),
                        rms=np.sqrt(np.mean((a * a + b * b) / 2)),
                    )
                )
        print(side, flush=True)
    pd.DataFrame(stress).to_csv(OUT / "stress.csv", index=False)
    df = pd.DataFrame(results)
    df.to_csv(OUT / "replicate.csv", index=False)
    print(
        df.groupby(["context", "adjustment", "source", "method"])
        .cos.mean()
        .unstack()
        .round(3)
    )


if __name__ == "__main__":
    main()
