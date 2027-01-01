"""Main empirical loop and split replication measurements."""

import numpy as np
import pandas as pd
from transport.geometry import triangles, curvature, exact, contrasts, frames, loops
from transport.data import OUT, load, design


def main():
    data = load()
    print("Eligible, direct design", data[3].shape, flush=True)
    rows = []
    summary = []
    split = []
    scales = []
    for side in [0, 1]:
        for pair in [(0, 1), (2, 3)]:
            x, u, keys, g, z, models, q = design(data, side, pair)
            direction = "C" if side == 0 else "D"
            tri = triangles(len(keys))
            print(direction, keys, g.sum(0), q.shape, flush=True)
            for mode, w in models.items():
                meta = dict(context=direction, pc=pair[0] + 1, adjustment=mode)
                a = contrasts(x, w)
                curv = curvature(a, tri)
                tab = exact(x, w, tri)
                np.testing.assert_allclose(curv, tab[:, 0], atol=1e-12)
                for scale in [0.25, 1, 3, 6, 12]:
                    angle, det, sv = loops(frames(u, a, scale), tri)
                    valid = (det > 0) & (sv > 1e-9)
                    scales.append(
                        dict(
                            **meta,
                            t=scale,
                            angle_deg=np.mean(abs(np.rad2deg(angle[valid]))),
                            min_sv=sv.min(),
                            reversals=sum(det < 0),
                            relative_error=np.linalg.norm(
                                angle[valid] / scale**2 - curv[valid]
                            )
                            / np.linalg.norm(curv[valid])
                        )
                    )
                    if scale == 3:
                        for (i, j, k), (v, v2, d, e, c, diag), ang, sgn, cond in zip(
                            tri, tab, angle, det, sv
                        ):
                            rows.append(
                                dict(
                                    **meta,
                                    i=keys[i],
                                    j=keys[j],
                                    k=keys[k],
                                    K=v,
                                    diagonal=diag,
                                    square=v2,
                                    incident=d,
                                    edge=e,
                                    distinct=c,
                                    angle=ang,
                                    sign=sgn,
                                    min_sv=cond
                                )
                            )
                cross = []
                for seed in range(50):
                    ix = np.random.default_rng(777 + seed).permutation(len(x)) % 2
                    # Fixed-design thinning, not refitting controls in each half.
                    h = contrasts(x * (2 * ix[:, None]), w)
                    l, r = curvature(h, tri), curvature(2 * a - h, tri)
                    cos = l @ r / np.linalg.norm(l) / np.linalg.norm(r)
                    cross.append(cos)
                    split.append(
                        dict(**meta, seed=seed, cos=cos, agreement=np.mean(l * r > 0))
                    )
                y = tab.mean(0)
                summary.append(
                    dict(
                        **meta,
                        energy=y[1],
                        distinct=y[4],
                        ratio=y[4] / y[1],
                        cos=np.mean(cross),
                        positive=np.mean(tab[:, 4] > 0)
                    )
                )
                print(
                    meta,
                    np.round([1e6 * y[1], 1e6 * y[4], y[4] / y[1], np.mean(cross)], 5),
                    flush=True,
                )
    for name, table in zip(
        ["triangles", "summary", "split", "scales"], [rows, summary, split, scales]
    ):
        pd.DataFrame(table).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    main()
