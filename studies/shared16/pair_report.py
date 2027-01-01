"""Compare every refinement to the same seeded start, with paired domain resampling."""

from report import read, root, np, save
from collections import defaultdict


def report():
    data = read(root / "pair_seeds.csv")
    start = {
        (r["encoder"], r["split"], r["mode"], r["domain"], r["seed"]): r
        for r in read(root / "seeds.csv")
        if r["method"] == "symmetric"
    }
    doc = {
        (r["encoder"], r["mode"], r["domain"], r["seed"]): r
        for r in read(root / "documents.csv")
        if r["method"] == "sphere"
    }
    group = defaultdict(list)
    for r in data:
        a, b, c, d, s = [r[k] for k in ["encoder", "split", "mode", "domain", "seed"]]
        if r["method"] == "start":
            ref = start[a, b, c, d, s]
            for k in ("overlap10", "recall10"):
                assert abs(float(ref[k]) - float(r[k])) < 1e-10
            if b == "test":
                ref = doc[a, c, d, s]
                assert abs(float(ref["mare"]) - float(r["mare"])) < 1e-10
                assert abs(float(ref["overlap10"]) - float(r["doc_overlap"])) < 1e-10
        group[a, b, c, r["method"]].append(r)
    results = []
    diffs = []
    for (a, b, c, m), ls in sorted(group.items()):
        domains = sorted(set(r["domain"] for r in ls))
        assert len(ls) == len(domains) * 5
        attr = dict(encoder=a, split=b, mode=c, method=m)
        computed = {}
        for k in ("mare", "p95", "doc_overlap", "overlap10", "recall10"):

            def domvals(rows):
                return np.array(
                    [
                        np.mean([float(row[k]) for row in rows if row["domain"] == d])
                        for d in domains
                    ]
                )

            y = domvals(ls)
            computed[k] = y.mean()
            if m == "start":
                continue
            diff = y - domvals(group[a, b, c, "start"])
            lo, hi = np.quantile(
                np.random.default_rng(42).choice(diff, (5000, len(diff))).mean(1),
                [0.025, 0.975],
            )
            diffs.append(
                dict(
                    **attr,
                    metric=k,
                    delta=diff.mean(),
                    lo=lo,
                    hi=hi,
                    improved=int(
                        ((diff if k not in ["mare", "p95"] else -diff) > 1e-12).sum()
                    ),
                    n=len(diff)
                )
            )
        for k in ["initial", "loss", "bound"]:
            computed[k] = np.mean([float(r[k]) for r in ls]) if m != "start" else ""
        results.append(dict(**attr, **computed))
    save(root / "pair_summary.csv", results)
    save(root / "pair_effects.csv", diffs)


if __name__ == "__main__":
    report()
